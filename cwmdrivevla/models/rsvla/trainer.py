"""Source AdamW/full-tuning policy on the shared lifecycle (no alternate loop)."""
from __future__ import annotations

import math
import re

import torch

from cwmdrivevla.engine.trainer import BaseTrainer
from cwmdrivevla.utils.config import model_config, normalized_config


_OPTIMIZATION_OPTIONS = {"NAME","LR","WEIGHT_DECAY","BETAS","EPS","WARMUP_RATIO","WARMUP_STEPS","LR_SCHEDULER_TYPE"}


def _validate_policy(config):
    optimization, trainer = config.get("OPTIMIZATION",{}),config["TRAINER"]
    unknown = set(optimization)-_OPTIMIZATION_OPTIONS
    if unknown:
        raise ValueError(f"Unsupported RSVLA optimization options: {unknown}")
    if str(optimization.get("NAME","adamw_torch")).lower() not in {"adamw","adamw_torch","adamw_torch_fused"}:
        raise ValueError("OPTIMIZATION.NAME supports only source AdamW policies")
    for key,default in (("LR",3e-5),("WEIGHT_DECAY",0.),("EPS",1e-8),("WARMUP_RATIO",.03)):
        value = optimization.get(key,default)
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"OPTIMIZATION.{key} must be finite and nonnegative")
    if optimization.get("WARMUP_RATIO",.03) > 1:
        raise ValueError("OPTIMIZATION.WARMUP_RATIO must be in [0,1]")
    betas = optimization.get("BETAS",(.9,.999))
    if not isinstance(betas,(list,tuple)) or len(betas) != 2 or any(
        isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0 <= v < 1 for v in betas):
        raise ValueError("OPTIMIZATION.BETAS requires two finite numbers in [0,1)")
    if optimization.get("LR_SCHEDULER_TYPE","cosine") != "cosine":
        raise ValueError("OPTIMIZATION.LR_SCHEDULER_TYPE must be cosine")
    for key in ("MAX_STEPS","EPOCHS","GRADIENT_ACCUMULATION_STEPS"):
        if key in trainer and (type(trainer[key]) is not int or trainer[key] <= 0):
            raise ValueError(f"TRAINER.{key} must be a positive integer")
    if trainer.get("GRADIENT_ACCUMULATION_STEPS",1) != 1:
        raise ValueError("RSVLA GRADIENT_ACCUMULATION_STEPS must be 1, as in both selected source recipes; "
                         "HF token-count/streaming accumulation semantics for larger values are unsupported")
    if trainer.get("AVERAGE_TOKENS_ACROSS_DEVICES",False):
        raise ValueError("RSVLA AVERAGE_TOKENS_ACROSS_DEVICES must be false, matching the source action-loss recipe")
    warmup = optimization.get("WARMUP_STEPS",0)
    if type(warmup) is not int or warmup < 0:
        raise ValueError("OPTIMIZATION.WARMUP_STEPS must be a nonnegative integer")
    if "MAX_STEPS" in trainer and warmup > trainer["MAX_STEPS"]:
        raise ValueError("OPTIMIZATION.WARMUP_STEPS exceeds TRAINER.MAX_STEPS")
    if "MAX_MICRO_STEPS" in trainer:
        raise ValueError("RSVLA MAX_MICRO_STEPS has no source cosine horizon; use MAX_STEPS or EPOCHS")


class RSVLATrainer(BaseTrainer):
    def __init__(self, config, **kwargs):
        config = normalized_config(config)
        trainer = config.setdefault("TRAINER",{})
        for section in (config,trainer,config.get("OPTIMIZATION",{})):
            for name in ("FSDP","DEEPSPEED","ZERO3","PURE_BF16","BADAM","USE_BADAM","LORA","PACKING","STREAMING"):
                if section.get(name):
                    raise ValueError(f"RSVLA unsupported training mechanism: {name}")
        if trainer.get("MODEL_DTYPE"):
            raise ValueError("RSVLA ordinary mixed precision uses AMP_DTYPE, not MODEL_DTYPE")
        _validate_policy(config)
        trainer.setdefault("EXACT_REPLAY",True)
        trainer.setdefault("MAX_GRAD_NORM",5.)
        if trainer.get("SCHEDULER_INTERVAL","optimizer_step") != "optimizer_step":
            raise ValueError("RSVLA cosine scheduler requires optimizer_step interval")
        eval_only = kwargs.get("train_loader") is None and kwargs.get("eval_loader") is not None and kwargs.get("optimizer") is None
        if not eval_only and trainer["EXACT_REPLAY"]:
            if not isinstance(trainer.get("REPLAY_DATA_ID"),str) or not trainer["REPLAY_DATA_ID"]:
                raise ValueError("exact replay requires immutable TRAINER.REPLAY_DATA_ID")
            if getattr(kwargs.get("train_loader"),"num_workers",0) != 0:
                raise ValueError("exact replay requires num_workers=0")
            distributed = kwargs.get("distributed")
            selected_device = distributed.device if distributed is not None else kwargs.get("device")
            if selected_device is None:
                selected_device = "cuda" if torch.cuda.is_available() else "cpu"
            ld = model_config(config).get("CONFIG",{}).get("LD_HEAD",{})
            if ld.get("USE_LD_HEAD",False) and torch.device(selected_device).type == "cuda":
                raise ValueError("LD training on CUDA has nondeterministic linear-interpolation backward; "
                                 "set TRAINER.EXACT_REPLAY: false or use CPU for exact replay")
        super().__init__(config,**kwargs)

    def build_optimizer(self):
        cfg = self.config.get("OPTIMIZATION",{})
        supported = _OPTIMIZATION_OPTIONS
        if set(cfg)-supported:
            raise ValueError(f"Unsupported RSVLA optimization options: {set(cfg)-supported}")
        name = str(cfg.get("NAME","adamw_torch")).lower()
        if name not in {"adamw","adamw_torch","adamw_torch_fused"}:
            raise ValueError("RSVLA supports only source AdamW policies")
        fused = name == "adamw_torch_fused"
        if fused and self.device.type != "cuda":
            raise ValueError("adamw_torch_fused requires a compatible CUDA runtime/device")
        no_decay = set()
        pattern = re.compile(r"bias|layernorm|rmsnorm|(?:^|\.)norm(?:$|\.)|_norm(?:$|\.)",re.IGNORECASE)
        for name,param in self.model.named_parameters():
            if pattern.search(name):
                no_decay.add(id(param))
        for module in self.model.modules():
            if isinstance(module,torch.nn.LayerNorm):
                no_decay.update(id(p) for p in module.parameters())
        groups = [{"params":[],"weight_decay":float(cfg.get("WEIGHT_DECAY",0.))},
                  {"params":[],"weight_decay":0.}]
        for param in self.model.parameters():
            if param.requires_grad:
                groups[int(id(param) in no_decay)]["params"].append(param)
        if not any(g["params"] for g in groups):
            raise ValueError("RSVLA has no trainable parameters")
        # HF omits the ordinary AdamW flag: False disables CUDA foreach selection.
        kernel_options = {"fused": True} if fused else {}
        return torch.optim.AdamW(groups,lr=float(cfg.get("LR",3e-5)),
            betas=tuple(cfg.get("BETAS",(.9,.999))),eps=float(cfg.get("EPS",1e-8)),**kernel_options)

    def build_scheduler(self):
        cfg = self.config.get("OPTIMIZATION",{})
        trainer = self.config.get("TRAINER",{})
        if cfg.get("LR_SCHEDULER_TYPE","cosine") != "cosine":
            raise ValueError("RSVLA requires the source cosine scheduler")
        steps = trainer.get("MAX_STEPS")
        if steps is None:
            if self.train_loader is None:
                raise ValueError("RSVLA scheduler requires TRAINER.MAX_STEPS or a finite training loader")
            steps = math.ceil(len(self.train_loader) * int(trainer.get("EPOCHS",1)) / self.gradient_accumulation_steps)
        steps = int(steps)
        warmup = int(cfg.get("WARMUP_STEPS",0)) or math.ceil(steps*float(cfg.get("WARMUP_RATIO",.03)))
        if steps < 1 or not 0 <= warmup <= steps:
            raise ValueError("Invalid cosine schedule horizon/warmup")
        def schedule(step):
            if step < warmup:
                return step / max(1,warmup)
            progress = (step-warmup)/max(1,steps-warmup)
            return max(0.,.5*(1.+math.cos(math.pi*progress)))
        return torch.optim.lr_scheduler.LambdaLR(self.optimizer,schedule)


Trainer = RSVLATrainer
