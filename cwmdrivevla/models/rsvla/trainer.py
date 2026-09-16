"""Source AdamW/full-tuning policy on the shared lifecycle (no alternate loop)."""
from __future__ import annotations

import math
import re

import torch

from cwmdrivevla.engine.trainer import BaseTrainer
from cwmdrivevla.utils.config import normalized_config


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
        trainer.setdefault("EXACT_REPLAY",True)
        trainer.setdefault("MAX_GRAD_NORM",5.)
        if trainer.get("SCHEDULER_INTERVAL","optimizer_step") != "optimizer_step":
            raise ValueError("RSVLA cosine scheduler requires optimizer_step interval")
        super().__init__(config,**kwargs)

    def build_optimizer(self):
        cfg = self.config.get("OPTIMIZATION",{})
        supported = {"NAME","LR","WEIGHT_DECAY","BETAS","EPS","WARMUP_RATIO","WARMUP_STEPS","LR_SCHEDULER_TYPE"}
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
        return torch.optim.AdamW(groups,lr=float(cfg.get("LR",3e-5)),
            betas=tuple(cfg.get("BETAS",(.9,.999))),eps=float(cfg.get("EPS",1e-8)),fused=fused)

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
