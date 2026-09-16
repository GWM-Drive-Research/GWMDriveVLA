"""Canonical-to-native RSVLA input boundary; training labels never enter inference."""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import torch
from PIL import Image

from cwmdrivevla.engine.batch import unbatch_canonical
from cwmdrivevla.engine.processor import BaseProcessor
from .configuration import compile_config
from .image_load_resize import (apply_image_min_pixels_from_model_args, derive_smart_align_params,
    resize_image_inputs, resize_image_inputs_smart_aligned, resolve_image_load_resample)
from .rendering import render_input, training_prompt
from .source_prompts import build_format_note


def rewrite_scene_tokens(ids, image_token_id, count):
    result, seen = [], False
    for value in ids:
        if value != image_token_id:
            result.append(value)
        elif not seen:
            result.extend([image_token_id] * count)
            seen = True
    if not seen:
        raise ValueError("Native prompt contains no processor image token")
    return result


def _training_regularize(images, resolution):
    """Archive BasePlugin + Qwen3Plugin PIL regularization, training only."""
    result = []
    for image in images:
        if image.width * image.height > resolution:
            scale = math.sqrt(resolution / (image.width * image.height))
            image = image.resize((int(image.width*scale),int(image.height*scale)),Image.Resampling.NEAREST)
        if min(image.size) < 28:
            image = image.resize((max(image.width,28),max(image.height,28)),Image.Resampling.NEAREST)
        if image.width / image.height > 200:
            image = image.resize((image.height*180,image.height),Image.Resampling.NEAREST)
        if image.height / image.width > 200:
            image = image.resize((image.width,image.width*180),Image.Resampling.NEAREST)
        result.append(image)
    return result


class RSVLAProcessor(BaseProcessor):
    def __init__(self, config=None, *, processor=None, compiled=None):
        super().__init__(config)
        self.compiled = compiled or compile_config(config)
        if processor is None:
            from transformers import AutoProcessor
            processor = AutoProcessor.from_pretrained(str(self.compiled.backbone_path), local_files_only=True)
        self.processor = processor
        options = self.compiled.image
        self.min_pixels = apply_image_min_pixels_from_model_args(processor, options)
        self.align = derive_smart_align_params(processor, options) if options.image_load_smart_align else None
        self.resample = resolve_image_load_resample(options.image_load_resample)
        self.image_token_id = getattr(processor, "image_token_id", None)
        if self.image_token_id is None:
            self.image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
        if self.image_token_id is None or self.image_token_id == getattr(processor.tokenizer, "unk_token_id", None):
            raise ValueError("Processor has no valid image token ID")
        document = self.compiled.action_document
        tokenizer_cfg = document.get("traj_tokenizer_cfg", {})
        self.format_note = None
        if tokenizer_cfg.get("num_bins") is not None:
            codec = SimpleNamespace(cfg=SimpleNamespace(tokens_per_future_traj=document.get("tokens_per_future_traj"),
                token_prefix="<i", token_suffix=">", num_bins=tokenizer_cfg["num_bins"]),
                action_space_dims=(self.compiled.native.query_head.chunk_size,2))
            self.format_note = build_format_note(codec)

    @classmethod
    def from_model(cls, config, model):
        return cls(config, processor=model.processor, compiled=model.compiled)

    def get_template_metadata(self):
        template = str(getattr(self.processor, "chat_template", ""))
        return {"training_template": "archive_qwen_3_vl", "training_template_sha256":
                hashlib.sha256(training_prompt("{{system}}", "{{human}}").encode()).hexdigest(),
                "inference_template_sha256": hashlib.sha256(template.encode()).hexdigest()}

    def _one(self, sample, training):
        context = sample["meta"]["native_input"]
        render = context.get("render_config",{})
        action = self.compiled.action_document["action_space_cfg"]
        if render.get("horizon_n_future") != self.compiled.native.query_head.chunk_size:
            raise ValueError("Native input horizon differs from configured action horizon")
        if render.get("native_interval_seconds") != action["dt"]:
            raise ValueError("Native input interval differs from action-space integration interval")
        system, human = render_input(context, self.compiled.history, format_note=self.format_note, training=training)
        _, original_human = render_input(context, self.compiled.history, format_note=self.format_note, training=False)
        cfg = self.compiled.native
        images = []
        paths = context["image_paths"]
        if not paths or len(paths) % cfg.mv.mv_num_cameras or len(context["camera_order"]) != cfg.mv.mv_num_cameras:
            raise ValueError("Native images must match frame-major camera order")
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))
        options = self.compiled.image
        kwargs = dict(scale=options.image_load_scale,max_long_edge=options.image_load_max_long_edge,resample=self.resample)
        if self.align is not None:
            factor,min_pixels,max_pixels = self.align
            images = resize_image_inputs_smart_aligned(images,factor=factor,min_pixels=min_pixels,max_pixels=max_pixels,**kwargs)
        else:
            images = resize_image_inputs(images,**kwargs)
        if training:
            if not 0 < human.count("<image>") <= len(images):
                raise ValueError("Training placeholders must correspond to image inputs")
            inputs = dict(self.processor.tokenizer(training_prompt(system,human),add_special_tokens=False,return_tensors="pt"))
            images = _training_regularize(images,options.image_resolution)
            inputs.update(self.processor.image_processor(images=images,return_tensors="pt"))
        else:
            content = []
            for index,part in enumerate(human.split("<image>")):
                if index:
                    content.append({"type":"image"})
                if part:
                    content.append({"type":"text","text":part})
            messages = [{"role":"system","content":system},{"role":"user","content":content},
                        {"role":"assistant","content":""}]
            prompt = self.processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
            kwargs = dict(text=[prompt],images=images,return_tensors="pt",max_pixels=options.image_resolution,device="cpu")
            if self.min_pixels is not None:
                kwargs["min_pixels"] = self.min_pixels
            inputs = dict(self.processor(**kwargs))
        ids = rewrite_scene_tokens(inputs["input_ids"][0].tolist(),self.image_token_id,cfg.scene.mv_num_scene_tokens)
        result = {"input_ids":torch.tensor(ids,dtype=torch.long),
                  "pixel_values":inputs["pixel_values"],"image_grid_thw":inputs["image_grid_thw"],
                  "mv_camera_ids":torch.arange(len(images)) % cfg.mv.mv_num_cameras,
                  "mv_timesteps":torch.arange(len(images)) // cfg.mv.mv_num_cameras}
        if inputs["image_grid_thw"].shape != (len(images),3):
            raise ValueError("Processor image grid does not match native camera/time ordering")
        if cfg.query_head.use_navi_conditioning:
            navi = context.get("navi_info")
            if not isinstance(navi,dict):
                raise ValueError("Navigation conditioning requires native navi_info")
            goal = navi.get("goal_category")
            goal = int(goal[0]) if isinstance(goal,(list,tuple)) and goal else 0
            if not 0 <= goal < cfg.query_head.navi_goal_num_categories:
                raise ValueError("Native raw goal fallback exceeds configured category count; V3 mapping is unavailable")
            result["navi_goal"] = torch.tensor(goal,dtype=torch.long)
            result["navi_dist"] = torch.tensor(float(navi.get("distance_remain",0.)),dtype=torch.float32)
            if not torch.isfinite(result["navi_dist"]):
                raise ValueError("Native navigation distance must be finite")
        decode = {"human_text":original_human}
        if context.get("speed_mps") is not None:
            if not math.isfinite(float(context["speed_mps"])):
                raise ValueError("Native decode speed_mps must be finite")
            decode["speed_mps"] = context["speed_mps"]
        result["decode_context"] = decode
        return result

    def prepare(self, canonical_batch, *, training):
        samples = list(canonical_batch) if isinstance(canonical_batch,(list,tuple)) else unbatch_canonical(canonical_batch)
        if not samples:
            raise ValueError("RSVLA requires a nonempty batch")
        if len({len(sample["meta"]["native_input"]["image_paths"]) for sample in samples}) != 1:
            raise ValueError("Native batch splitting requires equal image counts per sample")
        from .supervision import calibration_batch, optional_targets
        calibration = calibration_batch(samples,self.compiled.native)
        supervision = optional_targets(samples,self.compiled.native) if training else {}
        rows = [self._one(sample,training) for sample in samples]
        pad = self.processor.tokenizer.pad_token_id
        if pad is None:
            raise ValueError("RSVLA batching requires an explicit tokenizer pad token")
        ids = torch.nn.utils.rnn.pad_sequence([row["input_ids"] for row in rows],batch_first=True,padding_value=pad)
        batch = {"input_ids":ids,"attention_mask":torch.zeros_like(ids),"decode_context":[row["decode_context"] for row in rows]}
        for i,row in enumerate(rows):
            batch["attention_mask"][i,:len(row["input_ids"])] = 1
        for name in ("pixel_values","image_grid_thw","mv_camera_ids","mv_timesteps"):
            batch[name] = torch.cat([row[name] for row in rows])
        for name in ("navi_goal","navi_dist"):
            if name in rows[0]:
                batch[name] = torch.stack([row[name] for row in rows])
        if training:
            actions = []
            for sample in samples:
                planning = sample["targets"]["planning"]
                source = planning.get("source",{})
                if "waypoints_unicycle" not in source:
                    raise ValueError("Training requires lossless targets.planning.source.waypoints_unicycle")
                value = torch.as_tensor(source["waypoints_unicycle"],dtype=torch.float32)
                if value.shape != (self.compiled.native.query_head.chunk_size,2) or not torch.isfinite(value).all():
                    raise ValueError("Native action horizon mismatch; resampling source labels is unsupported")
                render = sample["meta"]["native_input"].get("render_config",{})
                if planning.get("interval_seconds") != render.get("native_interval_seconds"):
                    raise ValueError("Resampled planning interval is unsupported")
                actions.append(value)
            batch["actions"] = torch.stack(actions)
        batch.update(calibration)
        batch.update(supervision)
        return batch


Processor = RSVLAProcessor
