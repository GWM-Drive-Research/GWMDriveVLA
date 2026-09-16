"""Framework lifecycle around the unmodified native RSVLA query network."""
from __future__ import annotations

import torch

from cwmdrivevla.engine.contracts import LossResult
from cwmdrivevla.models.base import BaseModel
from .configuration import compile_config


class RSVLAModel(BaseModel):
    def __init__(self, config, *, device=None):
        super().__init__(config)
        self.compiled = compile_config(config,device=device)
        # Nothing above this line allocates a Qwen model or imports Transformers.
        from transformers import AutoProcessor
        from .native import SeqMVModelWithQueryHead
        from .action_space import build_action_space
        self.processor = AutoProcessor.from_pretrained(str(self.compiled.backbone_path),local_files_only=True)
        self.seqmv_model = SeqMVModelWithQueryHead(processor=self.processor,cfg=self.compiled.native)
        # Source decode integration is outside the network state_dict. Its
        # constants move to the action device inside the native integrator.
        object.__setattr__(self,"action_space",build_action_space(self.compiled.action_document["action_space_cfg"]))
        self._extend_tokenizer()
        qwen = self.seqmv_model.qwen
        vocab = int(qwen.get_input_embeddings().weight.shape[0])
        self.lm_head = torch.nn.Linear(self.seqmv_model.hidden_size,vocab,bias=False)
        self.lm_head.requires_grad_(False)
        if self.compiled.checkpoint is not None:
            from .checkpoint import load_native_checkpoint
            load_native_checkpoint(self,self.compiled.checkpoint)
        self._apply_full_tuning_policy()
        from .processor import RSVLAProcessor
        self._template_metadata = RSVLAProcessor(config,processor=self.processor,compiled=self.compiled).get_template_metadata()

    @classmethod
    def from_config(cls, config, *, device, distributed):
        del distributed
        return cls(config,device=device)

    def _extend_tokenizer(self):
        options = self.compiled.auxiliary
        if not options.enable_alpamayo_future_traj_tokens:
            return
        tokenizer = self.processor.tokenizer
        document = self.compiled.action_document
        count = int(document.get("traj_vocab_size",document["traj_tokenizer_cfg"]["num_bins"]))
        initial_id = tokenizer.convert_tokens_to_ids("<i0>")
        if initial_id is None or initial_id == tokenizer.unk_token_id:
            tokenizer.add_tokens([f"<i{i}>" for i in range(count)])
        if options.alpamayo_add_special_tokens:
            tokenizer.add_tokens([f"<|{name}|>" for name in ("traj_future_start","traj_future_end",
                "traj_history_start","traj_history_end","traj_future","traj_history")],special_tokens=True)
        qwen = self.seqmv_model.qwen
        qwen.resize_token_embeddings(len(tokenizer),mean_resizing=False)
        input_embedding, output_embedding = qwen.get_input_embeddings(),qwen.get_output_embeddings()
        actual = int(input_embedding.weight.shape[0])
        if hasattr(qwen.config,"vocab_size"):
            qwen.config.vocab_size = actual
        if hasattr(qwen.config,"text_config"):
            qwen.config.text_config.vocab_size = actual
        if self.compiled.native.qwen.freeze_qwen:
            for module in (input_embedding,output_embedding):
                if module is not None:
                    module.requires_grad_(options.alpamayo_keep_traj_embeddings_trainable_when_frozen)

    def _apply_full_tuning_policy(self):
        # LF's Qwen3-family composite registry has no forbidden entries; ordinary
        # full tuning casts even already-frozen parameters before force-freeze.
        for param in self.parameters():
            if param.is_floating_point():
                param.data = param.data.to(torch.float32)
        from .native.qwen_backbone import get_vision_encoder_module
        options = self.compiled.auxiliary
        visual = get_vision_encoder_module(self.seqmv_model.qwen)
        if options.freeze_vision_tower:
            if visual is None:
                raise ValueError("freeze_vision_tower requires a Qwen visual module")
            visual.requires_grad_(False)  # Includes merger; false projector flag never unfreezes it.
        if options.freeze_multi_modal_projector:
            merger = getattr(visual,"merger",None)
            if merger is None:
                raise ValueError("freeze_multi_modal_projector requires visual.merger")
            merger.requires_grad_(False)
        if options.freeze_language_model:
            raise ValueError("freeze_language_model is unsupported for the archived Qwen3 registry; use QWEN.freeze_qwen")
        if options.gradient_checkpointing:
            qwen = self.seqmv_model.qwen
            qwen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":True})
            qwen.enable_input_require_grads()
            qwen.config.use_cache = False

    def forward(self, batch):
        inputs = {key:value for key,value in batch.items() if key != "decode_context"}
        if self.training:
            return self.seqmv_model(**inputs)
        # The inference preparation supplies no labels. Explicit allowlist also
        # prevents an accidentally supplied training batch affecting inference.
        names = {"input_ids","attention_mask","pixel_values","image_grid_thw","mv_camera_ids","mv_timesteps",
                 "geo_meta","navi_goal","navi_dist","prope_K","prope_R","prope_t","prope_src_wh","prope_valid"}
        return self.seqmv_model.inference_action(**{key:value for key,value in inputs.items() if key in names},return_full=True)

    def get_loss(self, output, batch):
        del batch
        if not isinstance(output,dict) or "loss" not in output:
            raise ValueError("Native training forward did not return loss")
        metrics = {key:value.detach() for key,value in output.items() if key.startswith("loss") and isinstance(value,torch.Tensor) and value.ndim == 0}
        return LossResult(output["loss"],metrics)

    def get_predictions(self, output, batch, canonical_batch=None):
        del canonical_batch
        from .action_space import actions_to_trajectory
        from .decoding import history_to_tensors
        if not isinstance(output,dict) or "mean" not in output:
            raise ValueError("Native inference_action(return_full=True) must return a prediction dictionary")
        actions = output["mean"]
        predictions = []
        for index,context in enumerate(batch["decode_context"]):
            xyz,rot = history_to_tensors(context["human_text"],device=actions.device)
            speed = context.get("speed_mps")
            speed = torch.tensor([speed],device=actions.device,dtype=torch.float32) if speed is not None else None
            xy = actions_to_trajectory(actions[index:index+1],xyz,rot,self.action_space,speed_mps=speed)[0]
            result = {"planning":{"trajectory":xy,"representation":"absolute",
                "coordinate_system":"x_forward_y_left_z_up","interval_seconds":self.action_space.dt,
                "native_actions":actions[index],"native_action_convention":"normalized_acceleration_curvature",
                "native_action_normalization_sha256":self.compiled.action_fingerprint}}
            if "ld" in output:
                result["native_lane_detection"] = {key:value[index] for key,value in output["ld"].items() if isinstance(value,torch.Tensor)}
            if "tl_logits" in output:
                result["native_traffic_lights"] = {"logits":output["tl_logits"][index],
                    "classes":output["tl_logits"][index].argmax(dim=-1)}
            predictions.append(result)
        return predictions

    def get_checkpoint_metadata(self):
        return {"model":"rsvla","native_contract_version":1,"configuration_sha256":self.compiled.fingerprint,
                **self._template_metadata}

    def validate_checkpoint_metadata(self, metadata, *, context):
        del context
        if metadata != self.get_checkpoint_metadata():
            raise ValueError("RSVLA checkpoint asset/configuration/template metadata mismatch")


Model = RSVLAModel
