"""DriveBase diffusion planner and DriveBase+ unmerged visual adaptation."""
from pathlib import Path
import copy
import dataclasses
import torch

from gwmdrivevla.models.base import BaseModel
from gwmdrivevla.models.recogdrive.recogdrive import ReCogDriveModel, build_planner as build_2b
from gwmdrivevla.models._tensor_checkpoint import load_tensor_checkpoint
from gwmdrivevla.utils.config import normalized_config, ModelConfigError


def build_planner(width=3584, steps=5):
    # Preserve the exact initialization stream used by the 8B experiment.
    state = torch.get_rng_state()
    small = build_2b()
    if width == 1536:
        planner = small
    elif width == 3584:
        from gwmdrivevla.models.recogdrive.native.recogdrive_diffusion_planner import ReCogDriveDiffusionPlanner
        cfg = copy.deepcopy(small.config)
        cfg.vlm_size = 'large'
        del small
        torch.set_rng_state(state)
        planner = ReCogDriveDiffusionPlanner(cfg)
    else:
        raise ModelConfigError('DriveBase supports VLM widths 1536 (2B) and 3584 (8B)')
    set_inference_steps(planner, steps)
    from gwmdrivevla.models.recogdrive.native.recogdrive_diffusion_planner import GRPOConfig
    for field in dataclasses.fields(GRPOConfig()):
        if field.name not in {'metric_cache_path', 'reference_policy_checkpoint', 'scorer_config'}:
            setattr(planner, field.name, getattr(GRPOConfig(), field.name))
    return planner.float()


def set_inference_steps(planner, steps):
    if int(steps) not in {3,5}:
        raise ModelConfigError('Registered DriveBase recipes use 3 or 5 denoising steps')
    if planner.ddim_steps != int(steps):
        planner.config = copy.deepcopy(planner.config)
        planner.config.num_inference_steps = int(steps)
        planner._init_ddim_sampler(planner.config.ddim_cfg)


def load_planner(planner, path, *, trusted=False):
    data = torch.load(Path(path), map_location='cpu', weights_only=not trusted)
    state = data.get('model', data.get('state_dict', data))
    if not isinstance(state, dict):
        raise ModelConfigError('Planner checkpoint must contain a tensor state dictionary')
    normalized = {}
    for key,value in state.items():
        for prefix in ('module.', 'agent.', 'action_head.', 'planner.'):
            if key.startswith(prefix): key = key[len(prefix):]
        if key.startswith(('old_policy.', 'backbone.')): continue
        if not torch.is_tensor(value) or key in normalized:
            raise ModelConfigError('Invalid or colliding planner tensor keys')
        normalized[key] = value
    planner.load_state_dict(normalized, strict=True)


class DriveBaseModel(ReCogDriveModel):
    def __init__(self, config, *, action_head, backbone=None):
        BaseModel.__init__(self, config)
        cfg = normalized_config(config)
        settings = cfg['MODEL'].get('CONFIG', {})
        self.backbone = backbone
        self.action_head = action_head
        self.cached = bool(settings.get('USE_CACHED_VLM', True))
        self.adapt = bool(settings.get('ADAPT_VLM', False))
        self.width = 3584 if str(settings.get('VLM_SIZE', '8b')).lower() == '8b' else 1536
        self.steps = int(settings.get('INFERENCE_STEPS', 3))
        if self.adapt and self.width != 3584:
            raise ModelConfigError('The released DriveBase+ recipe adapts the 8B backbone')
        if backbone is not None:
            backbone.requires_grad_(False)
            if self.adapt:
                from .native.lora import install_rank16
                self.lora_bindings = install_rank16(backbone)
            backbone.eval()

    @classmethod
    def from_config(cls, config, *, device, distributed=None):
        del distributed
        cfg = normalized_config(config)
        model = cfg['MODEL']; settings = model.get('CONFIG', {})
        size = str(settings.get('VLM_SIZE', '8b')).lower()
        if size not in {'2b', '8b'}:
            raise ModelConfigError('VLM_SIZE must be 2b or 8b')
        width = {'2b': 1536, '8b': 3584}[size]
        planner = build_planner(width, 5)
        root = Path(model.get('ASSET_ROOT', '.')).expanduser()
        if model.get('CHECKPOINT'):
            load_planner(planner, root / model['CHECKPOINT'], trusted=bool(model.get('TRUST_CHECKPOINT', False)))
        elif cfg.get('RUN', {}).get('MODE', 'train') != 'train':
            raise ModelConfigError('DriveBase evaluation requires MODEL.CHECKPOINT')
        set_inference_steps(planner, int(settings.get('INFERENCE_STEPS', 3)))
        backbone = None
        if not settings.get('USE_CACHED_VLM', True):
            from gwmdrivevla.models.recogdrive.native.recogdrive_backbone import RecogDriveBackbone
            backbone = RecogDriveBackbone('internvl', str(root / model['VLM_PATH']), str(device))
        result = cls(cfg, action_head=planner, backbone=backbone)
        if model.get('ADAPTER'):
            if backbone is None or not result.adapt:
                raise ModelConfigError('ADAPTER requires online unmerged DriveBase+ inputs')
            data = torch.load(root / model['ADAPTER'], map_location='cpu', weights_only=not model.get('TRUST_CHECKPOINT', False))
            state = data.get('LoRA', data)
            parameters = dict(result.named_parameters())
            expected = {n for n,p in parameters.items() if n.startswith('backbone.') and p.requires_grad}
            if set(state) != expected:
                raise ModelConfigError('Adapter parameter names do not match the unmerged 8B path')
            with torch.no_grad():
                for name, value in state.items():
                    parameters[name].copy_(value)
        return result

    def encode(self, batch):
        if self.cached:
            return batch['last_hidden_state']
        enabled = self.training and self.adapt
        with torch.set_grad_enabled(enabled):
            return self.backbone(batch['pixel_values'], batch['questions'], batch['num_patches_list']).hidden_states[-1]

    def forward(self, batch):
        from transformers.feature_extraction_utils import BatchFeature
        parameter = next(self.action_head.parameters())
        hidden = self.encode(batch).to(parameter)
        if hidden.shape[-1] != self.width:
            raise ValueError(f'Expected native hidden width {self.width}, got {hidden.shape[-1]}')
        history = batch['history_trajectory'].to(parameter).flatten(1)
        status = batch['status_feature'].to(parameter)
        data = {'state': torch.cat([status, history], 1), 'his_traj': history, 'status_feature': status}
        if self.training:
            data['action'] = batch['trajectory'].to(parameter)
            return self.action_head(hidden, BatchFeature(data))
        return self.action_head.get_action(hidden, BatchFeature(data))

    def get_checkpoint_metadata(self):
        return {'model': 'drivebase', 'width': self.width, 'unmerged_adapter': self.adapt, 'steps': self.steps}


Model = DriveBaseModel
