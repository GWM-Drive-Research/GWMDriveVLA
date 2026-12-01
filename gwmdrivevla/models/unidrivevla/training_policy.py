# Modified for GWMDriveVLA: package namespace and integration names.
"""Translate the pinned official training policy without importing its runner."""
from collections.abc import Mapping
import json
from pathlib import Path

import torch

from gwmdrivevla.utils.config import ModelConfigError


def value(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def trainer_defaults(official):
    defaults = {'SCHEDULER_INTERVAL': 'micro_step', 'FLUSH_PARTIAL_ACCUMULATION': False}
    runner = value(official, 'runner', {})
    maximum = value(runner, 'max_iters')
    if maximum is not None:
        defaults['MAX_MICRO_STEPS'] = int(maximum)
    clipping = value(value(official, 'optimizer_config', {}), 'grad_clip')
    if clipping:
        defaults['MAX_GRAD_NORM'] = float(value(clipping, 'max_norm'))
        defaults['GRAD_NORM_TYPE'] = float(value(clipping, 'norm_type', 2.0))
    if value(official, 'deepspeed', False):
        source = value(official, 'deepspeed_config')
        if not source:
            raise ModelConfigError('UniDriveVLA training requires the official DeepSpeed configuration')
        if isinstance(source, Mapping):
            policy = dict(source)
        else:
            with Path(source).open(encoding='utf-8') as stream:
                policy = json.load(stream)
        # This is the pinned build_ZeROddp fallback for an absent/auto value.
        accumulation = policy.get('gradient_accumulation_steps', 2)
        if accumulation == 'auto':
            accumulation = 2
        if isinstance(accumulation, bool) or int(accumulation) != accumulation or accumulation < 1:
            raise ModelConfigError('UniDriveVLA gradient_accumulation_steps must be a positive integer')
        defaults['GRADIENT_ACCUMULATION_STEPS'] = int(accumulation)
        clip = policy.get('gradient_clipping', 0.0)
        if not isinstance(clip, (int, float)) or clip < 0:
            raise ModelConfigError('UniDriveVLA gradient_clipping must be a nonnegative number')
        if clip:
            defaults['MAX_GRAD_NORM'] = float(clip)
            defaults['GRAD_NORM_TYPE'] = 2.0
    return defaults


class IterationEMA:
    """Pinned MMCV EMAHook's VERY_HIGH, pre-optimizer iteration update.

    IterBasedRunner invokes generic before/after_epoch, not the hook's
    before/after_train_epoch. Its EMA weights are buffers; it does not swap
    inference weights at every data-loader exhaustion or checkpoint.
    """

    def __init__(self, model, config):
        self.model = model
        self.interval = int(value(config, 'interval', 1))
        self.warm_up = int(value(config, 'warm_up', 100))
        momentum = float(value(config, 'momentum', 0.0002))
        if self.interval < 1 or self.warm_up < 1 or not 0 < momentum < 1:
            raise ModelConfigError('Invalid UniDriveVLA EMA interval, warm_up or momentum')
        if value(config, 'resume_from'):
            raise ModelConfigError('Resume EMA with the framework Trainer checkpoint, not EMAHook.resume_from')
        self.momentum = momentum ** self.interval
        self.parameters = dict(model.named_parameters())
        self.names = {name: 'ema_' + name.replace('.', '_') for name in self.parameters}
        if len(set(self.names.values())) != len(self.names):
            raise ModelConfigError('UniDriveVLA EMA buffer names collide')
        for name, parameter in self.parameters.items():
            buffer_name = self.names[name]
            if hasattr(model, buffer_name):
                raise ModelConfigError('UniDriveVLA EMA buffer already exists: ' + buffer_name)
            model.register_buffer(buffer_name, parameter.detach().clone())

    @torch.no_grad()
    def update(self, iteration):
        if iteration % self.interval:
            return
        momentum = min(self.momentum, (1 + iteration) / (self.warm_up + iteration))
        for name, parameter in self.parameters.items():
            buffer = getattr(self.model, self.names[name])
            buffer.mul_(1 - momentum).add_(parameter.detach(), alpha=momentum)
