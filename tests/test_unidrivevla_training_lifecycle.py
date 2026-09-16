import itertools
import json
from types import SimpleNamespace

import pytest
import torch

from cwmdrivevla.engine.processor import BaseProcessor
from cwmdrivevla.models.unidrivevla.trainer import UniDriveVLATrainer
from cwmdrivevla.models.unidrivevla.unidrivevla import UniDriveVLAModel


class TinyNative(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(2.0))
        self.seen = []

    def forward(self, **batch):
        self.seen.append(float(self.weight.detach()))
        return {'loss_planning': self.weight.square()}


class SmallTrainer(UniDriveVLATrainer):
    # Only the optional MMCV dependency is replaced: the real shared loop,
    # UniDrive model loss, scheduler, policy defaults and EMA are exercised.
    def build_optimizer(self):
        return torch.optim.SGD(self.model.native_model.parameters(), lr=0.1)


def make_trainer(tmp_path, *, iterations=5, accumulation=4, ema=True):
    ds = tmp_path / 'zero.json'
    ds.write_text(json.dumps({'gradient_accumulation_steps': accumulation,
                             'gradient_clipping': 1.0,
                             'zero_optimization': {'stage': 1},
                             'bf16': {'enabled': True}}), encoding='utf-8')
    official = {
        'deepspeed': True, 'deepspeed_config': str(ds),
        'runner': {'type': 'IterBasedRunner', 'max_iters': iterations},
        'optimizer_config': {'grad_clip': None},
        'lr_config': {'policy': 'CosineAnnealing', 'warmup': 'linear',
                      'warmup_iters': 2, 'warmup_ratio': 1 / 3, 'min_lr_ratio': 0.1},
        'custom_hooks': [{'type': 'EMAHook', 'momentum': 0.2, 'interval': 1,
                          'warm_up': 4, 'priority': 'VERY_HIGH'}] if ema else [],
    }
    config = {'MODEL': {'NAME': 'UniDriveVLA'}, 'DATA': {'TASKS': {'planning': {}}},
              'TRAINER': {'AMP': False}}
    model = UniDriveVLAModel(config, native_model=TinyNative(), official_config=official,
                            native_transform=None, configured_num_gpus=None,
                            runtime_num_gpus=1, flavor='nuscenes')
    return SmallTrainer(config, model=model, processor=BaseProcessor(config),
                        train_loader=itertools.repeat({}), device='cpu')


def test_default_policy_consumes_actual_deepspeed_accumulation_and_clip(tmp_path):
    trainer = make_trainer(tmp_path)
    assert trainer.gradient_accumulation_steps == 4
    assert trainer.max_grad_norm == 1.0


def test_official_iterations_do_not_become_optimizer_steps_or_flush_tail(tmp_path):
    trainer = make_trainer(tmp_path)
    summary = trainer.train()
    assert len(trainer.model.native_model.seen) == 5
    assert summary.steps == 1
    assert trainer.micro_step == 5
    # SGD updates at micro-iteration 3 using its cosine LR and clipped norm.
    lr_at_update = 0.1 * (0.1 + 0.9 * (1 + torch.cos(torch.tensor(3 * torch.pi / 5)).item()) / 2)
    assert trainer.model.native_model.weight.item() == pytest.approx(2 - lr_at_update, abs=1e-6)


def test_ema_runs_before_optimizer_like_very_high_official_hook(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.train()
    native = trainer.model.native_model
    # Iterations 0..3 see the unchanged weight, then iteration 4 sees update 1.
    assert native.ema_weight.item() == pytest.approx(0.8 * 2 + 0.2 * native.seen[4], abs=1e-6)


def test_checkpoint_preserves_micro_iteration_pending_gradient_and_ema(tmp_path):
    trainer = make_trainer(tmp_path)
    trainer.train()
    saved = trainer.save_checkpoint(tmp_path / 'resume.pt')
    reference = make_trainer(tmp_path)
    reference.load_checkpoint(saved)
    assert reference.micro_step == 5
    assert reference.global_step == 1
    torch.testing.assert_close(reference.model.native_model.weight.grad,
                               trainer.model.native_model.weight.grad)
    torch.testing.assert_close(reference.model.native_model.ema_weight,
                               trainer.model.native_model.ema_weight)
    # Continuing to optimizer step 2 must use the pending gradient, not reset it.
    trainer.train(max_steps=2)
    reference.train(max_steps=2)
    torch.testing.assert_close(reference.model.native_model.weight,
                               trainer.model.native_model.weight)


@pytest.mark.parametrize('corruption', ['count', 'shape', 'unknown', 'accumulation'])
def test_invalid_pending_checkpoint_is_rejected_before_model_mutation(tmp_path, corruption):
    trainer = make_trainer(tmp_path)
    trainer.train()
    saved = trainer.save_checkpoint(tmp_path / 'bad.pt')
    state = torch.load(saved, weights_only=False)
    if corruption == 'count':
        state['pending_micro_steps'] = 4
    elif corruption == 'shape':
        state['gradients']['native_model.weight'] = torch.ones(2)
    elif corruption == 'unknown':
        state['gradients']['unknown_weight'] = torch.ones(1)
    else:
        state['gradient_accumulation_steps'] = 8
    torch.save(state, saved)
    target = make_trainer(tmp_path)
    with pytest.raises((ValueError, TypeError), match='checkpoint|Checkpoint'):
        target.load_checkpoint(saved)
    assert target.model.native_model.weight.item() == 2.0


def test_inference_does_not_allocate_a_full_ema_copy(tmp_path):
    source = make_trainer(tmp_path)
    config = {'RUN': {'MODE': 'inference'}, 'MODEL': {'NAME': 'UniDriveVLA'},
              'DATA': {'TASKS': {'planning': {}}}, 'TRAINER': {'AMP': False}}
    model = UniDriveVLAModel(config, native_model=TinyNative(),
                            official_config=source.model.official_config,
                            native_transform=None, configured_num_gpus=None,
                            runtime_num_gpus=1, flavor='nuscenes')
    trainer = SmallTrainer(config, model=model, processor=BaseProcessor(config),
                           eval_loader=[{}], device='cpu')
    assert trainer._ema is None
    assert not any(name.startswith('ema_') for name, _ in model.native_model.named_buffers())
    source.train()
    checkpoint = source.save_checkpoint(tmp_path / 'inference.pt')
    result = trainer.load_checkpoint(checkpoint, strict=True)
    assert result.missing_keys == result.unexpected_keys == []
    torch.testing.assert_close(model.native_model.weight, source.model.native_model.weight)
    assert not any(name.startswith('ema_') for name, _ in model.native_model.named_buffers())


def test_inference_retains_strict_validation_of_unknown_ema_keys(tmp_path):
    trainer = make_trainer(tmp_path, ema=False)
    trainer.model.config['RUN'] = {'MODE': 'inference'}
    state = trainer.model.state_dict()
    state['ema_unknown'] = torch.tensor(0.)
    with pytest.raises(RuntimeError, match='Unexpected key'):
        trainer.model.load_state_dict(state, strict=True)


def test_epoch_only_limit_rejects_infinite_temporal_loader(tmp_path):
    trainer = make_trainer(tmp_path)
    class MarkedLoader:
        batch_sampler = SimpleNamespace(is_infinite=True)
        def __iter__(self):
            return iter([{}])
    trainer.train_loader = MarkedLoader()
    with pytest.raises(ValueError, match='infinite.*MAX_MICRO_STEPS|infinite.*max_steps'):
        trainer.train(epochs=1)
