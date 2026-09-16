"""Regression tests for bounded epoch runs and their saved-weight evaluation."""
import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

from cwmdrivevla.engine import LossResult
from cwmdrivevla.engine.trainer import BaseTrainer

ROOT = Path(__file__).resolve().parents[1]


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))

    def forward(self, batch):
        return self.weight.square()

    def get_loss(self, output, batch):
        return LossResult(output, {})


def test_periodic_checkpoint_survives_later_batch_failure(tmp_path):
    def data():
        yield {}
        yield {}
        raise RuntimeError('later batch failed')
    cfg = {'MODEL': {'NAME': 'Tiny'}, 'TRAINER': {
        'AMP': False, 'CHECKPOINT_EVERY_STEPS': 2,
        'CHECKPOINT_DIR': str(tmp_path)}}
    trainer = BaseTrainer(cfg, model=Tiny(), train_loader=data(), device='cpu')
    with pytest.raises(RuntimeError, match='later batch'):
        trainer.train(max_steps=3)
    assert (tmp_path / 'checkpoint_latest.pt').exists()
    saved = torch.load(tmp_path / 'checkpoint_latest.pt', weights_only=False)
    assert saved['global_step'] == 2
    assert len(saved['optimizers']) == 1


def test_failed_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    trainer = BaseTrainer({'MODEL': {'NAME': 'Tiny'}}, model=Tiny(), train_loader=[], device='cpu')
    target = tmp_path / 'checkpoint.pt'
    target.write_bytes(b'previous checkpoint')

    def fail_save(obj, path):
        Path(path).write_bytes(b'partial')
        raise OSError('disk error')
    monkeypatch.setattr(torch, 'save', fail_save)
    with pytest.raises(OSError, match='disk error'):
        trainer.save_checkpoint(target)
    assert target.read_bytes() == b'previous checkpoint'
    assert sorted(p.name for p in tmp_path.iterdir()) == ['checkpoint.pt']


def _shell(script, env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(('TRAIN_', 'TEST_', 'EVAL_', 'DRY_RUN', 'GPU_NUM_'))}
    return subprocess.run(['bash', str(ROOT / 'scripts' / script)], cwd=ROOT,
                          env=dict(clean, **env), text=True, capture_output=True)


def test_epoch_wrapper_passes_epochs_without_step_limit():
    result = _shell('train_autovla_navsim.sh', {
        'DRY_RUN': '1', 'TRAIN_PYTHON': '/not/a/python', 'TRAIN_EPOCHS': '1',
        'GPU_NUM_PER_NODE': '8', 'TRAIN_CHECKPOINT_EVERY_STEPS': '500'})
    assert result.returncode == 0, result.stderr
    assert '--epochs 1' in result.stdout
    assert '--max-steps' not in result.stdout
    assert '--checkpoint-every-steps 500' in result.stdout


def test_epoch_wrapper_rejects_ambiguous_limits():
    result = _shell('train_autovla_navsim.sh', {
        'DRY_RUN': '1', 'TRAIN_PYTHON': '/not/a/python', 'TRAIN_EPOCHS': '1', 'TRAIN_MAX_STEPS': '2'})
    assert result.returncode != 0


@pytest.mark.parametrize('model', ['autovla_navsim', 'opendrivevla_nuscenes', 'drivemoe_bench2drive', 'unidrivevla_nuscenes'])
def test_test_wrapper_requires_and_forwards_new_checkpoint(tmp_path, model):
    checkpoint = tmp_path / 'new weights.pt'
    checkpoint.touch()
    result = _shell('test_' + model + '.sh', {
        'DRY_RUN': '1', 'TEST_PYTHON': '/not/a/python', 'GPU_NUM_PER_NODE': '8',
        'TEST_CHECKPOINT': str(checkpoint), 'TEST_OUTPUT_DIR': str(tmp_path / 'new_test')})
    assert result.returncode == 0, result.stderr
    # Actual rendered argv must include the caller's weight, never silently use release weights.
    import shlex
    command = shlex.split(result.stdout.splitlines()[-1])
    assert command[command.index('--checkpoint') + 1] == str(checkpoint)
    assert command[command.index('--output-dir') + 1] == str(tmp_path / 'new_test')
    assert any(x == '--nproc_per_node=8' for x in command)


def test_test_wrapper_rejects_missing_checkpoint(tmp_path):
    result = _shell('test_opendrivevla_nuscenes.sh', {
        'TEST_PYTHON': '/not/a/python', 'TEST_CHECKPOINT': str(tmp_path / 'missing')})
    assert result.returncode != 0
    assert 'checkpoint' in result.stderr.lower()


def test_test_wrapper_exposes_isolated_dependency_overlay(tmp_path):
    interpreter = tmp_path / 'python-probe'
    interpreter.write_text('#!/bin/bash\nprintf "%s\\n" "$PYTHONPATH"\n')
    interpreter.chmod(0o755)
    checkpoint = tmp_path / 'checkpoint.pt'
    checkpoint.touch()
    overlay = tmp_path / 'isolated_mmcv'
    overlay.mkdir()
    result = _shell('test_opendrivevla_nuscenes.sh', {
        'TEST_PYTHON': str(interpreter), 'GPU_NUM_PER_NODE': '1',
        'TEST_CHECKPOINT': str(checkpoint), 'TEST_OUTPUT_DIR': str(tmp_path / 'test'),
        'TEST_EXTRA_PYTHONPATH': str(overlay)})
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1].split(':') == [str(ROOT), str(overlay)]


@pytest.mark.parametrize('training_fails', [False, True, 'launch_error'])
def test_sequence_only_tests_successful_new_training_checkpoint(tmp_path, training_fails):
    import importlib.util
    spec = importlib.util.spec_from_file_location('sequence', ROOT / 'tools/train_test_sequence.py')
    assert spec.origin and Path(spec.origin).is_file(), 'Missing train/test sequence entry'
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    repo = tmp_path / 'repo'
    (repo / 'scripts').mkdir(parents=True)
    train = repo / 'scripts/train.sh'
    train.write_text('''#!/bin/bash
set -eu
if [[ "${FAIL_TRAIN:-0}" == 1 ]]; then exit 7; fi
mkdir "$TRAIN_OUTPUT_DIR"
printf '{"status":"completed"}' > "$TRAIN_OUTPUT_DIR/run_manifest.json"
printf 'new model' > "$TRAIN_OUTPUT_DIR/checkpoint.pt"
''')
    test = repo / 'scripts/test.sh'
    test.write_text('''#!/bin/bash
set -eu
[[ "$(cat "$TEST_CHECKPOINT")" == 'new model' ]]
mkdir "$TEST_OUTPUT_DIR"
printf '{"status":"completed"}' > "$TEST_OUTPUT_DIR/run_manifest.json"
printf '%s' "$TEST_CHECKPOINT" > "$TEST_OUTPUT_DIR/used_checkpoint.txt"
''')
    cfg = tmp_path / 'config.yaml'
    cfg.write_text('DATA: {}')
    plan = {'models': [{'name': 'tiny', 'python': 'python', 'train_script': 'scripts/train.sh',
                       'test_script': 'scripts/test.sh', 'train_config': str(cfg),
                       'test_config': str(cfg), 'epochs': 1, 'gpus': 1, 'timeout_seconds': 20}]}
    monkey = pytest.MonkeyPatch()
    monkey.setenv('FAIL_TRAIN', '1' if training_fails else '0')
    if training_fails == 'launch_error':
        def fail_launch(*args, **kwargs):
            raise OSError('cannot launch process')
        monkey.setattr(module.subprocess, 'Popen', fail_launch)
    try:
        result = module.run_plan(plan, repo, tmp_path / 'results')
    finally:
        monkey.undo()
    if training_fails:
        assert result['status'] == 'failed'
        assert not (tmp_path / 'results/tiny/test').exists()
        if training_fails == 'launch_error':
            saved = json.loads((tmp_path / 'results/status.json').read_text())
            assert saved['status'] == 'failed'
            assert 'cannot launch' in saved['models'][0]['stages'][0]['error']
    else:
        assert result['status'] == 'completed'
        used = (tmp_path / 'results/tiny/test/used_checkpoint.txt').read_text()
        assert used == str(tmp_path / 'results/tiny/train/checkpoint.pt')
