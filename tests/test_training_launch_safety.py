import importlib.util
import json
from pathlib import Path

import pytest
import torch

from cwmdrivevla.engine import LossResult
from cwmdrivevla.engine.trainer import BaseTrainer


ROOT = Path(__file__).resolve().parents[1]


def train_entry():
    spec = importlib.util.spec_from_file_location('train_entry', ROOT / 'tools/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('config', [
    {'data': {'split': 'train'}}, {'DATA_CONFIG': {'SPLIT': 'train'}},
    {'DATASET': 'Tiny', 'SPLIT': 'train'},
])
def test_split_guard_uses_effective_data_config(tmp_path, config):
    train_entry().validate_training_run(config, tmp_path / 'new')


def test_existing_output_without_checkpoint_is_rejected(tmp_path):
    (tmp_path / 'notes.txt').write_text('preserve me')
    with pytest.raises(FileExistsError):
        train_entry().validate_training_run({'DATA': {'SPLIT': 'train'}}, tmp_path)
    assert (tmp_path / 'notes.txt').read_text() == 'preserve me'


def test_output_claim_is_atomic(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    module = train_entry()
    barrier = Barrier(2)
    destination = tmp_path / 'fresh'

    def claim():
        barrier.wait(timeout=10)
        try:
            module.claim_training_output({'DATA': {'SPLIT': 'train'}}, destination)
        except FileExistsError:
            return 'rejected'
        return 'claimed'

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: claim(), range(2)))
    assert sorted(results) == ['claimed', 'rejected']
    assert destination.is_dir()


def _distributed_cli_worker(rank, root, forbidden_rank):
    import sys
    from datetime import timedelta
    from types import ModuleType, SimpleNamespace
    import torch.distributed as dist
    from cwmdrivevla.engine.distributed import DistributedContext
    import cwmdrivevla.datasets
    import cwmdrivevla.models

    root = Path(root)
    dist.init_process_group('gloo', init_method=(root / 'rendezvous').as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=45))
    context = DistributedContext(True, rank, 2, rank, torch.device('cpu'), 'gloo')
    module = train_entry()
    module.initialize_distributed = lambda: context
    loader = [0]

    class Loader(list):
        dataset = [0]

    class Trainer:
        model = SimpleNamespace()

        def train(self, **kwargs):
            if rank == forbidden_rank:
                bad = ModuleType('synthetic_forbidden_training_dependency')
                bad.__file__ = '/test/third_party/upstream/model.py'
                sys.modules[bad.__name__] = bad
            return SimpleNamespace(steps=1, mean_loss=1.0)

        def save_checkpoint(self, path):
            if rank == 0:
                path.write_text('checkpoint')
            return path

    cwmdrivevla.datasets.build_dataloader = lambda *a, **k: Loader(loader)
    cwmdrivevla.models.build_trainer = lambda *a, **k: Trainer()
    try:
        module.main(['--config', str(root / 'config.yaml'),
                     '--output-dir', str(root / 'run')])
        result = {'status': 'completed'}
    except Exception as exc:
        result = {'status': 'failed', 'error': str(exc)}
    (root / f'rank{rank}.json').write_text(json.dumps(result))


@pytest.mark.parametrize('forbidden_rank', [-1, 1])
def test_rank_wide_import_validation_precedes_checkpoint(tmp_path, forbidden_rank):
    import torch.multiprocessing as mp
    (tmp_path / 'config.yaml').write_text('MODEL:\n  NAME: Tiny\nDATA:\n  NAME: Tiny\n  SPLIT: train\n')
    mp.spawn(_distributed_cli_worker, args=(str(tmp_path), forbidden_rank), nprocs=2, join=True)
    results = [json.loads((tmp_path / f'rank{rank}.json').read_text()) for rank in range(2)]
    manifest = json.loads((tmp_path / 'run/run_manifest.json').read_text())
    if forbidden_rank == -1:
        assert all(r['status'] == 'completed' for r in results), results
        assert manifest['status'] == 'completed'
        assert (tmp_path / 'run/checkpoint.pt').exists()
    else:
        assert all(r['status'] == 'failed' and 'third_party' in r['error'] for r in results), results
        assert manifest['status'] == 'failed'
        assert not (tmp_path / 'run/checkpoint.pt').exists()


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        return (self.weight - batch['target']).square()

    def get_loss(self, output, batch):
        return LossResult(output, {})


def test_progress_records_real_optimizer_steps_and_reload(tmp_path):
    path = tmp_path / 'progress.jsonl'
    cfg = {'MODEL': {'NAME': 'Tiny'}, 'TRAINER': {
        'AMP': False, 'GRADIENT_ACCUMULATION_STEPS': 2,
        'PROGRESS_PATH': str(path), 'CHECK_FINITE_GRADIENTS': True}}
    loader = [{'target': torch.tensor(0.0)}] * 4
    trainer = BaseTrainer(cfg, model=Tiny(), train_loader=loader, device='cpu')
    summary = trainer.train(max_steps=2)
    records = [json.loads(x) for x in path.read_text().splitlines()]
    assert [r['micro_step'] for r in records] == [1, 2, 3, 4]
    assert [r['global_step'] for r in records] == [0, 1, 1, 2]
    assert all(r['loss'] >= 0 for r in records)
    assert records[-1]['gradient_l2'] > 0
    assert summary.steps == 2
    checkpoint = trainer.save_checkpoint(tmp_path / 'checkpoint.pt')
    other = BaseTrainer(cfg, model=Tiny(), train_loader=loader, device='cpu')
    other.load_checkpoint(checkpoint)
    assert other.global_step == 2
    assert torch.equal(other.model.weight, trainer.model.weight)
    assert other.train(max_steps=3).steps == 3


def test_nonfinite_gradient_is_rejected_before_update():
    cfg = {'MODEL': {'NAME': 'Tiny'}, 'TRAINER': {
        'AMP': False, 'CHECK_FINITE_GRADIENTS': True}}
    trainer = BaseTrainer(cfg, model=Tiny(), train_loader=[], device='cpu')
    before = trainer.model.weight.detach().clone()
    trainer.model.weight.grad = torch.tensor(float('inf'))
    with pytest.raises(FloatingPointError, match='gradient'):
        trainer._step_optimizers()
    assert torch.equal(before, trainer.model.weight)
    assert trainer.global_step == 0


def test_cli_seed_and_train_split_guard(tmp_path):
    spec = importlib.util.spec_from_file_location('train_entry', ROOT / 'tools/train.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Defer the default until YAML is loaded, so RUN.SEED is not overwritten.
    # The public-runner test separately checks the effective v2 fallback of 42.
    assert module.build_parser().parse_args(['--config', 'a.yaml']).seed is None
    with pytest.raises(ValueError, match='training split'):
        module.validate_training_run({'DATA': {'SPLIT': 'val'}}, tmp_path / 'new')
    module.validate_training_run({'DATA': {'SPLIT': 'train'}}, tmp_path / 'new')
    (tmp_path / 'checkpoint.pt').touch()
    with pytest.raises(FileExistsError):
        module.validate_training_run({'DATA': {'SPLIT': 'train'}}, tmp_path)


def test_shipped_autovla_sft_has_native_scheduler(tmp_path):
    import yaml
    from cwmdrivevla.models.autovla.configuration import compile_autovla_config
    cfg = yaml.safe_load((ROOT / 'cfgs/autovla/navsim_sft_train.yaml').read_text())
    cfg['MODEL']['ASSET_ROOT'] = str(tmp_path)
    native = compile_autovla_config(cfg)
    assert native['training']['lr_warmup_step'] == 500
    assert native['training']['lr_step_frequency'] == 2000
    assert native['training']['lr_step_gamma'] == .98
