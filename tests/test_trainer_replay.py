"""Exact replay must continue distinct stochastic inputs, not restart an epoch."""

import random
import multiprocessing as mp
import socket
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset
import torch.distributed as dist

from cwmdrivevla.engine.contracts import LossResult
from cwmdrivevla.engine.trainer import BaseTrainer
from cwmdrivevla.models.base import BaseModel


class StochasticDataset(Dataset):
    sample_ids = ("a", "b", "c")

    def __len__(self):
        return 3

    def __getitem__(self, index):
        return {"x": torch.tensor(float(index + 1) + random.random() + np.random.rand())}


class StochasticModel(BaseModel):
    def __init__(self):
        super().__init__({})
        self.weight = torch.nn.Parameter(torch.tensor(0.25))

    def forward(self, batch):
        return (self.weight * batch["x"] + torch.rand(()) - 1).square().mean()

    def get_loss(self, output, batch):
        return LossResult(output)


def seed():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)


def trainer(*, accumulation=1, shuffle=False, workers=0, replay=True):
    return BaseTrainer(
        {"TRAINER": {"EXACT_REPLAY": replay, "REPLAY_DATA_ID": "generated-v1",
                     "GRADIENT_ACCUMULATION_STEPS": accumulation,
                     "FLUSH_PARTIAL_ACCUMULATION": False},
         "OPTIMIZATION": {"NAME": "SGD", "LR": 0.01}},
        model=StochasticModel(), device="cpu",
        train_loader=DataLoader(StochasticDataset(), batch_size=1, shuffle=shuffle,
                                num_workers=workers, generator=torch.Generator().manual_seed(42)),
    )


@pytest.mark.parametrize("split,total,shuffle", [(1,3,False),(3,5,False),(2,5,True)])
def test_resume_replays_cursor_and_all_rng(tmp_path, split, total, shuffle):
    seed()
    continuous = trainer(shuffle=shuffle)
    continuous.train(max_steps=total)
    expected = continuous.model.weight.detach().clone()
    expected_rng = (random.random(), np.random.rand(), torch.rand(()))
    seed()
    interrupted = trainer(shuffle=shuffle)
    interrupted.train(max_steps=split)
    path = interrupted.save_checkpoint(tmp_path / "checkpoint.pt")
    random.random()
    np.random.rand(13)
    torch.rand(23)  # Construction/restart may consume unrelated RNG.
    resumed = trainer(shuffle=shuffle)
    resumed.load_checkpoint(path)
    resumed.train(max_steps=total)
    assert torch.equal(resumed.model.weight, expected)
    assert random.random() == expected_rng[0]
    assert np.random.rand() == expected_rng[1]
    assert torch.equal(torch.rand(()), expected_rng[2])


def test_replay_rejects_worker_rng_without_state_protocol():
    with pytest.raises(ValueError, match="num_workers"):
        trainer(workers=1)


def test_replay_metadata_only_claims_validated_opt_in_support(tmp_path):
    from cwmdrivevla.utils.randomness import seed_runtime
    config = {"MODEL":{"NAME":"rsvla"},"RUN":{"SEED":5}}
    requested = seed_runtime(config)
    assert requested["exact_resume_requested"] is True
    assert requested["exact_resume_supported"] is False
    assert requested["replay_validation"] == "pending_trainer_validation"
    active = trainer()
    metadata = active.replay_metadata()
    assert metadata["exact_resume_supported"] is True
    assert metadata["replay_validation"] == "validated"
    assert metadata["replay_state_version"] == 2
    assert len(metadata["replay_settings_sha256"]) == 64
    assert "sample_ids" not in str(metadata) and "generated-v1" not in str(metadata)
    path = active.save_checkpoint(tmp_path/"active.pt")
    assert torch.load(path,weights_only=True)["replay_metadata"] == metadata
    legacy = trainer(replay=False)
    assert legacy.replay_metadata() == {}
    path = legacy.save_checkpoint(tmp_path/"legacy.pt")
    assert "replay_metadata" not in torch.load(path,weights_only=True)
    evaluation = BaseTrainer({"TRAINER":{"EXACT_REPLAY":True}},model=StochasticModel(),
                             device="cpu",eval_loader=[])
    assert evaluation.replay_metadata() == {}


def test_replay_rejects_data_identity_mismatch(tmp_path):
    source = trainer()
    source.train(max_steps=1)
    path = source.save_checkpoint(tmp_path / "checkpoint.pt")
    resumed = trainer()
    resumed.config["TRAINER"]["REPLAY_DATA_ID"] = "different-data"
    with pytest.raises(ValueError, match="replay.*settings|replay.*identity"):
        resumed.load_checkpoint(path)


@pytest.mark.parametrize("change", ["requested_amp", "effective_amp", "autocast_dtype",
    "model_dtype", "matmul_precision", "cuda_tf32", "cudnn_tf32", "bf16_reduction", "fp16_reduction"])
def test_replay_rejects_changed_precision_identity(monkeypatch, change):
    active = trainer()
    active.config["TRAINER"].update(AMP=False, AMP_DTYPE="bfloat16")
    active.amp_dtype = torch.bfloat16
    # Exercise replay validation without allocating a CUDA model. The effective
    # flags below are the runtime boundary populated by BaseTrainer on CUDA.
    if change in {"effective_amp", "autocast_dtype", "cuda_tf32", "cudnn_tf32",
                  "bf16_reduction", "fp16_reduction"}:
        active.device = torch.device("cuda")
    if change == "autocast_dtype":
        active._amp_enabled = True
    state = {"settings":active._replay.settings(), "epoch":0, "batch":0}
    active._replay.validate(state)  # Unchanged precision remains resumable.
    if change == "requested_amp":
        active.config["TRAINER"]["AMP"] = True
    elif change == "effective_amp":
        active._amp_enabled = True
    elif change == "autocast_dtype":
        active.amp_dtype = torch.float16
    elif change == "model_dtype":
        active.model.double()
    elif change == "matmul_precision":
        previous = torch.get_float32_matmul_precision()
        monkeypatch.setattr(torch, "get_float32_matmul_precision",
                            lambda: "medium" if previous != "medium" else "highest")
    else:
        backend, field = {
            "cuda_tf32": (torch.backends.cuda.matmul, "allow_tf32"),
            "cudnn_tf32": (torch.backends.cudnn, "allow_tf32"),
            "bf16_reduction": (torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"),
            "fp16_reduction": (torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction"),
        }[change]
        monkeypatch.setattr(backend, field, not getattr(backend, field))
    with pytest.raises(ValueError, match="replay.*settings|replay.*identity"):
        active._replay.validate(state)


@pytest.mark.parametrize("change", ["source", "horizon", "sampler_seed", "loader", "dataset"])
def test_unchanged_user_identity_cannot_hide_changed_runtime(tmp_path, change):
    source = trainer(shuffle=True)
    source.config["DATA"] = {"SOURCE":{"PATH":"generated-a", "HORIZON_N_FUTURE":64}}
    path = source.save_checkpoint(tmp_path/"checkpoint.pt")
    resumed = trainer(shuffle=True)
    resumed.config["DATA"] = {"SOURCE":{"PATH":"generated-a", "HORIZON_N_FUTURE":64}}
    if change == "source":
        resumed.config["DATA"]["SOURCE"]["PATH"] = "generated-b"
    elif change == "horizon":
        resumed.config["DATA"]["SOURCE"]["HORIZON_N_FUTURE"] = 32
    elif change == "sampler_seed":
        resumed.train_loader.sampler.generator.manual_seed(43)
    elif change == "loader":
        resumed.config["DATALOADER"] = {"DROP_LAST":True}
    else:
        resumed.train_loader.dataset.config = {"SOURCE":{"MIX_STRATEGY":"interleave_over"}}
    with pytest.raises(ValueError,match="replay.*settings|replay.*identity"):
        resumed.load_checkpoint(path)


class BucketDataset(StochasticDataset):
    sample_ids = tuple(str(i) for i in range(7))
    bucket_ids = ("a","a","b","b","b","b","b")
    source_shard_ids = ("a0","a1","b0","b0","b1","b1","b1")
    def __len__(self):
        return len(self.sample_ids)


def mixed_trainer():
    from cwmdrivevla.datasets.pd.sampling import NativeSourceSampler
    dataset = BucketDataset()
    sampler = NativeSourceSampler(dataset,strategy="interleave_over",bucket_order=["a","b"],
        probabilities=[.4,.6],seed=19,shuffle_buffer_size=3,training=True)
    return BaseTrainer({"TRAINER":{"EXACT_REPLAY":True,"REPLAY_DATA_ID":"buckets-v1"},
        "OPTIMIZATION":{"NAME":"AdamW","LR":.01}},model=StochasticModel(),device="cpu",
        train_loader=DataLoader(dataset,batch_size=1,sampler=sampler))


def test_native_mixing_replays_across_variable_length_epochs(tmp_path):
    seed()
    continuous = mixed_trainer()
    continuous.train(max_steps=25)
    expected = continuous.model.weight.detach().clone()
    seed()
    interrupted = mixed_trainer()
    interrupted.train(max_steps=17)
    path = interrupted.save_checkpoint(tmp_path/"checkpoint.pt")
    resumed = mixed_trainer()
    resumed.load_checkpoint(path)
    resumed.train(max_steps=25)
    assert torch.equal(resumed.model.weight,expected)
    changed = mixed_trainer()
    changed.train_loader.sampler.probabilities = np.array([.5,.5])
    with pytest.raises(ValueError,match="replay.*settings|replay.*identity"):
        changed.load_checkpoint(path)


class ScheduledTrainer(BaseTrainer):
    def build_scheduler(self):
        return torch.optim.lr_scheduler.LambdaLR(self.optimizer,lambda step: max(0.,1-step/8))


def scheduled_trainer(distributed=None):
    dataset = BucketDataset() if distributed else StochasticDataset()
    sampler = None
    if distributed:
        sampler = torch.utils.data.DistributedSampler(dataset,num_replicas=2,
            rank=distributed.rank,shuffle=True,seed=13,drop_last=True)
    return ScheduledTrainer({"TRAINER":{"EXACT_REPLAY":True,"REPLAY_DATA_ID":"partial-v1",
        "GRADIENT_ACCUMULATION_STEPS":2,"FLUSH_PARTIAL_ACCUMULATION":False},
        "OPTIMIZATION":{"NAME":"AdamW","LR":.01}},model=StochasticModel(),device="cpu",
        distributed=distributed, train_loader=DataLoader(dataset,batch_size=1,sampler=sampler,
            generator=torch.Generator().manual_seed(51)))


def assert_partial_replay(tmp_path, distributed=None):
    rank = distributed.rank if distributed else 0
    def local_seed():
        random.seed(100+rank)
        np.random.seed(100+rank)
        torch.manual_seed(100+rank)
    local_seed()
    continuous = scheduled_trainer(distributed)
    continuous.train(epochs=3)
    expected = continuous.model.weight.detach().clone()
    expected_gradient = continuous.model.weight.grad.clone()
    expected_rng = (random.random(),np.random.rand(),torch.rand(()))
    local_seed()
    interrupted = scheduled_trainer(distributed)
    interrupted.config["TRAINER"].update(CHECKPOINT_EVERY_STEPS=1,CHECKPOINT_DIR=str(tmp_path))
    interrupted.train(epochs=1)
    assert (tmp_path/"checkpoint_latest.pt").is_file()
    assert interrupted._pending_micro_steps == 1
    path = interrupted.save_checkpoint(tmp_path/"checkpoint.pt")
    if distributed:
        dist.barrier()
    random.random()
    np.random.rand(19)
    torch.rand(21)
    resumed = scheduled_trainer(distributed)
    resumed.load_checkpoint(path)
    resumed.train(epochs=3)
    torch.testing.assert_close(resumed.model.weight,expected,rtol=0,atol=0)
    torch.testing.assert_close(resumed.model.weight.grad,expected_gradient,rtol=1e-6,atol=1e-7)
    assert resumed.schedulers[0].state_dict() == continuous.schedulers[0].state_dict()
    assert resumed.optimizer.param_groups[0]["lr"] == continuous.optimizer.param_groups[0]["lr"]
    assert resumed.micro_step == continuous.micro_step == 9
    for key,value in continuous.optimizer.state[continuous.model.weight].items():
        torch.testing.assert_close(resumed.optimizer.state[resumed.model.weight][key],value,rtol=0,atol=0)
    assert random.random() == expected_rng[0]
    assert np.random.rand() == expected_rng[1]
    assert torch.equal(torch.rand(()),expected_rng[2])


def test_resume_preserves_partial_accumulation_adamw_scheduler_and_rng(tmp_path):
    assert_partial_replay(tmp_path)


def _replay_worker(rank,port,output,queue):
    try:
        from datetime import timedelta
        from cwmdrivevla.engine.distributed import DistributedContext
        dist.init_process_group("gloo",init_method=f"tcp://127.0.0.1:{port}",rank=rank,
                                world_size=2,timeout=timedelta(seconds=35))
        context = DistributedContext(True,rank,2,rank,torch.device("cpu"),"gloo")
        assert_partial_replay(Path(output),context)
        queue.put({"rank":rank})
    except Exception as exc:
        import traceback
        queue.put({"rank":rank,"error":traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(),reason="Gloo unavailable")
def test_two_rank_replay_keeps_rank_local_rng_and_partial_gradients(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    context = mp.get_context("spawn")
    queue = context.Queue()
    processes = [context.Process(target=_replay_worker,args=(rank,port,str(tmp_path),queue)) for rank in range(2)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=45)
    for process in processes:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        assert process.exitcode == 0
    results = [queue.get(timeout=5) for _ in range(2)]
    assert not [result for result in results if "error" in result],results
