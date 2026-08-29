"""Training lifecycle and native-model boundary contracts."""

from .batch import detach_to_cpu, infer_batch_size, move_to_device, unbatch_canonical
from .contracts import LossResult, NativeBatch, TaskPrediction
from .distributed import (
    ContinuousSceneDistributedEvalSampler,
    DistributedContext,
    DistributedEvalSampler,
    broadcast_error,
    broadcast_buffers,
    broadcast_module,
    finalize_distributed,
    gather_records,
    initialize_distributed,
    reduce_sum_count,
    sync_gradients,
)
from .manifest import (
    build_run_manifest,
    complete_run_manifest,
    path_metadata,
    sha256_file,
    write_run_manifest,
)
from .processor import BaseProcessor
from .trainer import BaseTrainer, EvaluationSummary, Trainer, TrainSummary


__all__ = [
    "ContinuousSceneDistributedEvalSampler",
    "BaseProcessor",
    "BaseTrainer",
    "DistributedContext",
    "DistributedEvalSampler",
    "broadcast_error",
    "broadcast_buffers",
    "broadcast_module",
    "finalize_distributed",
    "gather_records",
    "initialize_distributed",
    "reduce_sum_count",
    "sync_gradients",
    "EvaluationSummary",
    "LossResult",
    "NativeBatch",
    "TaskPrediction",
    "Trainer",
    "TrainSummary",
    "detach_to_cpu",
    "infer_batch_size",
    "build_run_manifest",
    "complete_run_manifest",
    "path_metadata",
    "sha256_file",
    "write_run_manifest",
    "move_to_device",
    "unbatch_canonical",
]
