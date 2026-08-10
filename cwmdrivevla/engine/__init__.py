"""Training lifecycle and native-model boundary contracts."""

from .batch import detach_to_cpu, infer_batch_size, move_to_device, unbatch_canonical
from .contracts import LossResult, NativeBatch, TaskPrediction
from .processor import BaseProcessor
from .trainer import EvaluationSummary, Trainer, TrainSummary


__all__ = [
    "BaseProcessor",
    "EvaluationSummary",
    "LossResult",
    "NativeBatch",
    "TaskPrediction",
    "Trainer",
    "TrainSummary",
    "detach_to_cpu",
    "infer_batch_size",
    "move_to_device",
    "unbatch_canonical",
]
