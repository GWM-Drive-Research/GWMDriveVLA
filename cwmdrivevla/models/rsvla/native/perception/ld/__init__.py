"""Vectorized lane / map-element detection head (Sparse-MapTR Path A)."""

from .contract import (
    LANE_TYPE_TO_CLASS,
    LD_BATCH_KEYS,
    LD_CLASS_VOCABULARY,
    LD_NATIVE_POINTS,
    LD_NUM_CLASSES,
    LD_NUM_QUERIES,
    LD_POINTS,
    LD_ROI_M,
    LD_TARGET_SLOTS,
)
from .decoder import SparseLDQueryDecoder
from .loss import LDLossResult, compute_ld_loss
from .metrics import (
    LDMetricResult,
    compute_ld_metrics,
    compute_ld_metrics_from_pred_ld,
    ld_metric_result_to_dict,
    prediction_from_pred_ld,
)
from .targets import build_ld_targets

__all__ = [
    "LANE_TYPE_TO_CLASS",
    "LDLossResult",
    "LDMetricResult",
    "LD_BATCH_KEYS",
    "LD_CLASS_VOCABULARY",
    "LD_NATIVE_POINTS",
    "LD_NUM_CLASSES",
    "LD_NUM_QUERIES",
    "LD_POINTS",
    "LD_ROI_M",
    "LD_TARGET_SLOTS",
    "SparseLDQueryDecoder",
    "build_ld_targets",
    "compute_ld_loss",
    "compute_ld_metrics",
    "compute_ld_metrics_from_pred_ld",
    "ld_metric_result_to_dict",
    "prediction_from_pred_ld",
]
