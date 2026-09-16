"""Exact rectangular linear-sum assignment for LD query/teacher matching.

Self-contained shortest-augmenting-path (Jonker-Volgenant style) solver ported
from the lerobot native perception matcher, so LD training does not depend on
SciPy being installed in the training image.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

_MATCHING_COST_LIMIT = 1.0e6


@dataclass(frozen=True)
class LDMatch:
    """One batch item's assignment between LD queries and teacher slots.

    ``prediction_indices`` indexes the query axis and ``target_indices`` indexes
    the fixed teacher slot axis; both are 1-D ``long`` tensors of equal length.
    """

    prediction_indices: Tensor
    target_indices: Tensor

    def __len__(self) -> int:
        return int(self.prediction_indices.numel())


def _exact_linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(n^3) shortest-augmenting-path assignment for finite costs."""
    transposed = cost_matrix.shape[0] > cost_matrix.shape[1]
    working = cost_matrix.T if transposed else cost_matrix
    row_count, col_count = working.shape
    row_potential = np.zeros(row_count + 1, dtype=np.float64)
    col_potential = np.zeros(col_count + 1, dtype=np.float64)
    matched_row = np.zeros(col_count + 1, dtype=np.int64)
    predecessor = np.zeros(col_count + 1, dtype=np.int64)

    for row in range(1, row_count + 1):
        matched_row[0] = row
        min_value = np.full(col_count + 1, np.inf, dtype=np.float64)
        used = np.zeros(col_count + 1, dtype=bool)
        column = 0
        while True:
            used[column] = True
            current_row = matched_row[column]
            available = ~used[1:]
            reduced = working[current_row - 1] - row_potential[current_row] - col_potential[1:]
            improved = available & (reduced < min_value[1:])
            min_value[1:][improved] = reduced[improved]
            predecessor[1:][improved] = column
            available_minimum = np.where(available, min_value[1:], np.inf)
            next_offset = int(np.argmin(available_minimum))
            delta = available_minimum[next_offset]
            next_column = next_offset + 1
            used_columns = np.nonzero(used)[0]
            row_potential[matched_row[used_columns]] += delta
            col_potential[used_columns] -= delta
            min_value[1:][available] -= delta
            column = next_column
            if matched_row[column] == 0:
                break
        while True:
            previous = predecessor[column]
            matched_row[column] = matched_row[previous]
            column = previous
            if column == 0:
                break

    rows = np.asarray(
        [matched_row[column] - 1 for column in range(1, col_count + 1) if matched_row[column]],
        dtype=np.int64,
    )
    columns = np.asarray(
        [column - 1 for column in range(1, col_count + 1) if matched_row[column]],
        dtype=np.int64,
    )
    if transposed:
        rows, columns = columns, rows
    order = np.argsort(rows, kind="stable")
    return rows[order], columns[order]


def solve_linear_sum_assignment(cost_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve a finite rectangular assignment, failing closed on bad costs."""
    cost_matrix = np.asarray(cost_matrix, dtype=np.float64)
    if cost_matrix.ndim != 2:
        raise ValueError("Linear-assignment cost matrix must be 2-D.")
    if not np.isfinite(cost_matrix).all():
        raise ValueError("Linear-assignment cost matrix contains non-finite values.")
    if np.abs(cost_matrix).max(initial=0.0) > _MATCHING_COST_LIMIT:
        raise ValueError(f"Linear-assignment costs must be within +/-{_MATCHING_COST_LIMIT:g}.")
    row_count, col_count = cost_matrix.shape
    if row_count == 0 or col_count == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    return _exact_linear_sum_assignment(cost_matrix)


def empty_match(device: torch.device) -> LDMatch:
    """An assignment with no matched pair, used for LD-unavailable batch items."""
    empty = torch.empty(0, dtype=torch.long, device=device)
    return LDMatch(empty, empty)


__all__ = ["LDMatch", "empty_match", "solve_linear_sum_assignment"]
