"""Optimizer and scheduler utilities shared by model trainers."""

from __future__ import annotations

import math
from typing import Any

import torch


class CosineAnnealingWarmupRestarts:
    """Cosine cycles with linear warmup, compatible with offloaded optimizers."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        first_cycle_steps: int,
        cycle_mult: float = 1.0,
        max_lr: float = 0.1,
        min_lr: float = 0.001,
        warmup_steps: int = 0,
        gamma: float = 1.0,
        last_epoch: int = -1,
    ) -> None:
        if first_cycle_steps <= 0:
            raise ValueError("first_cycle_steps must be positive")
        if not 0 <= warmup_steps < first_cycle_steps:
            raise ValueError("warmup_steps must satisfy 0 <= warmup_steps < first_cycle_steps")
        self.first_cycle_steps = first_cycle_steps
        self.cycle_mult = cycle_mult
        self.base_max_lr = max_lr
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.gamma = gamma
        self.cur_cycle_steps = first_cycle_steps
        self.cycle = 0
        self.step_in_cycle = last_epoch
        self.last_epoch = last_epoch
        self.optimizer = optimizer
        self.init_lr()

    def state_dict(self) -> dict[str, Any]:
        return {key: value for key, value in self.__dict__.items() if key != "optimizer"}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.__dict__.update(state_dict)

    def init_lr(self) -> None:
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.min_lr
            self.base_lrs.append(self.min_lr)

    def get_lr(self) -> list[float]:
        if self.step_in_cycle == -1:
            return self.base_lrs
        if self.step_in_cycle < self.warmup_steps:
            return [
                (self.max_lr - base_lr) * self.step_in_cycle / self.warmup_steps
                + base_lr
                for base_lr in self.base_lrs
            ]
        return [
            base_lr
            + (self.max_lr - base_lr)
            * (
                1
                + math.cos(
                    math.pi
                    * (self.step_in_cycle - self.warmup_steps)
                    / (self.cur_cycle_steps - self.warmup_steps)
                )
            )
            / 2
            for base_lr in self.base_lrs
        ]

    def step(self, epoch: int | None = None) -> None:
        if epoch is None:
            epoch = self.last_epoch + 1
            self.step_in_cycle += 1
            if self.step_in_cycle >= self.cur_cycle_steps:
                self.cycle += 1
                self.step_in_cycle -= self.cur_cycle_steps
                self.cur_cycle_steps = (
                    int((self.cur_cycle_steps - self.warmup_steps) * self.cycle_mult)
                    + self.warmup_steps
                )
        elif epoch >= self.first_cycle_steps:
            if self.cycle_mult == 1.0:
                self.step_in_cycle = epoch % self.first_cycle_steps
                self.cycle = epoch // self.first_cycle_steps
            else:
                cycle = int(
                    math.log(
                        epoch / self.first_cycle_steps * (self.cycle_mult - 1) + 1,
                        self.cycle_mult,
                    )
                )
                self.cycle = cycle
                self.step_in_cycle = epoch - int(
                    self.first_cycle_steps
                    * (self.cycle_mult**cycle - 1)
                    / (self.cycle_mult - 1)
                )
                self.cur_cycle_steps = int(
                    self.first_cycle_steps * self.cycle_mult**cycle
                )
        else:
            self.cur_cycle_steps = self.first_cycle_steps
            self.step_in_cycle = epoch

        self.max_lr = self.base_max_lr * self.gamma**self.cycle
        self.last_epoch = math.floor(epoch)
        for param_group, learning_rate in zip(
            self.optimizer.param_groups, self.get_lr(), strict=True
        ):
            if isinstance(param_group["lr"], torch.Tensor):
                param_group["lr"].fill_(learning_rate)
            else:
                param_group["lr"] = learning_rate


def get_num_params_in_billions(optimizer: torch.optim.Optimizer) -> float:
    return (
        sum(parameter.numel() for group in optimizer.param_groups for parameter in group["params"])
        / 1e9
    )


def optimizer_to(optimizer: torch.optim.Optimizer, device: Any) -> None:
    for state in optimizer.state.values():
        values = state.values() if isinstance(state, dict) else (state,)
        for value in values:
            if isinstance(value, torch.Tensor):
                value.data = value.data.to(device)
                if value._grad is not None:
                    value._grad.data = value._grad.data.to(device)


__all__ = [
    "CosineAnnealingWarmupRestarts",
    "get_num_params_in_billions",
    "optimizer_to",
]
