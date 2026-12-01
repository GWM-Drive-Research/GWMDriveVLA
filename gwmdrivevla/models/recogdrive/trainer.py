# Modified for GWMDriveVLA: package namespace and integration names.
"""Official AdamW policy, with epoch-based warmup/cosine mapped to update steps."""

import math

import torch

from gwmdrivevla.engine import BaseTrainer
from gwmdrivevla.utils.config import ModelConfigError


class ReCogDriveTrainer(BaseTrainer):
    def build_optimizer(self):
        optimization = self.config.get("OPTIMIZATION", {})
        return torch.optim.AdamW(
            (p for p in self.model.parameters() if p.requires_grad),
            lr=float(optimization.get("LR", 1e-4)),
            weight_decay=float(optimization.get("WEIGHT_DECAY", 1e-4)),
            betas=(0.9, 0.95),
        )

    def build_scheduler(self):
        optimization = self.config.get("OPTIMIZATION", {})
        configured_updates = optimization.get("UPDATES_PER_EPOCH")
        if configured_updates is None:
            try:
                batches = len(self.train_loader)
            except TypeError as exc:
                raise ModelConfigError(
                    "Set UPDATES_PER_EPOCH for an unsized ReCogDrive loader"
                ) from exc
            if batches % self.gradient_accumulation_steps:
                raise ModelConfigError(
                    "ReCogDrive epoch scheduler requires loader length divisible by gradient accumulation"
                )
            updates = batches // self.gradient_accumulation_steps
        else:
            updates = int(configured_updates)
        epochs = int(optimization.get("EPOCHS", 200))
        warmup = int(optimization.get("WARMUP_EPOCHS", 3))
        if updates <= 0 or not 0 < warmup < epochs:
            raise ModelConfigError(
                "ReCogDrive requires OPTIMIZATION.UPDATES_PER_EPOCH > 0 and "
                "0 < WARMUP_EPOCHS < EPOCHS; count optimizer updates after accumulation"
            )
        lr = float(optimization.get("LR", 1e-4))
        minimum = float(optimization.get("MIN_LR", 1e-6))

        def factor(step):
            epoch = min(step // updates, epochs)
            if epoch < warmup:
                return (epoch + 1) / warmup
            return (
                minimum
                + 0.5
                * (lr - minimum)
                * (1 + math.cos(math.pi * (epoch - warmup) / (epochs - warmup)))
            ) / lr

        return torch.optim.lr_scheduler.LambdaLR(self.optimizer, factor)


Trainer = ReCogDriveTrainer
