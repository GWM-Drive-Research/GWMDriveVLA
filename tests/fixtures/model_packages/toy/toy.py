from __future__ import annotations

import torch

from cwmdrivevla.engine.contracts import LossResult
from cwmdrivevla.models.base import BaseModel


class ToyModel(BaseModel):
    def __init__(self, config):
        super().__init__(config)
        self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        values = batch["features"]["value"].float() * self.scale
        if self.training:
            return {"values": values}
        return [
            {
                "planning": {
                    "trajectory": [[float(value), 0.0]],
                    "interval_seconds": 0.5,
                    "coordinate_system": "ego_x_forward_y_left",
                    "representation": "absolute",
                },
                "action_prediction": {
                    "action": [[float(value), 0.0]],
                    "trajectory": [[float(value), 0.0]],
                    "camera_route": 0,
                    "scenario_route": 0,
                },
            }
            for value in values.detach().cpu()
        ]

    def get_loss(self, output, batch):
        loss = torch.square(
            output["values"] - batch["targets"]["target"].float()
        ).mean()
        return LossResult(loss, {"loss": loss.detach()})


Model = ToyModel
