from __future__ import annotations

import pytest

from cwmdrivevla.models.base import BaseModel


class DirectPredictionModel(BaseModel):
    def forward(self, batch):
        return [{"planning": {"trajectory": [[1.0, 2.0]]}}]


def test_default_predictions_accept_direct_task_payloads():
    model = DirectPredictionModel({"MODEL": {"NAME": "toy"}})
    output = model({})

    assert model.get_predictions(output, {}) == output


def test_default_predictions_accept_prediction_envelope():
    model = DirectPredictionModel({"MODEL": {"NAME": "toy"}})
    payloads = [{"planning": {"trajectory": [[1.0, 2.0]]}}]

    assert model.get_predictions({"predictions": payloads}, {}) == payloads


def test_inference_only_model_fails_only_when_loss_is_requested():
    model = DirectPredictionModel({"MODEL": {"NAME": "toy"}})

    with pytest.raises(NotImplementedError, match="get_loss"):
        model.get_loss({}, {})
