from __future__ import annotations

from types import SimpleNamespace

import torch

import cwmdrivevla.models as models
from cwmdrivevla.engine.distributed import DistributedContext
from cwmdrivevla.engine.processor import BaseProcessor
from cwmdrivevla.models.base import BaseModel


class _FactoryModel(BaseModel):
    received: tuple[torch.device, object] | None = None

    def __init__(self, config):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.ones(()))

    @classmethod
    def from_config(cls, config, *, device, distributed):
        cls.received = (device, distributed)
        return cls(config)


class _FactoryProcessor(BaseProcessor):
    received_model = None

    @classmethod
    def from_model(cls, config, model):
        cls.received_model = model
        return cls({"SOURCE": "from_model"})


def test_public_factories_build_model_and_processor_without_trainer(monkeypatch):
    components = SimpleNamespace(
        model_class=_FactoryModel,
        processor_class=_FactoryProcessor,
    )
    monkeypatch.setattr(models, "resolve_model_components", lambda _name: components)
    context = DistributedContext(False, 0, 1, 0, torch.device("cpu"), None)
    config = {"MODEL": {"NAME": "factory"}, "RUN": {"MODE": "eval"}}

    model = models.build_model(config, device="cpu", distributed=context)
    processor = models.build_processor(config, model=model)

    assert isinstance(model, _FactoryModel)
    assert model.weight.device == torch.device("cpu")
    assert _FactoryModel.received == (torch.device("cpu"), context)
    assert isinstance(processor, _FactoryProcessor)
    assert processor.config == {"SOURCE": "from_model"}
    assert _FactoryProcessor.received_model is model


def test_public_model_factory_honors_move_model_to_device_false(monkeypatch):
    components = SimpleNamespace(
        model_class=_FactoryModel,
        processor_class=_FactoryProcessor,
    )
    monkeypatch.setattr(models, "resolve_model_components", lambda _name: components)
    config = {
        "MODEL": {"NAME": "factory"},
        "TRAINER": {"MOVE_MODEL_TO_DEVICE": False},
    }

    model = models.build_model(config, device="meta")

    assert model.weight.device.type == "cpu"
    assert _FactoryModel.received is not None
    assert _FactoryModel.received[0] == torch.device("meta")
