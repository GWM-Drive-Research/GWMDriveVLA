"""Lifecycle discovery must not allocate/import optional Qwen components."""
import importlib
import subprocess
import sys

import pytest
import torch
from pathlib import Path


def run_native_probe(code):
    spec = importlib.util.spec_from_file_location("rsvla_native_support",Path(__file__).with_name("test_rsvla_native.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._run_stubbed_neural_subprocess(code)


class AliasedWeights(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.seqmv_model = torch.nn.Module()
        self.seqmv_model.flex_pipeline = torch.nn.Module()
        self.seqmv_model.flex_pipeline.scene_encoder = torch.nn.Linear(2,2,bias=False)
        self.seqmv_model.alias = self.seqmv_model.flex_pipeline.scene_encoder


def test_checkpoint_legacy_mapping_and_tied_alias_coverage(tmp_path):
    module = importlib.import_module("cwmdrivevla.models.rsvla.checkpoint")
    model = AliasedWeights()
    torch.save({"seqmv_model.scene_encoder.weight": torch.full((2,2),3.)},tmp_path/"pytorch_model.bin")
    module.load_native_checkpoint(model,tmp_path)
    assert torch.equal(model.seqmv_model.alias.weight,torch.full((2,2),3.))


@pytest.mark.parametrize("key,value,match",[("unknown",torch.ones(2,2),"unexpected|missing"),
    ("seqmv_model.scene_encoder.weight",torch.ones(3,2),"shape")])
def test_checkpoint_rejects_mismatch_before_any_weight_changes(tmp_path,key,value,match):
    module = importlib.import_module("cwmdrivevla.models.rsvla.checkpoint")
    model = AliasedWeights()
    before = model.seqmv_model.alias.weight.detach().clone()
    torch.save({key:value},tmp_path/"pytorch_model.bin")
    with pytest.raises(ValueError, match=match):
        module.load_native_checkpoint(model,tmp_path)
    assert torch.equal(before,model.seqmv_model.alias.weight)


def test_rsvla_discovery_is_lazy():
    code = '''
import sys
from cwmdrivevla.models.discovery import resolve_model_components
c = resolve_model_components("rsvla")
assert c.model_class.__name__ == "RSVLAModel"
assert c.processor_class.__name__ == "RSVLAProcessor"
assert c.trainer_class.__name__ == "RSVLATrainer"
assert "transformers" not in sys.modules
assert "einops" not in sys.modules
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_config_requires_explicit_assets_before_allocation(tmp_path):
    module = importlib.import_module("cwmdrivevla.models.rsvla.configuration")
    with pytest.raises(ValueError, match="ASSET_ROOT"):
        module.compile_config({"NAME": "rsvla"})
    with pytest.raises(ValueError, match="BACKBONE_PATH"):
        module.compile_config({"ASSET_ROOT": str(tmp_path)})


def test_history_rotation_preserves_stationary_prefix_and_origin():
    module = importlib.import_module("cwmdrivevla.models.rsvla.decoding")
    xyz,rot = module.history_to_tensors("Historical Trajectory: [(-1.0,-1.0),(-1.0,-1.0)]")
    assert xyz.shape == (1,3,3)
    torch.testing.assert_close(xyz[0,-1],torch.zeros(3))
    root_half = 2**-.5
    expected = torch.tensor([[root_half,-root_half,0.],[root_half,root_half,0.],[0.,0.,1.]])
    torch.testing.assert_close(rot[0,0],expected)
    torch.testing.assert_close(rot[0,2],expected)


def test_native_import_never_opens_default_vision_log():
    run_native_probe('''
import os
os.environ.pop("VISION_SHAPE_LOG",None)
import logging
def forbidden(*args,**kwargs):
    raise AssertionError("Native import opened a file without opt-in")
logging.FileHandler = forbidden
from cwmdrivevla.models.rsvla.native import SeqMVModelWithQueryHead
''')


def test_native_full_tl_ld_payload_and_legacy_default_api():
    run_native_probe('''
from types import SimpleNamespace
from cwmdrivevla.models.rsvla.native import SeqMVModelWithQueryHead
# Controlled real tensor computation isolates output dispatch, not neural accuracy.
class Outputs:
    if_parra_tl = True
    section_timing = SimpleNamespace(begin_iter=lambda: None)
    calls = 0
    def _predict_actions(self, **kwargs):
        self.calls += 1
        mean = kwargs["input_ids"].float().unsqueeze(-1).expand(-1,-1,2) * .25
        result = {"mean":mean,"tl_logits":torch.tensor([[[0.,1.]]]),"ld":{"points":mean}}
        return (result,{"query_to_prefix":mean}) if kwargs["return_attention"] else result
o = Outputs()
inputs = {"input_ids":torch.tensor([[1,2]]),"attention_mask":torch.ones(1,2)}
full = SeqMVModelWithQueryHead.inference_action(o,**inputs,return_full=True)
assert isinstance(full,dict) and "ld" in full and "tl_logits" in full
assert o.calls == 1
legacy = SeqMVModelWithQueryHead.inference_action(o,**inputs)
assert torch.equal(legacy[0],full["mean"]) and legacy[1].tolist() == [[1]]
attention = SeqMVModelWithQueryHead.inference_action(o,**inputs,return_full=True,return_attention=True)
assert isinstance(attention[0],dict) and "ld" in attention[0]
assert "query_to_prefix" in attention[1]
assert o.calls == 3
''')
