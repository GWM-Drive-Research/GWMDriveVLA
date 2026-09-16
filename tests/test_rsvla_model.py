"""Lifecycle discovery must not allocate/import optional Qwen components."""
import importlib
import subprocess
import sys
import json

import pytest
import torch
from pathlib import Path
from types import SimpleNamespace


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


def test_checkpoint_bare_legacy_prefix_is_supported(tmp_path):
    from cwmdrivevla.models.rsvla.checkpoint import load_native_checkpoint
    model = AliasedWeights()
    torch.save({"module.scene_encoder.weight":torch.full((2,2),4.)},tmp_path/"pytorch_model.bin")
    load_native_checkpoint(model,tmp_path)
    assert torch.equal(model.seqmv_model.alias.weight,torch.full((2,2),4.))


def test_sharded_safetensors_strict_inventory_and_aliases(tmp_path):
    safe = pytest.importorskip("safetensors.torch")
    from cwmdrivevla.models.rsvla.checkpoint import load_native_checkpoint
    model = AliasedWeights()
    model.extra = torch.nn.Linear(2,1,bias=False)
    keys = {"seqmv_model.scene_encoder.weight":torch.full((2,2),2.),"extra.weight":torch.full((1,2),3.)}
    mapping = {}
    for i,(key,value) in enumerate(keys.items()):
        filename = f"model-{i}.safetensors"
        safe.save_file({key:value},str(tmp_path/filename))
        mapping[key] = filename
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps({"weight_map":mapping}))
    load_native_checkpoint(model,tmp_path)
    assert model.extra.weight.tolist() == [[3.,3.]]
    assert model.seqmv_model.alias.weight.tolist() == [[2.,2.],[2.,2.]]
    safe.save_file({"extra.weight":keys["extra.weight"],"hidden.extra":torch.ones(1)},str(tmp_path/"model-1.safetensors"))
    with pytest.raises(ValueError,match="inventory|unexpected|index"):
        load_native_checkpoint(model,tmp_path)


def test_sharded_checkpoint_path_traversal_is_rejected(tmp_path):
    from cwmdrivevla.models.rsvla.checkpoint import load_native_checkpoint
    (tmp_path/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"a":"../outside.safetensors"}}))
    with pytest.raises(ValueError,match="Invalid checkpoint shard"):
        load_native_checkpoint(AliasedWeights(),tmp_path)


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


class ExtensionTokenizer:
    """External vocabulary boundary; no neural output is mocked."""
    unk_token_id = None
    def __init__(self):
        self.vocab = {f"base{i}":i for i in range(4)}
    def convert_tokens_to_ids(self,token):
        return self.vocab.get(token)
    def add_tokens(self,tokens,**kwargs):
        for token in tokens:
            self.vocab.setdefault(token,len(self.vocab))
    def __len__(self):
        return len(self.vocab)


class EmbeddingAssetBoundary(torch.nn.Module):
    def __init__(self,tied):
        super().__init__()
        self.tied = tied
        self.config = SimpleNamespace(vocab_size=4,text_config=SimpleNamespace(vocab_size=4))
        self.input = torch.nn.Embedding(4,8).half()
        self.output = torch.nn.Linear(8,4,bias=False).half()
        self.visual = torch.nn.Module()
        self.visual.merger = torch.nn.Linear(8,8).half()
        self.visual.blocks = torch.nn.Linear(8,8).half()
        self.tie_weights()
    def tie_weights(self):
        if self.tied:
            self.output.weight = self.input.weight
    def get_input_embeddings(self):
        return self.input
    def get_output_embeddings(self):
        return self.output
    def resize_token_embeddings(self,size,*,mean_resizing):
        assert mean_resizing is False
        self.input = torch.nn.Embedding(size,8).half()
        self.output = torch.nn.Linear(8,size,bias=False).half()
        self.tie_weights()


@pytest.mark.parametrize("tied",[False,True])
@pytest.mark.parametrize("keep",[False,True])
def test_token_extension_preserves_inner_ties_frozen_compatibility_and_visual_policy(tied,keep):
    from cwmdrivevla.models.base import BaseModel
    from cwmdrivevla.models.rsvla.rsvla import RSVLAModel
    from cwmdrivevla.models.rsvla.configuration import AuxiliaryOptions
    model = RSVLAModel.__new__(RSVLAModel)
    BaseModel.__init__(model,{})
    model.seqmv_model = torch.nn.Module()
    model.seqmv_model.qwen = EmbeddingAssetBoundary(tied).requires_grad_(False)
    model.seqmv_model.head = torch.nn.Linear(8,2).half()
    model.processor = SimpleNamespace(tokenizer=ExtensionTokenizer())
    model.compiled = SimpleNamespace(auxiliary=AuxiliaryOptions(enable_alpamayo_future_traj_tokens=True,
        alpamayo_keep_traj_embeddings_trainable_when_frozen=keep,freeze_vision_tower=True),
        native=SimpleNamespace(qwen=SimpleNamespace(freeze_qwen=True)),
        action_document={"traj_tokenizer_cfg":{"num_bins":3}})
    model._extend_tokenizer()
    model.lm_head = torch.nn.Linear(8,13,bias=False).half().requires_grad_(False)
    model._apply_full_tuning_policy()
    qwen = model.seqmv_model.qwen
    assert qwen.config.vocab_size == qwen.config.text_config.vocab_size == 13
    assert set(model.processor.tokenizer.vocab) >= {"<i0>","<i2>","<|traj_future|>","<|traj_history|>"}
    assert qwen.input.weight.requires_grad is keep
    assert qwen.output.weight.requires_grad is keep
    assert (qwen.input.weight is qwen.output.weight) is tied
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert not any(p.requires_grad for p in qwen.visual.parameters())
    assert model.seqmv_model.head.weight.requires_grad
    assert model.lm_head.weight is not qwen.input.weight and not model.lm_head.weight.requires_grad
    qwen.tie_weights()
    assert model.lm_head.weight is not qwen.output.weight and not model.lm_head.weight.requires_grad


def test_predictions_decode_native_actions_and_keep_optional_outputs_separate():
    run_native_probe('''
from types import SimpleNamespace
from cwmdrivevla.models.rsvla.rsvla import RSVLAModel
from cwmdrivevla.models.rsvla.native.action_space import UnicycleAccelCurvatureActionSpace
space = UnicycleAccelCurvatureActionSpace(dt=.1,n_waypoints=3,accel_mean=0.,accel_std=1.,curvature_mean=0.,curvature_std=1.)
model = SimpleNamespace(action_space=space,compiled=SimpleNamespace(action_fingerprint="action-only"))
output = {"mean":torch.zeros(2,3,2),"tl_logits":torch.tensor([[[0.,1.]],[[2.,1.]]]),
          "ld":{"points":torch.ones(2,4,3,2),"class_logits":torch.ones(2,4,3)}}
batch = {"decode_context":[{"human_text":"Historical Trajectory: [(-0.1,0.0)]","speed_mps":4.},
                           {"human_text":"Historical Trajectory: [(-0.1,0.0)]","speed_mps":9.}]}
result = RSVLAModel.get_predictions(model,output,batch,{"targets":"must never be read"})
for row,speed in zip(result,[4.,9.]):
    assert set(row) == {"planning","native_lane_detection","native_traffic_lights"}
    plan = row["planning"]
    assert plan["native_action_normalization_sha256"] == "action-only"
    assert plan["native_action_convention"] == "normalized_acceleration_curvature"
    assert plan["representation"] == "absolute" and plan["interval_seconds"] == .1
    torch.testing.assert_close(plan["trajectory"][:,0],torch.arange(1,4)*speed*.1)
    assert torch.equal(plan["trajectory"][:,1],torch.zeros(3))
assert result[0]["native_traffic_lights"]["classes"].tolist() == [1]
''')
