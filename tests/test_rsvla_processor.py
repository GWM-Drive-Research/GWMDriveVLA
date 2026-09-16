"""Source prompt/image behavior at the external tokenizer boundary."""

import copy
import importlib
import sys
import random
from types import SimpleNamespace

import pytest
import torch
from PIL import Image


def test_render_prepared_history_without_optional_model_dependencies():
    renderer = importlib.import_module("cwmdrivevla.models.rsvla.rendering")
    context = {"source_type": "prepared_jsonl", "system": "drive",
               "conversations": [{"from": "human", "value": "Historical Trajectory: [(-1.25,0.1)]"}]}
    assert renderer.render_input(context) == ("drive", "Historical Trajectory: [(-1.25,0.1)]")
    assert renderer.parse_history_pairs(renderer.render_input(context)[1]) == [(-1.25, 0.1), (0., 0.)]


def test_resize_per_view_scales_cycle_frame_major():
    resize = importlib.import_module("cwmdrivevla.models.rsvla.image_load_resize")
    images = [Image.new("RGB", (128, 64)) for _ in range(4)]
    result = resize.resize_image_inputs(images, scale=[.5, .25])
    assert [im.size for im in result] == [(64,32),(32,16),(64,32),(32,16)]
    assert resize.smart_resize_dims(64, 128, factor=32, min_pixels=1024, max_pixels=4096) == (32, 64)


def test_scene_tokens_use_processor_id_and_remove_later_placeholders():
    module = importlib.import_module("cwmdrivevla.models.rsvla.processor")
    assert module.rewrite_scene_tokens([1,248056,248056,2,248056,3],248056,3) == [1,248056,248056,248056,2,3]


def test_training_template_has_empty_assistant_without_think():
    module = importlib.import_module("cwmdrivevla.models.rsvla.rendering")
    assert module.training_prompt("Drive", "<image>Go") == (
        "<|im_start|>system\nDrive<|im_end|>\n<|im_start|>user\n"
        "<|vision_start|><|image_pad|><|vision_end|>Go<|im_end|>\n"
        "<|im_start|>assistant\n<|im_end|>\n"
    )


def test_anchor_slim_renderer_keeps_history_and_fixed_width_navigation():
    renderer = importlib.import_module("cwmdrivevla.models.rsvla.rendering")
    context = {"source_type": "anchor_jsonl", "camera_order": ["front", "rear"],
               "text_history_xy": [[-2., 0.], [-1., 0.]],
               "navi_info": {"goal_category": [2], "distance_remain": 42.},
               "ego_state": {"speed_mps": 4., "acceleration_mps2": .5, "ego_theta": .25, "steering_angle": .75},
               "render_config": {"history_frames": 3, "history_interval_seconds": .2,
                   "native_interval_seconds": .1, "text_history_frames": 2,
                   "text_history_interval_seconds": .1, "horizon_n_future": 64,
                   "prompt": {"QUERY_HEAD_SLIM": True, "USE_EGO_STATE": True,
                              "EGO_STATE_ANGLE_SOURCE": "heading", "FIXED_WIDTH_NUMBERS": True}}}
    system, human = renderer.render_input(context)
    assert human.count("<image>") == 1
    assert "[(-2.00,0.00), (-1.00,0.00)]" in human
    assert "00042 meters" in human
    assert "speed is 4.00 m/s" in human
    assert "heading angle is 0.250 rad" in human
    assert "Output format" not in system + human


class AssetBoundaryTokenizer:
    pad_token_id = 0
    image_token_id = 248056
    def __call__(self, text, **kwargs):
        text = text[0] if isinstance(text, list) else text
        pieces = text.split("<|image_pad|>")
        ids = []
        for index, piece in enumerate(pieces):
            if index:
                ids.append(self.image_token_id)
            ids.extend(ord(char)+1 for char in piece)
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1,len(ids),dtype=torch.long)}


class AssetBoundaryProcessor:
    image_token_id = 248056
    chat_template = "fixture-native-template-with-think"
    def __init__(self):
        self.tokenizer = AssetBoundaryTokenizer()
        self.image_processor = self.images
    def images(self, images, **kwargs):
        return {"pixel_values": torch.tensor([list(im.getpixel((0,0))) for im in images], dtype=torch.float32),
                "image_grid_thw": torch.tensor([[1,im.height//16,im.width//16] for im in images])}
    def apply_chat_template(self, messages, **kwargs):
        chunks = messages[1]["content"]
        human = "".join("<|image_pad|>" if item["type"] == "image" else item["text"] for item in chunks)
        return human + "<think></think>"
    def __call__(self, *, text, images, **kwargs):
        return dict(self.tokenizer(text), **self.images(images))


@pytest.fixture
def processor_sample(tmp_path):
    module = importlib.import_module("cwmdrivevla.models.rsvla.processor")
    from cwmdrivevla.models.rsvla.configuration import ImageOptions
    paths = []
    for i in range(4):
        path = tmp_path / f"image{i}.png"
        Image.new("RGB",(64,32),(i,0,0)).save(path)
        paths.append(str(path))
    native = SimpleNamespace(mv=SimpleNamespace(mv_num_cameras=2),
        scene=SimpleNamespace(mv_num_scene_tokens=3,use_prope=False,mv_flex_attn_backend="softmax"),
        query_head=SimpleNamespace(chunk_size=3,use_integrated_xy_loss=False,use_centerline_attraction_loss=False,
                                   if_parra_tl=False,use_navi_conditioning=False),
        ld_head=SimpleNamespace(use_ld_head=False))
    compiled = SimpleNamespace(native=native, history={}, image=ImageOptions(),
        action_document={"action_space_cfg":{"dt":.1,"n_waypoints":3}})
    proc = module.RSVLAProcessor({}, processor=AssetBoundaryProcessor(), compiled=compiled)
    context = {"source_type":"prepared_jsonl","camera_order":["front","rear"],"image_paths":paths,
               "system":"drive","speed_mps":4.,"navi_info":{"goal_category":[7],"distance_remain":23.},
               "conversations":[{"from":"human","value":"<image>Historical Trajectory: [(-.5,0)]"}],
               "render_config":{"horizon_n_future":3,"native_interval_seconds":.1}}
    sample = {key:{} for key in ("meta","sensors","ego","navigation","features","targets")}
    sample["meta"]={"sample_id":"generated", "native_input":context}
    sample["targets"]={"planning":{"interval_seconds":.1,"source":{"waypoints_unicycle":[[.1,.2],[.3,.4],[.5,.6]]}}}
    return proc, sample


def test_prepare_image_order_scene_grid_and_training_actions(processor_sample):
    proc,sample = processor_sample
    batch = proc.prepare([sample],training=True)
    assert batch["pixel_values"][:,0].tolist() == [0,1,2,3]
    assert batch["image_grid_thw"].tolist() == [[1,2,4]]*4
    assert batch["mv_camera_ids"].tolist() == [0,1,0,1]
    assert batch["mv_timesteps"].tolist() == [0,0,1,1]
    assert (batch["input_ids"] == 248056).sum().item() == 3
    torch.testing.assert_close(batch["actions"],torch.tensor([[[.1,.2],[.3,.4],[.5,.6]]]))
    assert "navi_goal" not in batch
    assert "ld_points" not in batch


def test_inference_preparation_is_independent_of_future_labels(processor_sample):
    proc,sample = processor_sample
    original = proc.prepare([sample],training=False)
    changed = copy.deepcopy(sample)
    changed["targets"]={"planning":{"trajectory":[[999.,999.]],"source":{}}}
    other = proc.prepare([changed],training=False)
    assert set(original) == set(other)
    for key,value in original.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value,other[key]), key
        else:
            assert value == other[key]
    assert "actions" not in other


def test_training_rejects_resampled_native_source(processor_sample):
    proc,sample=processor_sample
    sample["targets"]["planning"]["source"]["waypoints_unicycle"]=[[0.,0.]]
    with pytest.raises(ValueError, match="horizon|resampl"):
        proc.prepare([sample],training=True)


@pytest.mark.parametrize("key,value",[("native_interval_seconds",.2),("horizon_n_future",9)])
def test_inference_rejects_input_action_contract_mismatch(processor_sample,key,value):
    proc,sample = processor_sample
    sample["meta"]["native_input"]["render_config"][key] = value
    with pytest.raises(ValueError,match="horizon|interval"):
        proc.prepare([sample],training=False)


def test_prepared_input_still_validates_reader_history_selection(processor_sample):
    proc,sample = processor_sample
    proc.compiled.history["horizon_n_future"] = 9
    with pytest.raises(ValueError,match="HISTORY|horizon"):
        proc.prepare([sample],training=False)


def test_disabled_ego_augmentation_does_not_consume_rng():
    from cwmdrivevla.models.rsvla.rendering import render_input
    context = {"source_type":"anchor_jsonl","camera_order":["front"],"text_history_xy":[[-1,0]],
        "render_config":{"history_frames":1,"history_interval_seconds":.1,"native_interval_seconds":.1,
            "text_history_frames":1,"text_history_interval_seconds":.1,"horizon_n_future":3,
            "prompt":{"query_head_slim":True,"use_ego_state":False,"ego_state_drop_prob":.5}}}
    state = random.getstate()
    render_input(context,training=True)
    assert random.getstate() == state


def test_slim_training_keeps_all_21_images_with_one_placeholder(processor_sample):
    proc,sample = processor_sample
    context = sample["meta"]["native_input"]
    context["image_paths"] = (context["image_paths"]*6)[:21]
    context["camera_order"] = [f"camera{i}" for i in range(7)]
    proc.compiled.native.mv.mv_num_cameras = 7
    batch = proc.prepare([sample],training=True)
    assert batch["image_grid_thw"].shape == (21,3)
    assert batch["mv_camera_ids"].tolist() == list(range(7))*3
    assert batch["mv_timesteps"].tolist() == [0]*7+[1]*7+[2]*7
    assert (batch["input_ids"] == proc.image_token_id).sum() == 3


def test_prope_calibration_preserves_camera_frame_order(processor_sample):
    proc,sample = processor_sample
    proc.compiled.native.scene.use_prope = True
    sample["sensors"]["calibration"] = {name:{"K":(torch.eye(3)*scale).tolist(),
        "R":torch.eye(3).tolist(),"t":[scale,0.,0.],"src_wh":[64,32]}
        for name,scale in (("front",1.),("rear",2.))}
    batch = proc.prepare([sample],training=False)
    assert batch["prope_K"].shape == (1,4,3,3)
    assert batch["prope_K"][0,:,0,0].tolist() == [1.,2.,1.,2.]
    assert batch["prope_t"][0,:,0].tolist() == [1.,2.,1.,2.]
    assert batch["prope_valid"].tolist() == [True]


def test_null_explicit_speed_uses_source_history_fallback(processor_sample):
    proc,sample = processor_sample
    sample["meta"]["native_input"]["speed_mps"] = None
    assert proc.prepare([sample],training=False)["decode_context"][0].get("speed_mps") is None


def test_batch_rejects_unequal_image_counts_before_native_equal_split(processor_sample):
    proc,sample = processor_sample
    other = copy.deepcopy(sample)
    other["meta"]["native_input"]["image_paths"] = other["meta"]["native_input"]["image_paths"][:2]
    with pytest.raises(ValueError,match="equal.*image|image.*count"):
        proc.prepare([sample,other],training=False)


def test_batch_packing_preserves_native_sample_boundaries(processor_sample):
    proc,sample = processor_sample
    other = copy.deepcopy(sample)
    other["meta"]["native_input"]["conversations"][0]["value"] += " Different input length."
    batch = proc.prepare([sample,other],training=True)
    assert batch["input_ids"].shape[0] == 2
    assert batch["attention_mask"][0].sum() < batch["attention_mask"][1].sum()
    assert batch["pixel_values"][:,0].tolist() == [0,1,2,3]*2
    assert batch["actions"].shape == (2,3,2)


def test_optional_supervision_is_required_and_disabled_keys_stay_absent(processor_sample):
    proc,sample = processor_sample
    proc.compiled.native.query_head.if_parra_tl = True
    proc.compiled.native.query_head.tl_num_queries = 4
    with pytest.raises(ValueError,match="trafficlight"):
        proc.prepare([sample],training=True)
    source = sample["targets"]["planning"]["source"]
    source.update(trafficlight_valid_int=1,trafficlight_colors_list=[0,1,2,3],trafficlight_direction_weight_list=[1.,2.,1.,2.])
    batch = proc.prepare([sample],training=True)
    assert batch["trafficlight_colors_list"].tolist() == [[0,1,2,3]]
    assert batch["trafficlight_direction_weight_list"].tolist() == [[1.,2.,1.,2.]]
    assert "trafficlight_colors_list" not in proc.prepare([sample],training=False)


def test_integrated_xy_requires_explicit_source_speed(processor_sample):
    proc,sample=processor_sample
    proc.compiled.native.query_head.use_integrated_xy_loss=True
    with pytest.raises(ValueError,match="speed_mps"):
        proc.prepare([sample],training=True)
    sample["targets"]["planning"]["source"]["speed_mps"]=2.5
    assert proc.prepare([sample],training=True)["speed_mps"].tolist()==[2.5]


def test_centerline_and_ld_pack_typed_lanes(processor_sample):
    proc,sample=processor_sample
    proc.compiled.native.ld_head.use_ld_head=True
    proc.compiled.native.query_head.use_centerline_attraction_loss=True
    source=sample["targets"]["planning"]["source"]
    source["speed_mps"]=1.
    with pytest.raises(ValueError,match="reward_context|lanes_ego"):
        proc.prepare([sample],training=True)
    source["reward_context"]={"lanes_ego":[{"type":"centerline","points":[[0.,0.],[2.,0.]]},
                                          {"type":"laneline","points":[[0.,1.],[2.,1.]]}]}
    batch=proc.prepare([sample],training=True)
    assert batch["centerline_points"].shape==(1,1,2,2)
    assert batch["ld_available"].tolist()==[True]
    assert batch["ld_valid"].sum()==2
    assert batch["centerline_available"].tolist()==[True]


def test_required_calibration_never_falls_back_to_identity(processor_sample):
    proc,sample=processor_sample
    proc.compiled.native.scene.use_prope=True
    with pytest.raises(ValueError,match="calibration"):
        proc.prepare([sample],training=False)
