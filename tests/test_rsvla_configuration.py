"""Pure preallocation asset/configuration validation with generated metadata."""
import copy
import json

import pytest


@pytest.fixture
def config_assets(tmp_path):
    action = dict(_target_="alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace",
        dt=.1, n_waypoints=64, accel_mean=0., accel_std=1., curvature_mean=0., curvature_std=1.,
        accel_bounds=[-9.8,9.8], curvature_bounds=[-.33,.33], theta_lambda=1e-6,
        theta_ridge=1e-8, v_lambda=1e-6, v_ridge=1e-4, a_lambda=1e-4,
        a_ridge=1e-4, kappa_lambda=1e-4, kappa_ridge=1e-4)
    (tmp_path/"action.json").write_text(json.dumps({"action_space_cfg":action}),encoding="utf-8")
    backbone = tmp_path/"backbone"
    backbone.mkdir()
    for name, document in {"config.json":{"model_type":"qwen3_5","text_config":{"hidden_size":32}},
        "tokenizer_config.json":{}, "processor_config.json":{"image_processor":{"image_processor_type":"Qwen2VLImageProcessor"}}}.items():
        (backbone/name).write_text(json.dumps(document),encoding="utf-8")
    # Inventory boundary only; tests never load this synthetic marker as weights.
    (backbone/"model.safetensors").touch()
    config = {"ASSET_ROOT":str(tmp_path),"BACKBONE_PATH":"backbone","ACTION_SPACE_CONFIG":"action.json",
        "CONFIG":{"SCENE":{"use_mv_scene_encoder":True},"QUERY_HEAD":{"use_query_head":True}}}
    return config, backbone, action


def test_consolidated_processor_layout_is_accepted_and_fingerprinted(config_assets):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config,backbone,_ = config_assets
    first = compile_config(config)
    assert not (backbone/"preprocessor_config.json").exists()
    document = json.loads((backbone/"processor_config.json").read_text())
    document["image_processor"]["min_pixels"] = 1024
    (backbone/"processor_config.json").write_text(json.dumps(document))
    assert compile_config(config).fingerprint != first.fingerprint


def test_consolidated_processor_requires_image_processor(config_assets):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config,backbone,_ = config_assets
    (backbone/"processor_config.json").write_text('{}')
    with pytest.raises(ValueError,match="image_processor"):
        compile_config(config)


def test_action_identity_is_independent_of_model_and_includes_integration(config_assets):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    from cwmdrivevla.models.rsvla.action_space import action_space_fingerprint
    config,_,action = config_assets
    first = compile_config(config)
    changed = copy.deepcopy(config)
    changed["CONFIG"]["SCENE"]["mv_num_scene_tokens"] = 8
    second = compile_config(changed)
    assert first.fingerprint != second.fingerprint
    assert first.action_fingerprint == second.action_fingerprint == action_space_fingerprint(action)
    equivalent = dict(reversed(list(action.items())))
    equivalent["_target_"] = "alpamayo_utils.alpamayo_r1.action_space.UnicycleAccelCurvatureActionSpace"
    equivalent["accel_mean"] = 0
    assert action_space_fingerprint(equivalent) == first.action_fingerprint
    for key in ("dt","accel_std","theta_ridge","kappa_lambda"):
        different = dict(action)
        different[key] *= 2
        assert action_space_fingerprint(different) != first.action_fingerprint
