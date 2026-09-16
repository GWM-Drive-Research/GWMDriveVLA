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
        "tokenizer_config.json":{"chat_template":"generated fixture"}, "tokenizer.json":{},
        "processor_config.json":{"image_processor":{"image_processor_type":"Qwen2VLImageProcessor"}}}.items():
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


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"),
    [0.5, float("nan")], [float("inf"), 0.25], 0, -1, [], True, [False]])
def test_nonfinite_or_invalid_image_scales_fail_before_allocation(config_assets, value):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config, _, _ = config_assets
    config["CONFIG"]["IMAGE"] = {"image_load_scale":value}
    with pytest.raises(ValueError, match="image_load_scale"):
        compile_config(config)


@pytest.mark.parametrize("key", ["image_min_pixels", "image_load_max_long_edge", "image_resolution"])
@pytest.mark.parametrize("value", [True, 12.5, "12.5", float("nan"), float("inf"), -1])
def test_invalid_image_dimension_types_fail_before_allocation(config_assets, key, value):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config, _, _ = config_assets
    config["CONFIG"]["IMAGE"] = {key:value}
    with pytest.raises(ValueError, match=key):
        compile_config(config)


@pytest.mark.parametrize("key", ["image_load_max_long_edge", "image_resolution"])
def test_zero_image_caps_fail_before_allocation(config_assets, key):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config, _, _ = config_assets
    config["CONFIG"]["IMAGE"] = {key:0}
    with pytest.raises(ValueError, match=key):
        compile_config(config)


@pytest.mark.parametrize("scale", [None, 1, 0.125, [0.25, 0.125], "0.25", ["0.25", "0.125"]])
@pytest.mark.parametrize("minimum,cap", [(None,None), (0,1), (1024,512), ("1024",512)])
def test_valid_image_options_preserve_source_values(config_assets, scale, minimum, cap):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config, _, _ = config_assets
    config["CONFIG"]["IMAGE"] = {"image_load_scale":scale, "image_min_pixels":minimum,
                                 "image_load_max_long_edge":cap}
    result = compile_config(config).image
    assert result.image_load_scale == scale
    assert result.image_min_pixels == minimum
    assert result.image_load_max_long_edge == cap


@pytest.mark.parametrize("key", ["image_load_max_long_edge", "image_resolution"])
def test_image_caps_reject_strings_that_source_resize_cannot_compare(config_assets, key):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config, _, _ = config_assets
    config["CONFIG"]["IMAGE"] = {key:"32"}
    with pytest.raises(ValueError, match=key):
        compile_config(config)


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


@pytest.mark.parametrize("section,key,value",[
    ("SCENE","mv_flex_depth",0), ("SCENE","mv_flex_num_heads",3),
    ("SCENE","mv_flex_attn_backend","unknown"), ("SCENE","mv_flex_dropout",float("nan")),
    ("SCENE","use_prope","false"), ("SCENE","prope_proj_frac",1.5),
    ("QUERY_HEAD","decoder_num_heads",3), ("QUERY_HEAD","num_queries",0),
    ("QUERY_HEAD","mlp_hidden_dims",[0]), ("QUERY_HEAD","point_loss_type","ignored"),
    ("QUERY_HEAD","log_sigma_min",3.), ("QUERY_HEAD","integrated_xy_loss_weight",-1.),
    ("QUERY_HEAD","navi_dist_max",-1.), ("LD_HEAD","num_stages",2),
    ("LD_HEAD","num_queries",7), ("AUXILIARY","freeze_vision_tower","false"),
    ("AUXILIARY","gradient_checkpointing",True),
])
def test_invalid_native_settings_fail_before_allocation(config_assets,section,key,value):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config,_,_ = config_assets
    config["CONFIG"].setdefault(section,{})[key] = value
    with pytest.raises(ValueError,match=key):
        compile_config(config)


def test_unknown_top_level_and_case_collisions_are_rejected(config_assets):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config,_,_ = config_assets
    config["IGNORED_FEATURE"] = True
    with pytest.raises(ValueError,match="IGNORED_FEATURE"):
        compile_config(config)
    config.pop("IGNORED_FEATURE")
    config["CONFIG"]["query_head"] = {"chunk_size":32}
    with pytest.raises(ValueError,match="duplicate|collision"):
        compile_config(config)


@pytest.mark.parametrize("case",["tokenizer","template","shard","history_boolean"])
def test_incomplete_asset_and_history_contract_fails_preallocation(config_assets,case):
    from cwmdrivevla.models.rsvla.configuration import compile_config
    config,backbone,_ = config_assets
    if case == "tokenizer":
        (backbone/"tokenizer.json").unlink()
    elif case == "template":
        (backbone/"tokenizer_config.json").write_text('{}')
    elif case == "shard":
        (backbone/"model.safetensors").unlink()
        (backbone/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{"weight":"missing.safetensors"}}))
    else:
        config["CONFIG"]["HISTORY"] = {"use_ego_state":"false"}
    with pytest.raises(ValueError,match="tokenizer|template|shard|boolean"):
        compile_config(config)
