# Modified for GWMDriveVLA: package namespace and integration names.
"""Activate only the bundled MindDrive runtime, never another model's MMCV."""

from copy import deepcopy
import importlib.util
from pathlib import Path
import sys

from gwmdrivevla.models._tensor_checkpoint import load_tensor_checkpoint
from gwmdrivevla.utils.config import ModelConfigError, normalized_config

NATIVE_ROOT = Path(__file__).parent / "native"
RECIPE = "adzoo/minddrive/configs/minddrive_qwen2_05B_infer.py"


def validate_config(config):
    normalized = normalized_config(config)
    model = normalized.get("MODEL", normalized)
    settings = model.get("CONFIG", {})
    if str(settings.get("VLM_SIZE", "0.5b")).lower() != "0.5b":
        raise ModelConfigError(
            "MindDrive integration currently supports the Qwen2-0.5B recipe only"
        )
    unknown = set(settings) - {"VLM_SIZE"}
    if unknown:
        raise ModelConfigError(f"Unknown MindDrive MODEL.CONFIG keys: {sorted(unknown)}")
    if float(model.get("INTERVAL_SECONDS", 0.5)) != 0.5:
        raise ModelConfigError("MindDrive released trajectory requires six 0.5-second steps")
    if str(normalized.get("RUN", {}).get("MODE", "eval")).lower() == "train":
        raise ModelConfigError(
            "MindDrive canonical IL/PPO training is not integrated. Native get_loss is preserved, "
            "but Chat-B2D-plus supervision and the rollout lifecycle still need validation."
        )
    loader = normalized.get("DATALOADER", {})
    if int(loader.get("BATCH_SIZE", 1)) != 1 or loader.get("SHUFFLE", False):
        raise ModelConfigError(
            "MindDrive temporal inference requires BATCH_SIZE=1 and SHUFFLE=false"
        )
    if int(normalized.get("DISTRIBUTED", {}).get("WORLD_SIZE", 1)) > 1:
        raise ModelConfigError("MindDrive distributed temporal inference is not validated yet")
    return model


def activate_native():
    root = (NATIVE_ROOT / "mmcv").resolve()
    loaded = {
        key: value for key, value in sys.modules.items() if key == "mmcv" or key.startswith("mmcv.")
    }
    for name, module in loaded.items():
        origin = getattr(module, "__file__", None)
        if origin is None or not Path(origin).resolve().is_relative_to(root):
            raise ModelConfigError(
                f"Foreign {name} is already loaded. Run MindDrive in its own process/environment; "
                "do not replace the MMCV used by other model environments."
            )
    if "mmcv" in loaded:
        return loaded["mmcv"]
    if not any(root.glob("_ext.*.so")):
        raise ModelConfigError(
            "MindDrive bundled CUDA extensions are not built. See docs/minddrive_integration.md; "
            "build native/setup.py in a dedicated server environment."
        )
    spec = importlib.util.spec_from_file_location(
        "mmcv", root / "__init__.py", submodule_search_locations=[str(root)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["mmcv"] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        for name in tuple(sys.modules):
            if (name == "mmcv" or name.startswith("mmcv.")) and name not in loaded:
                sys.modules.pop(name, None)
        raise
    return module


def _replace_pipeline_assets(value, vlm_path):
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "tokenizer":
                value[key] = str(vlm_path)
            elif key == "keys" and isinstance(item, list):
                # can_bus is collected upstream but unused by this inference recipe.
                value[key] = [name for name in item if name != "can_bus"]
            else:
                _replace_pipeline_assets(item, vlm_path)
    elif isinstance(value, list):
        for item in value:
            _replace_pipeline_assets(item, vlm_path)


def construct_native(config, *, device, distributed):
    model = validate_config(config)
    if getattr(distributed, "world_size", 1) != 1:
        raise ModelConfigError("MindDrive first integration requires one inference process")
    if device.type != "cuda":
        raise ModelConfigError(
            "Real MindDrive inference requires CUDA; no CPU/dummy fallback is used"
        )
    root = Path(str(model.get("ASSET_ROOT", "weights/minddrive"))).expanduser().resolve()
    checkpoint = root / str(model.get("CHECKPOINT", "minddrive_rltrain.pth"))
    vlm = root / str(model.get("VLM_PATH", "llava-qwen2-0.5b"))
    if not checkpoint.is_file():
        raise ModelConfigError(f"MindDrive checkpoint does not exist: {checkpoint}")
    if not (vlm / "config.json").is_file():
        raise ModelConfigError(f"MindDrive VLM config.json is missing: {vlm}")
    mmcv = activate_native()
    from mmcv.models import build_model
    from mmcv.datasets.pipelines import Compose
    from mmcv.parallel.collate import collate
    from mmcv.core.bbox import get_box_type

    official = mmcv.Config.fromfile(str(NATIVE_ROOT / RECIPE))
    official.model.tokenizer = str(vlm)
    official.model.lm_head = str(vlm)
    native = build_model(
        official.model, train_cfg=official.get("train_cfg"), test_cfg=official.get("test_cfg")
    )
    load_tensor_checkpoint(
        native,
        checkpoint,
        prefixes=("module.",),
        ignore_prefixes=("value_net.", "value_net_pro."),
        trusted=bool(model.get("TRUST_CHECKPOINT", False)),
    )
    for module in native.modules():
        if hasattr(module, "fp16_enabled"):
            module.fp16_enabled = True
    for name in ("map_head", "pts_bbox_head"):
        getattr(native, name).fp16_enabled = False
    pipeline_config = deepcopy(official.inference_only_pipeline)
    _replace_pipeline_assets(pipeline_config, vlm)
    pipeline = Compose(pipeline_config)
    box_type, _ = get_box_type("LiDAR")
    return native, pipeline, collate, box_type
