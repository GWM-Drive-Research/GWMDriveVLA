# Modified for GWMDriveVLA: package integration and release scope.
"""Frozen model identity and online runtime audit without model imports."""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import math


def namespace_overlay_payload(original: bytes) -> bytes:
    """Keep package semantics and legal future imports when extending a parent path."""
    text=original.decode('utf-8')
    tree=ast.parse(text)
    position=0
    for i,node in enumerate(tree.body):
        if i==0 and isinstance(node,ast.Expr) and isinstance(node.value,ast.Constant) and isinstance(node.value.value,str):
            position=node.end_lineno
        elif isinstance(node,ast.ImportFrom) and node.module=='__future__':
            position=node.end_lineno
        else:break
    lines=text.splitlines(keepends=True)
    prefix=''.join(lines[:position])
    if prefix and not prefix.endswith(('\n','\r')):prefix+='\n'
    payload=(prefix+'from pkgutil import extend_path\n__path__ = extend_path(__path__, __name__)\n'+''.join(lines[position:])).encode('utf-8')
    compile(payload,'parent-package-overlay','exec')
    return payload


def load_manifest(path: Path) -> dict:
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(result, dict) or result.get("schema_version") != 1:
        raise ValueError("invalid model manifest schema")
    return result


def manifest_sha(manifest: dict) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def validate_model_config(name, config, *, checkpoint_role='self_trained_stage2'):
    if name == 'alpamayo2edge':
        from gwmdrivevla.models.alpamayo2edge.alpamayo2edge import validate_config
        validate_config(config)
        if checkpoint_role != 'official_pretrained':
            raise ValueError('Edge requires its official pretrained checkpoint')
        return
    if name != 'unidrivevla':
        raise ValueError('unsupported online model in this distribution')


def validate_assets(manifest: dict) -> str:
    name = manifest.get("model_name")
    expected = {"unidrivevla": (6, .5, {"vlm", "tokenizer", "occvae"}),
                "alpamayo2edge": (64, .1, {"weight_shard_1", "config", "tokenizer", "processor"})}
    if name not in expected or manifest.get("schema_version") != 1:
        raise ValueError("unsupported online model manifest")
    steps, interval, roles = expected[name]
    role=manifest.get('checkpoint_role')
    released={'unidrivevla':'released_stage3_overlay'}
    if name=='alpamayo2edge':
        from .policies.alpamayo2edge import observation_requirements
        if role!='official_pretrained' or manifest.get('online_contract')!='alpamayo2edge-mtgs-transfer-v1':
            raise ValueError('Edge MTGS transfer contract must be explicit')
        if manifest.get('requirements')!=observation_requirements():
            raise ValueError('Edge observed history or forecast grid differs')
    elif role==released[name]:
        if manifest.get('online_contract')!='released-causal-v1':
            raise ValueError('released checkpoint requires an explicit causal online contract')
        roles={'stage1','tokenizer','occvae','anchors'}
        last=steps
        grid=[round(i*interval,6) for i in range(1,last+1)]
        if manifest.get('requirements',{}).get('future_times_s')!=grid:
            raise ValueError('released native forecast grid differs')
    elif role!='self_trained_stage2':
        raise ValueError('incompatible frozen online runtime')
    if (
        manifest.get("future_steps") != steps or manifest.get("interval_seconds") != interval or
        manifest.get("predict_api") not in ({"native_edge_forward"} if name=='alpamayo2edge' else {"infer_closed_loop", "forward_get_predictions"}) or
        manifest.get("reset_api") not in {"reset_closed_loop", "new_worker_per_session"}):
        raise ValueError("incompatible frozen online runtime")
    composite = manifest.get("composite_files", [])
    missing = roles - {x["role"] for x in composite}
    if missing:
        raise ValueError("missing composite roles: " + ",".join(sorted(missing)))
    if not manifest.get("source_files") or not manifest.get("adapter_source_files"):
        raise ValueError("missing source identity")
    for item in [manifest["checkpoint"], *composite, *manifest["source_files"], *manifest["adapter_source_files"]]:
        path = Path(item["path"])
        if not path.is_file():
            raise ValueError(f"asset missing: {path}")
        before = path.stat()
        if before.st_size != item["bytes"]:
            raise ValueError(f"asset size differs: {path}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(block)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f"asset changed during SHA check: {path}")
        if digest.hexdigest() != item["sha256"]:
            raise ValueError(f"asset SHA differs: {path}")
    return manifest_sha(manifest)


def inventory_runtime(source_root: Path, config_path: Path, interpreter: Path) -> dict:
    import yaml
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    name = str(config["MODEL"]["NAME"]).lower()
    if name not in {"unidrivevla"} or not Path(interpreter).is_file():
        raise ValueError("invalid runtime source or interpreter")
    p = Path(source_root) / "gwmdrivevla/models" / name / (name + ".py")
    data = p.read_bytes()
    signatures = {n.name: [a.arg for a in n.args.args] for n in ast.walk(ast.parse(data))
                  if isinstance(n, ast.FunctionDef)}
    prediction = "infer_closed_loop" if "infer_closed_loop" in signatures else "forward_get_predictions"
    if prediction == "forward_get_predictions" and not {"forward", "get_predictions"} <= signatures.keys():
        raise ValueError("no supported prediction API")
    return {"model_name": name, "predict_api": prediction,
            "reset_api": "reset_closed_loop" if "reset_closed_loop" in signatures else "new_worker_per_session",
            "signatures": signatures, "frozen_source_sha": hashlib.sha256(data).hexdigest(),
            "source_commit": None, "interpreter": str(Path(interpreter).resolve())}


def select_scenes(data_manifest: dict, count: int) -> tuple[str, ...]:
    if count not in {1, 5, 100} or data_manifest.get("state") != "verified":
        raise ValueError("scene selection requires verified part001 and count1/5/100")
    scenes = data_manifest.get("available_scene_ids", data_manifest.get("scenes", []))
    if any(not isinstance(x, str) or not x for x in scenes) or len(set(scenes)) != 100 or len(scenes) != 100:
        raise ValueError("expected100 unique scene IDs")
    return tuple(sorted(scenes)[:count])
