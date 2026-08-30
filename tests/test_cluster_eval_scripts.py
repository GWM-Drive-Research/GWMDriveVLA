from __future__ import annotations

from pathlib import Path
import unittest

from cwmdrivevla.utils.config import load_config, load_configs


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

REFERENCE_PREFIX = """MASTER_ADDR=${MASTER_ADDR:-localhost}
MASTER_PORT=${MASTER_PORT:-26787}
NNODES=${WORLD_SIZE:-1}
NODE_RANK=${RANK:-0}
GPU_PER_NODE=${GPU_NUM_PER_NODE:-$(nvidia-smi -L | wc -l)}

# ================== cache dirs ==================
CACHE_ROOT=/file_system/goosefsx/whu/users/qian.zhou/.cache

# torch / torch hub
export TORCH_HOME=$CACHE_ROOT/torch

# huggingface 全家桶
export HF_HOME=$CACHE_ROOT/huggingface
export HUGGINGFACE_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export HF_DATASETS_CACHE=$HF_HOME/datasets

source /file_system/goosefsx/whu/users/qian.zhou/miniconda3/bin/activate
"""


def _script(name: str) -> str:
    return (SCRIPTS / name).read_text(encoding="utf-8")


class ClusterEvaluationScriptTests(unittest.TestCase):
    def test_autovla_uses_reference_cluster_prefix_and_target_checkout(self) -> None:
        text = _script("eval_autovla_navsim.sh")

        self.assertTrue(
            text.startswith("#!/usr/bin/env bash\nset -eo pipefail\n\n" + REFERENCE_PREFIX)
        )
        self.assertIn("conda activate cwm-navsim-autovla\nset -u\n", text)
        self.assertIn(
            "REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}",
            text,
        )
        self.assertNotIn("CUDA_VISIBLE_DEVICES", text)

    def test_autovla_runs_distributed_inference_then_rank_zero_pdms(self) -> None:
        text = _script("eval_autovla_navsim.sh")

        self.assertIn("--nproc_per_node=$GPU_PER_NODE", text)
        self.assertIn("--nnodes=$NNODES", text)
        self.assertIn("--node_rank=$NODE_RANK", text)
        self.assertIn("cfgs/autovla/navsim_inference.yaml", text)
        self.assertIn("cfgs/cluster/autovla_navsim_eval.yaml", text)
        self.assertIn("cfgs/cluster/navsim_planning_pdms.yaml", text)
        self.assertIn('if [ "${NODE_RANK}" = "0" ]; then', text)
        self.assertNotIn("MAX_SAMPLES", text)

    def test_opendrivevla_uses_reference_cluster_prefix_and_target_checkout(self) -> None:
        text = _script("eval_opendrivevla_nuscenes.sh")

        self.assertTrue(
            text.startswith("#!/usr/bin/env bash\nset -eo pipefail\n\n" + REFERENCE_PREFIX)
        )
        self.assertIn("conda activate cwm-navsim-opendrivevla\nset -u\n", text)
        self.assertIn(
            "REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}",
            text,
        )
        self.assertNotIn("CUDA_VISIBLE_DEVICES", text)

    def test_opendrivevla_runs_both_metrics_only_on_rank_zero(self) -> None:
        text = _script("eval_opendrivevla_nuscenes.sh")

        self.assertIn("--nproc_per_node=$GPU_PER_NODE", text)
        self.assertIn("--nnodes=$NNODES", text)
        self.assertIn("--node_rank=$NODE_RANK", text)
        self.assertIn("cfgs/opendrivevla/nuscenes_inference.yaml", text)
        self.assertIn("cfgs/cluster/opendrivevla_nuscenes_eval.yaml", text)
        self.assertIn("planning_uniad_v1.yaml", text)
        self.assertIn("planning_stp3_v1.yaml", text)
        self.assertIn('if [ "${NODE_RANK}" = "0" ]; then', text)
        self.assertNotIn("MAX_SAMPLES", text)

    def test_opendrivevla_cluster_config_removes_sample_limit(self) -> None:
        override_path = (
            ROOT / "cfgs" / "cluster" / "opendrivevla_nuscenes_eval.yaml"
        )
        override = load_config(override_path)
        self.assertIn("MAX_SAMPLES", override["DATALOADER"])
        self.assertIsNone(override["DATALOADER"]["MAX_SAMPLES"])

        config = load_configs(
            [
                ROOT / "cfgs" / "opendrivevla" / "nuscenes_inference.yaml",
                override_path,
            ]
        )

        self.assertIsNone(config["DATALOADER"].get("MAX_SAMPLES"))


if __name__ == "__main__":
    unittest.main()
