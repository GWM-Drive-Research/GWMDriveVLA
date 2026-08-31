from __future__ import annotations

from pathlib import Path
import unittest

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

    def test_autovla_runs_one_distributed_prediction_and_scoring_command(self) -> None:
        text = _script("eval_autovla_navsim.sh")

        self.assertIn("--nproc_per_node=$GPU_PER_NODE", text)
        self.assertIn("--nnodes=$NNODES", text)
        self.assertIn("--node_rank=$NODE_RANK", text)
        self.assertIn("tools/eval.py", text)
        self.assertIn("cfgs/autovla/navsim_inference.yaml", text)
        self.assertIn('LOCAL_CONFIG=${LOCAL_CONFIG:-$REPO/cfgs/local/', text)
        self.assertIn('EVAL_CONFIG=${EVAL_CONFIG:-$REPO/cfgs/local/', text)
        self.assertIn('--config "$LOCAL_CONFIG"', text)
        self.assertIn('--eval-config "$EVAL_CONFIG"', text)
        self.assertNotIn("tools/inference.py", text)
        self.assertNotIn("--predictions", text)
        self.assertNotIn('if [ "${NODE_RANK}" = "0" ]; then', text)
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

    def test_opendrivevla_runs_one_distributed_command_with_both_metrics(self) -> None:
        text = _script("eval_opendrivevla_nuscenes.sh")

        self.assertIn("--nproc_per_node=$GPU_PER_NODE", text)
        self.assertIn("--nnodes=$NNODES", text)
        self.assertIn("--node_rank=$NODE_RANK", text)
        self.assertIn("tools/eval.py", text)
        self.assertIn("cfgs/opendrivevla/nuscenes_inference.yaml", text)
        self.assertIn('LOCAL_CONFIG=${LOCAL_CONFIG:-$REPO/cfgs/local/', text)
        self.assertIn('--config "$LOCAL_CONFIG"', text)
        self.assertIn("planning_uniad_v1.yaml", text)
        self.assertIn("planning_stp3_v1.yaml", text)
        self.assertEqual(text.count("--eval-config"), 2)
        self.assertNotIn("tools/inference.py", text)
        self.assertNotIn("--predictions", text)
        self.assertNotIn('if [ "${NODE_RANK}" = "0" ]; then', text)
        self.assertNotIn("MAX_SAMPLES", text)


if __name__ == "__main__":
    unittest.main()
