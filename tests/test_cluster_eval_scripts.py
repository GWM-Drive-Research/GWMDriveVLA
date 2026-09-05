from __future__ import annotations

from pathlib import Path
import os
import shutil
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"


def _script(name: str) -> str:
    return (SCRIPTS / name).read_text(encoding="utf-8")


class ClusterEvaluationScriptTests(unittest.TestCase):
    def test_cluster_variables_use_scheduler_node_semantics(self) -> None:
        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("bash is required to execute the cluster helper")

        command = """
set -euo pipefail
source scripts/lib/cluster_eval.sh
export GPU_PER_NODE=8 NNODES=3 NODE_RANK=2 MASTER_ADDR=10.0.0.8 MASTER_PORT=29501
export WORLD_SIZE=24 RANK=17 GPU_NUM_PER_NODE=6
configure_cluster_eval
printf '%s|%s|%s|%s|%s' "$GPU_PER_NODE" "$NNODES" "$NODE_RANK" "$MASTER_ADDR" "$MASTER_PORT"
"""
        result = subprocess.run(
            [bash, "-c", command],
            cwd=ROOT,
            env=os.environ.copy(),
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.stdout, "8|3|2|10.0.0.8|29501")

    def test_all_supported_full_evaluations_have_cluster_launchers(self) -> None:
        expected = {
            "eval_autovla_navsim.sh": (
                "cwm-navsim-autovla",
                "cfgs/autovla/navsim_inference.yaml",
                ("navsim_planning_pdms.yaml",),
            ),
            "eval_opendrivevla_nuscenes.sh": (
                "cwm-navsim-opendrivevla",
                "cfgs/opendrivevla/nuscenes_inference.yaml",
                ("planning_uniad_v1.yaml", "planning_stp3_v1.yaml"),
            ),
            "eval_drivemoe_bench2drive.sh": (
                "cwmdrivevla-drivemoe",
                "cfgs/drivemoe/bench2drive_open_loop_eval.yaml",
                ("action_drivemoe_v1.yaml",),
            ),
            "eval_unidrivevla_nuscenes.sh": (
                "cwmdrivevla-unidrivevla",
                "cfgs/unidrivevla/nuscenes_stage3_2b_inference.yaml",
                (
                    "planning_stp3_v1.yaml",
                    "detection_official_v1.yaml",
                    "map_official_v1.yaml",
                    "motion_official_v1.yaml",
                ),
            ),
        }

        for name, (environment, experiment, protocols) in expected.items():
            with self.subTest(script=name):
                text = _script(name)
                self.assertIn('source "$SCRIPT_DIR/lib/cluster_eval.sh"', text)
                self.assertIn("configure_cluster_eval", text)
                self.assertIn(f"conda activate {environment}", text)
                self.assertIn(
                    "REPO=${REPO:-/file_system/goosefsx/whu/users/qian.zhou/code/GWMDriveVLA}",
                    text,
                )
                self.assertIn(f"--config {experiment}", text)
                for protocol in protocols:
                    self.assertIn(protocol, text)
                self.assertIn("tools/eval.py", text)
                self.assertIn("--nproc_per_node=$GPU_PER_NODE", text)
                self.assertIn("--nnodes=$NNODES", text)
                self.assertIn("--node_rank=$NODE_RANK", text)
                self.assertNotIn("tools/inference.py", text)
                self.assertNotIn("--predictions", text)
                self.assertNotIn("CUDA_VISIBLE_DEVICES", text)
                self.assertNotIn("MAX_SAMPLES", text)

    def test_machine_specific_experiments_are_overrides_not_public_defaults(self) -> None:
        for name in (
            "eval_autovla_navsim.sh",
            "eval_opendrivevla_nuscenes.sh",
            "eval_drivemoe_bench2drive.sh",
            "eval_unidrivevla_nuscenes.sh",
        ):
            with self.subTest(script=name):
                text = _script(name)
                self.assertIn("LOCAL_CONFIG=${LOCAL_CONFIG:-$REPO/cfgs/local/", text)
                self.assertIn('--config "$LOCAL_CONFIG"', text)

    def test_bench2drive_closed_loop_launchers_use_process_isolated_workers(self) -> None:
        expected = {
            "eval_drivemoe_bench2drive_closed_loop.sh": (
                "cwmdrivevla-drivemoe",
                "cfgs/drivemoe/bench2drive_closed_loop.yaml",
            ),
            "eval_unidrivevla_bench2drive_closed_loop.sh": (
                "cwmdrivevla-unidrivevla",
                "cfgs/unidrivevla/bench2drive_closed_loop.yaml",
            ),
        }
        for name, (environment, experiment) in expected.items():
            with self.subTest(script=name):
                text = _script(name)
                self.assertIn('source "$SCRIPT_DIR/lib/cluster_eval.sh"', text)
                self.assertIn("configure_cluster_eval", text)
                self.assertIn(f"conda activate {environment}", text)
                self.assertIn(f"--config {experiment}", text)
                self.assertIn('--config "$LOCAL_CONFIG"', text)
                self.assertIn("tools/eval.py", text)
                self.assertIn("DRY_RUN", text)
                self.assertNotIn("torchrun", text)
                self.assertNotIn("--nproc_per_node", text)
                self.assertNotIn("third_party", text)
                self.assertNotIn("GWMDriveVLAv1", text)
                if name.startswith("eval_unidrivevla"):
                    self.assertIn("deformable_aggregation_ext", text)
                    self.assertIn("build_unidrivevla_bench2drive_ops.sh", text)

    def test_closed_loop_public_configs_are_framework_owned(self) -> None:
        for path in (
            ROOT / "cfgs/drivemoe/bench2drive_closed_loop.yaml",
            ROOT / "cfgs/unidrivevla/bench2drive_closed_loop.yaml",
        ):
            with self.subTest(config=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertIn("RUNTIME: simulation", text)
                self.assertIn("SIMULATOR: bench2drive", text)
                self.assertIn("MODE: closed_loop", text)
                self.assertIn("ROUTE_METADATA: auto", text)
                self.assertNotIn("SCENARIOS:", text)
                self.assertNotIn("third_party", text)
                self.assertNotIn("GWMDriveVLAv1", text)

    def test_bench2drive_runtime_dependencies_are_declared(self) -> None:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("simulation = [", text)
        for dependency in (
            "py-trees",
            "networkx",
            "Shapely",
            "ephem",
            "tabulate",
            "simple-watchdog-timer",
            "scipy",
        ):
            self.assertIn(dependency, text)

    def test_unidrivevla_extension_builder_uses_new_framework_source(self) -> None:
        text = _script("build_unidrivevla_bench2drive_ops.sh")
        self.assertIn("cwmdrivevla/models/unidrivevla/bench2drive", text)
        self.assertIn("setup.py build_ext --inplace", text)
        self.assertIn("TORCH_CUDA_ARCH_LIST", text)
        self.assertIn("MAX_JOBS", text)
        self.assertNotIn("third_party", text)
        self.assertNotIn("GWMDriveVLAv1", text)


if __name__ == "__main__":
    unittest.main()
