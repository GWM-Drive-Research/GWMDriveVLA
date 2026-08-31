"""Run one official DriveMoE sample and record a compact inference artifact.

Run this from the upstream DriveMoE checkout with that checkout on PYTHONPATH.
The supplied work directory must contain exactly the small smoke-test split that
should be evaluated; this tool does not alter the upstream repository or data.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import tensorflow as tf
from omegaconf import OmegaConf

import src.agent.drivemoe.eval as official_eval
from src.data.utils.normalization import Normalize


def _report_stub(y_true, y_pred, *, target_names=None, output_dict=False, **kwargs):
    """Let the official one-sample loop finish past its fixed-class report."""

    del y_true, y_pred, kwargs
    if not output_dict:
        return "classification report omitted for one-sample weight smoke test"
    report = {
        "accuracy": 1.0,
        "macro avg": {"f1-score": 1.0},
    }
    report.update({name: {"f1-score": 1.0} for name in target_names or ()})
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--pretrained-model", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--statistics", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    tf.random.set_seed(args.seed)
    config = OmegaConf.load(args.config)
    config.gpu_id = 0
    config.multi_gpu = False
    config.log_dir = str(Path(args.output).resolve().parent / "drivemoe_smoke_log")
    config.checkpoint_path = args.checkpoint
    config.pretrained_model_path = args.pretrained_model
    config.data.work_dir = args.work_dir
    config.data.statistics_path = args.statistics
    config.data.split = args.split
    config.device_batch_size = 1
    config.num_workers = 0
    config.use_bf16 = args.bf16

    official_eval.classification_report = _report_stub
    agent = official_eval.DriveMoEEvalAgent(config)
    original_infer = agent.model.infer_action
    artifact: dict[str, object] = {}

    def capture(**inputs):
        torch.manual_seed(args.seed)
        actions, camera_logits, scenario_logits = original_infer(**inputs)
        final_scenario = (
            scenario_logits[-1]
            if isinstance(scenario_logits, (tuple, list))
            else scenario_logits
        )
        normalizer = Normalize.get_instance(args.statistics)
        x, y = normalizer.infer_traj(actions[0:1])
        trajectory = torch.stack([x, y], dim=-1)
        artifact.update(
            checkpoint=str(Path(args.checkpoint).resolve()),
            pretrained_model=str(Path(args.pretrained_model).resolve()),
            actions_shape=list(actions.shape),
            actions_finite=bool(torch.isfinite(actions).all().item()),
            normalized_actions=actions[0].detach().float().cpu().tolist(),
            trajectory=trajectory.detach().float().cpu().tolist(),
            camera_route=int(camera_logits.argmax(dim=-1)[0].item()),
            scenario_route=int(final_scenario.argmax(dim=-1)[0].item()),
        )
        return actions, camera_logits, scenario_logits

    agent.model.infer_action = capture
    agent.run()
    if not artifact:
        raise RuntimeError("Official DriveMoE loop completed without an inference result")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(json.dumps(artifact, ensure_ascii=False))


if __name__ == "__main__":
    main()
