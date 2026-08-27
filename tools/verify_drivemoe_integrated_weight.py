"""Record one deterministic DriveMoE inference through the integrated runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tensorflow as tf
import torch

from cwmdrivevla.datasets import build_dataloader
from cwmdrivevla.engine.batch import move_to_device
from cwmdrivevla.models import build_trainer
from cwmdrivevla.utils.config import load_configs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = load_configs(args.config)
    torch.manual_seed(args.seed)
    loader = build_dataloader(config, training=False)
    trainer = build_trainer(config, eval_loader=loader)
    trainer.model.eval()

    tf.random.set_seed(args.seed)
    canonical_batch = next(iter(loader))
    native_batch = trainer.prepare_batch(canonical_batch, training=False)
    native_batch = move_to_device(native_batch, trainer.native_device)
    torch.manual_seed(args.seed)
    with torch.no_grad():
        actions, camera_logits, scenario_logits = trainer.model.infer_action(
            **native_batch
        )
    final_scenario = (
        scenario_logits[-1]
        if isinstance(scenario_logits, (tuple, list))
        else scenario_logits
    )
    trajectory = trainer.processor.recover_actions(actions)
    artifact = {
        "actions_shape": list(actions.shape),
        "actions_finite": bool(torch.isfinite(actions).all().item()),
        "normalized_actions": actions[0].detach().float().cpu().tolist(),
        "trajectory": trajectory[0].detach().float().cpu().tolist(),
        "camera_route": int(camera_logits.argmax(dim=-1)[0].item()),
        "scenario_route": int(final_scenario.argmax(dim=-1)[0].item()),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(json.dumps(artifact, ensure_ascii=False))


if __name__ == "__main__":
    main()
