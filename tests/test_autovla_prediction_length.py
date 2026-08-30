from __future__ import annotations

import importlib

import pytest
import torch


def _entry():
    return importlib.import_module("cwmdrivevla.models.autovla.autovla")


class _PromptInputs(dict):
    def __init__(self):
        input_ids = torch.tensor([[10, 11]], dtype=torch.long)
        super().__init__(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
        )
        self.input_ids = input_ids


class _GeneratedVLM(torch.nn.Module):
    def __init__(self, action_ids):
        super().__init__()
        self.action_ids = action_ids

    def generate(self, input_ids, **kwargs):
        completion = torch.tensor(
            [self.action_ids + [2]],
            dtype=torch.long,
        )
        return torch.cat([input_ids, completion], dim=1)


class _Processor:
    @staticmethod
    def decode(token_ids):
        return "decoded"


class _ActionTokenizer:
    @staticmethod
    def decode_token_ids_to_trajectory(token_ids):
        initial_pose = torch.full((1, 1, 3), -1.0)
        poses = token_ids.to(torch.float32).view(1, -1, 1).repeat(1, 1, 3)
        return torch.cat([initial_pose, poses], dim=1)


@pytest.mark.parametrize(
    ("generated_action_ids", "expected_action_ids"),
    [
        (list(range(100, 111)), list(range(100, 110))),
        ([100, 101, 102], [100, 101, 102, 0, 0, 0, 0, 0, 0, 0]),
    ],
)
def test_predict_normalizes_action_tokens_to_configured_pose_count(
    generated_action_ids,
    expected_action_ids,
):
    entry = _entry()

    class PredictHarness(entry.AutoVLA):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.device = torch.device("cpu")
            self.vlm = _GeneratedVLM(generated_action_ids)
            self.processor = _Processor()
            self.action_tokenizer = _ActionTokenizer()
            self.action_start_id = 100
            self.num_poses = 10
            self.gen_conf = {
                "max_length": 64,
                "temperature": 0.01,
                "top_k": 50,
                "top_p": 0.95,
            }

        def get_prompt(self, input_features, image_mode="video"):
            return _PromptInputs()

    trajectory, cot = PredictHarness().predict({})

    assert cot == "decoded"
    assert trajectory[:, 0].tolist() == expected_action_ids
