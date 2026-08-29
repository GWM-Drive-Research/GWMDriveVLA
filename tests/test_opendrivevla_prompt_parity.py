from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import torch

from cwmdrivevla.models.opendrivevla.processor import (
    IGNORE_INDEX,
    OpenDriveVLAProcessor,
    official_qwen_preprocess,
    parse_trajectory,
)


EXPECTED_QUESTION = (
    "Scene information: <scene_start><SCENE><scene_end>\n"
    "Object-wise tracking information: <track_start><TRACK><track_end>\n"
    "Map information: <map_start><MAP><map_end>\n"
    "Ego states: - Velocity (vx,vy): (0.00,0.50)"
    " - Heading Angular Velocity (v_yaw): (4.00)"
    " - Acceleration (ax,ay): (1.00,1.00)"
    " - Can Bus: (2.00,3.00)"
    " - Heading Speed: (3.50)"
    " - Steering: (8.00)\n"
    "Historical trajectory (last 2 seconds): "
    "[(0.00,0.00),(1.00,0.00),(3.00,1.00),(6.00,3.00)]\n"
    "Mission goal: keep forward\n"
    "Planning trajectory: <trajectory>"
)


def _sample() -> dict[str, object]:
    return {
        "meta": {"sample_id": "sample", "dataset": "nuscenes"},
        "sensors": {},
        "ego": {
            "history": np.asarray(
                [[0.0, 0.0], [1.0, 0.0], [3.0, 1.0], [6.0, 3.0]],
                dtype=np.float32,
            ),
            "status": np.arange(9, dtype=np.float32),
        },
        "navigation": {"command": np.asarray([0.0, 0.0, 1.0], dtype=np.float32)},
        "features": {"uniad": {"img": torch.tensor([1.0])}},
        "targets": {
            "planning": {
                "trajectory": np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
                "representation": "absolute",
                "coordinate_system": "x_forward_y_left_z_up",
            }
        },
    }


def _batch() -> dict[str, object]:
    sample = _sample()
    return {
        "meta": {"sample_id": ["sample"], "dataset": ["nuscenes"]},
        "sensors": {},
        "ego": {
            "history": np.asarray([sample["ego"]["history"]]),
            "status": np.asarray([sample["ego"]["status"]]),
        },
        "navigation": {
            "command": np.asarray([sample["navigation"]["command"]])
        },
        "features": {"uniad": {"img": torch.tensor([[1.0]])}},
        "targets": {
            "planning": {
                "trajectory": np.asarray(
                    [sample["targets"]["planning"]["trajectory"]]
                ),
                "representation": "absolute",
                "coordinate_system": "x_forward_y_left_z_up",
            }
        },
    }


class _Tokenizer:
    pad_token_id = None
    model_max_length = 3


def test_question_bytes_and_acceleration_match_official_prompt():
    question = OpenDriveVLAProcessor._question(_sample())

    assert question.encode("utf-8") == EXPECTED_QUESTION.encode("utf-8")
    assert "Acceleration (ax,ay): (1.00,1.00)" in question
    assert "Acceleration (ax,ay): (3.00,2.00)" not in question


def test_from_model_uses_full_config_and_model_owned_tokenization_helpers():
    tokenizer = _Tokenizer()
    train_formatter = object()
    eval_formatter = object()
    model = SimpleNamespace(
        model_config={"FUTURE_STEPS": 6},
        tokenizer=tokenizer,
        train_formatter=train_formatter,
        eval_formatter=eval_formatter,
    )
    full_config = {
        "MODEL": {"NAME": "OpenDriveVLA", "FUTURE_STEPS": 6},
        "TRAINER": {"AMP": True},
    }

    processor = OpenDriveVLAProcessor.from_model(full_config, model)

    assert processor.config == model.model_config
    assert processor.tokenizer is tokenizer
    assert processor.train_formatter is train_formatter
    assert processor.eval_formatter is eval_formatter


def test_training_collation_truncates_ids_and_labels_and_uses_zero_pad_fallback():
    tokenizer = _Tokenizer()
    observed: dict[str, object] = {}

    def formatter(conversations, selected_tokenizer):
        observed["conversations"] = copy.deepcopy(conversations)
        observed["tokenizer"] = selected_tokenizer
        return {
            "input_ids": torch.tensor([[7, 0, 8, 9, 10]], dtype=torch.long),
            "labels": torch.tensor([[11, 12, 13, 14, 15]], dtype=torch.long),
        }

    processor = OpenDriveVLAProcessor(
        {},
        tokenizer=tokenizer,
        train_formatter=formatter,
        eval_formatter=lambda question, selected: torch.tensor([1]),
    )

    native = processor.prepare(_batch(), training=True)

    assert observed["tokenizer"] is tokenizer
    assert observed["conversations"] == [[
        {"from": "human", "value": EXPECTED_QUESTION},
        {
            "from": "gpt",
            "value": "<traj_start>[(-2.00,1.00),(-4.00,3.00)]<traj_end>",
        },
    ]]
    assert native["input_ids"].tolist() == [[7, 0, 8]]
    assert native["labels"].tolist() == [[11, 12, 13]]
    assert native["labels"].dtype is torch.long
    assert native["attention_mask"].tolist() == [[True, False, True]]


class _OfficialTokenizer:
    model_max_length = 7

    def __deepcopy__(self, memo):
        del memo
        return self

    def add_tokens(self, values, *, special_tokens):
        del values, special_tokens

    def convert_tokens_to_ids(self, value):
        return 1000 + sum(value.encode("utf-8"))

    def apply_chat_template(self, messages):
        role = messages[0]["role"]
        return {
            "system": [10, 11, 12],
            "user": [13, 14, 15],
            "assistant": [16, 17, 18],
        }[role]


def test_official_qwen_training_transform_truncates_both_long_tensors():
    result = official_qwen_preprocess(
        [[
            {"from": "human", "value": "question"},
            {"from": "gpt", "value": "answer"},
        ]],
        _OfficialTokenizer(),
        system_message="system",
    )

    assert result["input_ids"].tolist() == [[10, 11, 12, 13, 14, 15, 16]]
    assert result["labels"].tolist() == [[
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        IGNORE_INDEX,
        16,
    ]]
    assert result["input_ids"].dtype is torch.long
    assert result["labels"].dtype is torch.long


def test_official_eval_conversation_order_and_inverse_prediction_conversion(monkeypatch):
    from cwmdrivevla.models.opendrivevla import official_runtime
    from cwmdrivevla.models.opendrivevla.opendrivevla import OpenDriveVLAModel

    events: list[tuple[object, ...]] = []

    class Conversation:
        system = "official system"
        roles = ("USER", "ASSISTANT")

        def copy(self):
            events.append(("copy",))
            return type(self)()

        def clear_conversation(self):
            events.append(("clear",))

        def append_message(self, role, value):
            events.append(("append", role, value))

        def get_prompt(self):
            events.append(("prompt",))
            return b"official prompt bytes"

    tokenizer = _Tokenizer()

    def tokenize(prompt, selected_tokenizer, *, return_tensors):
        events.append(("tokenize", prompt, selected_tokenizer, return_tensors))
        return torch.tensor([21, 22], dtype=torch.long)

    native_model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(
        official_runtime,
        "load_official_model",
        lambda *args, **kwargs: (
            tokenizer,
            native_model,
            SimpleNamespace(tokenizer_uniad_token=tokenize),
            Conversation(),
        ),
    )
    config = {
        "RUN": {"MODE": "inference"},
        "MODEL": {"NAME": "OpenDriveVLA", "MODEL_PATH": "remote/checkpoint"},
    }
    model = OpenDriveVLAModel.from_config(
        config,
        device=torch.device("cpu"),
        distributed=SimpleNamespace(enabled=False, local_rank=0),
    )
    processor = OpenDriveVLAProcessor.from_model(config, model)

    result = processor.prepare(_batch(), training=False)

    assert events == [
        ("copy",),
        ("clear",),
        ("append", "USER", EXPECTED_QUESTION),
        ("append", "ASSISTANT", None),
        ("prompt",),
        ("tokenize", b"official prompt bytes", tokenizer, "pt"),
    ]
    assert result["input_ids"].tolist() == [[21, 22]]
    np.testing.assert_array_equal(
        parse_trajectory("[(1.00,2.00),(3.00,4.00)]", steps=2),
        np.asarray([[2.0, -1.0], [4.0, -3.0]], dtype=np.float32),
    )
