"""Regression: the generation suffix must not mask the supervised response."""
import sys
from types import SimpleNamespace

import pytest
import torch

from cwmdrivevla.models.autovla.processor import AutoVLASFTBatchBuilder


@pytest.mark.parametrize('prefix', [[11, 12], [11, 12, 13, 14]])
def test_sft_keeps_action_labels_before_trailing_generation_header(monkeypatch, prefix):
    # Replay the real tokenizer's two-header layout; image decoding is external I/O.
    sequence = prefix + [151644, 77091, 198, 42, 151665, 151666, 151645, 198, 151644, 77091, 198]

    class TokenizedTranscript:
        def apply_chat_template(self, messages, **kwargs):
            return 'prepared transcript'

        def __call__(self, **kwargs):
            return {'input_ids': torch.tensor([sequence]), 'attention_mask': torch.ones(1, len(sequence), dtype=torch.long)}

    monkeypatch.setitem(sys.modules, 'qwen_vl_utils', SimpleNamespace(process_vision_info=lambda messages: (None, [])))
    core = SimpleNamespace(processor=TokenizedTranscript(), video_conf={},
                           action_tokenizer=lambda values: '<action_0><action_1>')
    builder = AutoVLASFTBatchBuilder(core, {'model': {'tokens': {'assistant_id': [151644, 77091]}, 'use_cot': False}})
    item = {'input_features': {'images': {name: ['frame.jpg'] * 4 for name in ['front_camera', 'front_left_camera', 'front_right_camera']},
                               'vehicle_velocity': 1.0, 'vehicle_acceleration': 0.0, 'driving_command': 'straight'},
            'gt_action': [0, 1], 'gt_trajectory': [[1, 0, 0], [2, 0, 0]], 'reasoning': None}
    batch = builder([item])
    assert batch['labels'][0].tolist() == [-100] * len(prefix) + [151644, 77091, 198, 42, 151665, 151666, 151645, 198, 151644, 77091, 198]
    assert batch['labels'][batch['labels'] >= 151665].tolist() == [151665, 151666]
    assert batch['input_ids'][0].tolist() == sequence
