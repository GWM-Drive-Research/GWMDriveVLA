from __future__ import annotations

import numpy as np
import pytest

from cwmdrivevla.simulation.bench2drive.runtime.sensors import (
    SensorFrameBuffer,
    decode_image,
    decode_lidar,
)


def test_sensor_decoders_match_carla_raw_memory_layout():
    bgra = bytes([1, 2, 3, 4, 5, 6, 7, 8])
    image = decode_image(bgra, width=2, height=1)
    lidar = decode_lidar(np.asarray([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.float32).tobytes())

    assert image.shape == (1, 2, 4)
    assert image.tolist() == [[[1, 2, 3, 4], [5, 6, 7, 8]]]
    assert lidar.shape == (2, 4)
    assert lidar[1].tolist() == [5.0, 6.0, 7.0, 8.0]


def test_sensor_buffer_returns_only_complete_same_frame_packets():
    buffer = SensorFrameBuffer(("front", "speed"))
    buffer.update("front", 10, "image-10")
    buffer.update("speed", 9, "speed-9")
    buffer.update("speed", 10, "speed-10")

    assert buffer.pop(10) == {
        "front": (10, "image-10"),
        "speed": (10, "speed-10"),
    }


def test_sensor_buffer_rejects_duplicate_and_unknown_sensor_ids():
    with pytest.raises(ValueError, match="duplicate sensor id"):
        SensorFrameBuffer(("front", "front"))
    buffer = SensorFrameBuffer(("front",))
    with pytest.raises(KeyError, match="unknown sensor"):
        buffer.update("rear", 1, object())
