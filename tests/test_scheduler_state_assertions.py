"""The portability assertion must still detect all training-state drift."""

import pytest

from tests.scheduler_assertions import assert_scheduler_state_equal


@pytest.mark.parametrize("verbose", [False, True])
def test_only_verbose_metadata_is_optional(verbose):
    expected = {"last_epoch": 3, "base_lrs": [0.02], "_last_lr": [0.014], "_step_count": 4}
    actual = dict(expected, verbose=verbose)
    assert_scheduler_state_equal(actual, expected)
    assert_scheduler_state_equal(expected, actual)
    assert "verbose" in actual  # The assertion must not mutate saved state.


@pytest.mark.parametrize("change", [
    {"last_epoch": 4}, {"base_lrs": [0.03]}, {"_last_lr": [0.01]},
    {"_step_count": 5}, {"unexpected_state": 1},
])
def test_non_logging_state_mismatch_is_never_ignored(change):
    expected = {"last_epoch": 3, "base_lrs": [0.02], "_last_lr": [0.014], "_step_count": 4}
    with pytest.raises(AssertionError):
        assert_scheduler_state_equal(dict(expected, **change), expected)
