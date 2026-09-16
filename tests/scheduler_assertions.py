"""Strict scheduler-state comparison across Torch's logging-metadata versions."""


def assert_scheduler_state_equal(actual, expected):
    # Older Torch versions retain `verbose`, newer ones may omit it. It affects
    # logging, not the LR schedule. Never relax counters, LR values or any other
    # fields; resumed LR traces are checked separately in the policy tests.
    actual, expected = dict(actual), dict(expected)
    actual.pop("verbose", None)
    expected.pop("verbose", None)
    assert actual == expected
