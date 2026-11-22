"""Launch scope denial happens without reading any sealed data or fitting."""

from pathlib import Path

import pytest

from aatc.study2.authorization import check

pytestmark = pytest.mark.unit


def test_withdrawn_steps_denied_and_real_steps_need_explicit_human_launch():
    root = Path.cwd()
    for step in ("A1b", "A1c", "risk-linear", "controls-A1b", "forecaster-control"):
        with pytest.raises(PermissionError, match="retired/withdrawn"):
            check(root, step, synthetic=False, human_launch=True)
    for step in ("A1a", "K", "forecaster-evaluation"):
        with pytest.raises(PermissionError, match="human-launch"):
            check(root, step, synthetic=False, human_launch=False)
        check(root, step, synthetic=False, human_launch=True)
    check(root, "A1a-calibration", synthetic=False, human_launch=False)
    check(root, "synthetic-software-test", synthetic=True, human_launch=False)
