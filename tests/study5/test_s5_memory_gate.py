"""Verify the Study 5 RAM probe and worker memory gate."""

import psutil
import pytest

from aatc.execution import GIB, MIB, RESERVE_BYTES, choose_workers


def test_insufficient_memory_still_raises():
    peak = 100 * MIB
    budget = (peak * 5 + 3) // 4
    with pytest.raises(MemoryError):
        choose_workers(peak, available_bytes=RESERVE_BYTES + budget - 1, total_bytes=16 * GIB)


def test_default_probe_uses_deterministic_memory():
    plan = choose_workers()
    assert plan.available_bytes == 12 * GIB
    assert plan.workers >= 1


def test_real_free_ram_opt_out(real_free_ram):
    assert psutil.virtual_memory().available > 0
