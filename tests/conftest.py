"""Shared development-only data; no filesystem fixtures or notebook execution."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aif.data import build_calendar, load_daily, load_protocol


@pytest.fixture(scope="session", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def pytest_configure(config):
    config.addinivalue_line("markers", "real_gate: keep aif.manifest.gate active (committed code + manifest)")


@pytest.fixture(autouse=True)
def no_manifest_gate(request, monkeypatch):
    """Direct tune.run_step / final_test.run_final calls in toy roots skip the run-identity gate.

    The gate (git_dirty False + results/manifest.json) is tested explicitly with @pytest.mark.real_gate.
    """
    if request.node.get_closest_marker("real_gate") is None:
        from aif import manifest
        monkeypatch.setattr(manifest, "gate", lambda: None)


@pytest.fixture(scope="session")
def protocol():
    return load_protocol()


@pytest.fixture(scope="session")
def daily():
    return load_daily()


@pytest.fixture(scope="session")
def calendar(daily):
    return build_calendar(daily.index)
