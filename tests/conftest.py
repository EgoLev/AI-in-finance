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


@pytest.fixture(scope="session")
def protocol():
    return load_protocol()


@pytest.fixture(scope="session")
def daily():
    return load_daily()


@pytest.fixture(scope="session")
def calendar(daily):
    return build_calendar(daily.index)
