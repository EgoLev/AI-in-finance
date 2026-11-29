"""Deterministic memory availability for Study 5 tests."""

from types import SimpleNamespace

import pytest

from aatc.execution import GIB


@pytest.fixture
def real_free_ram():
    """Opt out of the Study 5 memory probe patch."""


@pytest.fixture(autouse=True)
def deterministic_ram_probe(request, monkeypatch):
    """Provide a fixed RAM probe unless a test explicitly opts out."""
    if "real_free_ram" not in request.fixturenames:
        monkeypatch.setattr(
            "aatc.execution.psutil.virtual_memory",
            lambda: SimpleNamespace(available=12 * GIB, total=16 * GIB),
        )
