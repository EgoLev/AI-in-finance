"""Shared pytest fixtures.

Task T00 adds the `synthetic_market` fixture (docs/TEST_PLAN.md §0) to this file.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TMP_ROOT = ROOT / ".pytest_tmp"


@pytest.fixture
def tmp_path(request: pytest.FixtureRequest) -> Path:
    """Workspace-local temporary directory for one test (overrides pytest's built-in).

    Python 3.12.4+ on Windows gives directories created with mode 0o700 (pytest's default
    temp dirs) an owner-only ACL, which sandboxed agents cannot access. This fixture uses
    plain ``Path.mkdir`` (default mode) inside the repository instead (decision D-017).
    The directory is recreated for every run and kept afterwards for inspection.
    """
    name = re.sub(r"[^A-Za-z0-9_-]", "_", request.node.nodeid)[-150:]
    directory = TMP_ROOT / name
    if directory.resolve().parent != TMP_ROOT.resolve():
        raise ValueError("test temp directory must stay inside .pytest_tmp")
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    return directory
