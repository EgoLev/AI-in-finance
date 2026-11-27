"""Fresh-clone regression for the Study 2 seal inputs (D-099); no fits, no sealed data."""

import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


def test_primary_receipt_is_tracked_and_equals_the_release_copy():
    receipt = Path("results/study2/primary_complete.json")
    release = Path("results/study2/releases/A1a-D067/primary_complete.json")
    assert receipt.read_bytes().replace(b"\r\n", b"\n") == release.read_bytes().replace(
        b"\r\n", b"\n"
    )
    subprocess.run(["git", "ls-files", "--error-unmatch", str(receipt)], check=True)
