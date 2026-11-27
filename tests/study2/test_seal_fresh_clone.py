"""Fresh-clone regression for the Study 2 seal inputs (D-099); no fits, no sealed data."""

import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
PRIMARY_RECEIPT_BLOB = b"fd66d8e073acab03e8b37a3616cd08fab4af28a4"


def test_primary_receipt_is_tracked_and_equals_the_release_copy():
    receipt = Path("results/study2/primary_complete.json")
    release = Path("results/study2/releases/A1a-D067/primary_complete.json")
    subprocess.run(["git", "ls-files", "--error-unmatch", str(receipt)], check=True)
    for path in (receipt, release):
        assert path.is_file() and not path.is_symlink(), path
        oid = subprocess.check_output(["git", "hash-object", "--", str(path)])
        assert oid.rstrip(b"\n") == PRIMARY_RECEIPT_BLOB, path
