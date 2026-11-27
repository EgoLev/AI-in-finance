"""Fresh-clone regression for the Study 2 seal inputs (D-099); no fits, no sealed data."""

from pathlib import Path

import pytest
from integration.test_polish_reproduction import git, index_entries, tree_entries
from study2.test_feasibility_and_preservation import scratch_repo  # noqa: F401

pytestmark = pytest.mark.unit
PRIMARY_RECEIPT_BLOB = b"fd66d8e073acab03e8b37a3616cd08fab4af28a4"


def check_receipts(repo: Path, receipt: Path, release: Path, blob: bytes) -> None:
    git(repo, "ls-files", "--error-unmatch", str(receipt))
    for path in (receipt, release):
        assert (repo / path).is_file() and not (repo / path).is_symlink(), path
        assert git(repo, "hash-object", "--", str(path)).strip() == blob
        expected = ("100644", blob.decode("ascii"))
        name = path.as_posix()
        assert tree_entries(repo, "HEAD", (name,)).get(name) == expected
        assert index_entries(repo, (name,)).get(name) == expected


def test_primary_receipt_is_tracked_and_equals_the_release_copy():
    check_receipts(
        Path.cwd(),
        Path("results/study2/primary_complete.json"),
        Path("results/study2/releases/A1a-D067/primary_complete.json"),
        PRIMARY_RECEIPT_BLOB,
    )


def test_receipt_index_mismatch_is_detected(scratch_repo: Path) -> None:  # noqa: F811
    receipt, release = Path("receipt.json"), Path("release.json")
    for path in (receipt, release):
        (scratch_repo / path).write_bytes(b"receipt\n")
    git(scratch_repo, "add", str(receipt), str(release))
    git(scratch_repo, "commit", "-qm", "receipts")
    blob = git(scratch_repo, "hash-object", str(receipt)).strip()
    (scratch_repo / receipt).write_bytes(b"different\n")
    git(scratch_repo, "add", str(receipt))
    (scratch_repo / receipt).write_bytes(b"receipt\n")
    with pytest.raises(AssertionError):
        check_receipts(scratch_repo, receipt, release, blob)
