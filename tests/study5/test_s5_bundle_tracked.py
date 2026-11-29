"""The committed evaluation bundle must not be hidden by an ignore rule (clean-clone guard)."""

import json
import subprocess
from pathlib import Path

BUNDLE = Path("results/study5/bundle")


def test_every_bundle_file_is_tracked_by_git() -> None:
    manifest = json.loads((BUNDLE / "bundle_manifest.json").read_text(encoding="utf-8"))
    names = [f"{BUNDLE.as_posix()}/{name}" for name in manifest["files"]]
    tracked = set(
        subprocess.check_output(["git", "ls-files", "--", BUNDLE.as_posix()], text=True).split("\n")
    )
    missing = [name for name in names if name not in tracked]
    assert not missing, f"bundle files not tracked (ignored?): {missing[:5]}"
