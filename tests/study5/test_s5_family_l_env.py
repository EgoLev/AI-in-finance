"""Verify environments/study5-family-l pins exact shared package versions with root uv.lock."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT_LOCK = Path("uv.lock")
FAMILY_L_LOCK = Path("environments/study5-family-l/uv.lock")


def _versions(path: Path) -> dict[str, set[str]]:
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    out: dict[str, set[str]] = {}
    for pkg in data.get("package", []):
        name = pkg.get("name")
        version = pkg.get("version")
        if name and version is not None:
            out.setdefault(str(name), set()).add(str(version))
    return out


def test_family_l_lock_matches_root_lock_for_all_shared_packages() -> None:
    assert FAMILY_L_LOCK.exists(), "missing environments/study5-family-l/uv.lock"
    root_pkgs = _versions(ROOT_LOCK)
    fam_pkgs = _versions(FAMILY_L_LOCK)
    shared = sorted(set(root_pkgs) & set(fam_pkgs))
    assert len(shared) >= 100
    assert "scikit-learn" in fam_pkgs
    mismatches = {
        name: (root_pkgs[name], fam_pkgs[name])
        for name in shared
        if root_pkgs[name] != fam_pkgs[name]
    }
    assert not mismatches, f"shared package version mismatches: {mismatches}"
