"""Macro file integrity and the accounting of missing holding-window returns."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_s5_panel import frames, small_config

from aatc.study5.panel import build_panel_from_frames, load_inputs

pytestmark = pytest.mark.unit


def _write_all(root: Path) -> None:
    cfg = small_config()
    for key, frame in zip(("industries", "market", "macro"), frames(), strict=True):
        path = root / getattr(cfg.data, key)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)
    for names in (("industries", "market"), ("macro",)):
        paths = [root / getattr(cfg.data, name) for name in names]
        files = {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in paths}
        (paths[0].parent / "manifest.json").write_bytes(json.dumps({"files": files}).encode())


def test_load_inputs_verifies_macro_hash_before_decoding(tmp_path: Path) -> None:
    cfg = small_config()
    _write_all(tmp_path)
    for loaded, expected in zip(load_inputs(cfg, tmp_path), frames(), strict=True):
        pd.testing.assert_frame_equal(loaded, expected, check_freq=False)
    macro = tmp_path / cfg.data.macro
    macro.write_bytes(b"not a parquet file")
    # Undecodable bytes: only a hash check made before reading can produce this error.
    with pytest.raises(ValueError, match=r"sha256 mismatch: goyal_monthly_derived\.parquet"):
        load_inputs(cfg, tmp_path)


def test_load_inputs_rejects_valid_but_different_macro_file(tmp_path: Path) -> None:
    cfg = small_config()
    _write_all(tmp_path)
    changed = frames()[2]
    changed.iloc[0, 0] += 1.0
    changed.to_parquet(tmp_path / cfg.data.macro)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_inputs(cfg, tmp_path)


@pytest.mark.parametrize("missing_manifest", [True, False])
def test_load_inputs_rejects_missing_manifest_or_entry(
    tmp_path: Path, missing_manifest: bool
) -> None:
    cfg = small_config()
    _write_all(tmp_path)
    manifest = (tmp_path / cfg.data.macro).with_name("manifest.json")
    if missing_manifest:
        manifest.unlink()
    else:
        manifest.write_bytes(b'{"files": {}}')
    with pytest.raises(ValueError, match=r"goyal_monthly_derived\.parquet"):
        load_inputs(cfg, tmp_path)


def test_missing_holding_return_of_active_industry_is_zero_and_counted() -> None:
    industry, market, macro = frames()
    # Industry A is active at the first decision (day 5) and misses day 8 inside its window.
    assert np.isnan(industry.iloc[8, 0])
    panel = build_panel_from_frames(industry, market, macro, small_config())
    assert panel.active[0, 0]
    assert panel.missing_count[0, 0] == 1
    # The missing day contributes a zero return: the product of the three valid days.
    assert panel.ret[0, 0] == pytest.approx(1.1 * 0.9 * 1.2 - 1, abs=1e-12)
    # Counts are zero for inactive industries and for active ones without gaps.
    np.testing.assert_array_equal(panel.missing_count[0], [1, 0, 0, 0])
