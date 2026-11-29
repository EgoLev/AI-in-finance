"""Post-hoc output and manifest tests using synthetic inputs."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from test_s5_evaluate import make_config, make_panel

from aatc.study5 import posthoc as p

pytestmark = pytest.mark.unit
F1 = "f1_ensemble_diagnostics.json"
HAR = "har_input_diagnostics.json"
SELECTION = "selection_regularisation.json"


def test_tuning_curves_committed_and_regeneration(tmp_path: Path) -> None:
    import csv

    root = Path(__file__).resolve().parents[2]
    saved = root / p.DEFAULT_OUT
    path = saved / p._TUNING_FILE
    manifest = json.loads((saved / p.POSTHOC_MANIFEST).read_bytes())
    entry = manifest["files"][path.name]
    assert entry["sha256"] == p._sha256(path)
    assert entry["requires_refit"] is False
    assert "1980-1989" in entry["scope"]
    assert p._sha256(saved / "README.md") == manifest["files"]["README.md"]["sha256"]
    assert path.name in (saved / "README.md").read_text(encoding="utf-8")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and {row["label"] for row in rows} == {p.LABEL}
    assert {row["fold"] for row in rows} == {"1980"}
    assert {row["family_run"] for row in rows} == {"tuning", "tuning_ext", "tuning_l"}
    assert all(
        not row["epoch"] and not row["train_value"]
        for row in rows
        if row["family_run"] == "tuning_l"
    )
    if all(
        (root / p.tables.RUN_ROOT / name / "units").is_dir()
        for name in ("tuning", "tuning_ext", "tuning_l")
    ):
        p.export_tuning_curves(root, root / p.DEFAULT_BUNDLE, tmp_path)
        assert (tmp_path / path.name).read_bytes() == path.read_bytes()
        assert json.loads((tmp_path / p.POSTHOC_MANIFEST).read_bytes())["files"][path.name] == entry


def test_tuning_curves_missing_runs_preserves_output(tmp_path: Path) -> None:
    root, out = tmp_path / "repo", tmp_path / "out"
    out.mkdir()
    saved = out / p._TUNING_FILE
    saved.write_bytes(b"saved\n")
    (out / p.POSTHOC_MANIFEST).write_bytes(b"{}\n")
    assert p.export_tuning_curves(root, root / "bundle", out) == []
    assert saved.read_bytes() == b"saved\n"


def test_output_dir_accepts_clean_scratch_and_default(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    bundle = root / p.DEFAULT_BUNDLE
    scratch = tmp_path / "scratch"
    p._check_output_dir(root, bundle, scratch)
    p._check_output_dir(root, bundle, root / p.DEFAULT_OUT)
    scratch.mkdir()
    p._check_output_dir(root, bundle, scratch)
    (scratch / p.POSTHOC_MANIFEST).write_bytes(b"{}\n")
    p._check_output_dir(root, bundle, scratch)


@pytest.mark.parametrize(
    "location",
    [
        "",
        "..",
        "configs/child",
        "docs",
        "data",
        "results/study5",
        "results/study5/bundle/child",
        "results/study5/runs",
        "results/study5/final_future/child",
        "../external_bundle",
        "../external_bundle/saved",
        "../external_bundle/saved/child",
    ],
)
def test_output_dir_rejects_overlap_with_inputs(tmp_path: Path, location: str) -> None:
    root = tmp_path / "repo"
    bundle = tmp_path / "external_bundle/saved"
    with pytest.raises(ValueError, match="separate from inputs"):
        p._check_output_dir(root, bundle, root / location)


@pytest.mark.parametrize("run", [p.run_posthoc, p.run_audit_diagnostics])
def test_both_modes_reject_unrelated_output_directory(
    tmp_path: Path, run: Callable[[Path, Path, Path], object]
) -> None:
    out = tmp_path / "unrelated"
    out.mkdir()
    (out / "file.txt").write_bytes(b"saved\n")
    with pytest.raises(ValueError, match="empty or contain a post-hoc manifest"):
        run(tmp_path / "repo", tmp_path / "bundle", out)


def test_base_regeneration_preserves_verified_files(tmp_path: Path) -> None:
    name = "family_l_mapping.csv"
    manifest = p.write_posthoc(tmp_path, {name: [{"n": 5}]}, {})
    audit = b'{"synthetic": true}\n'
    (tmp_path / HAR).write_bytes(audit)
    info = {"sha256": hashlib.sha256(audit).hexdigest(), "requires_refit": True, "scope": "saved"}
    manifest["files"][HAR] = info
    manifest["files"][F1] = {"sha256": "missing", "requires_refit": False}
    p.tables._write_json(tmp_path / p.POSTHOC_MANIFEST, manifest)
    # Files regenerated on this call may replace previous bytes, even when they changed.
    (tmp_path / name).write_bytes(b"old base\n")

    updated = p.write_posthoc(tmp_path, {name: [{"n": 20}]}, {})
    assert updated["files"][HAR] == info
    assert (tmp_path / HAR).read_bytes() == audit
    assert F1 not in updated["files"]
    assert updated["files"][name]["sha256"] != manifest["files"][name]["sha256"]
    readme = (tmp_path / "README.md").read_text(encoding="utf-8")
    assert "family_l_mapping.csv" in readme
    assert readme.count("## Additional audit diagnostics") == 1
    manifest_path = tmp_path / p.POSTHOC_MANIFEST
    manifest_bytes = manifest_path.read_bytes()
    inventory = json.loads(manifest_bytes)["files"]
    assert list(inventory) == sorted(updated["files"])
    for filename, entry in inventory.items():
        assert entry["sha256"] == hashlib.sha256((tmp_path / filename).read_bytes()).hexdigest()

    (tmp_path / HAR).write_bytes(b"changed\n")
    with pytest.raises(ValueError, match=r"inventory mismatch: har_input_diagnostics\.json"):
        p.write_posthoc(tmp_path, {name: [{"n": 49}]}, {})
    assert manifest_path.read_bytes() == manifest_bytes
    assert p._sha256(tmp_path / name) == updated["files"][name]["sha256"]


def test_sha256_lf_normalises_crlf(tmp_path: Path) -> None:
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    data = b'{\n  "x": 1\n}\n'
    lf.write_bytes(data)
    crlf.write_bytes(data.replace(b"\n", b"\r\n"))
    assert p._sha256(lf) != p._sha256(crlf)
    assert p._sha256_lf(lf) == p._sha256_lf(crlf) == hashlib.sha256(data).hexdigest()


def test_f1_available_requires_forecaster_directory(tmp_path: Path) -> None:
    assert not p._f1_available(tmp_path)
    (tmp_path / p.tables.RUN_ROOT).mkdir(parents=True)
    assert not p._f1_available(tmp_path)
    (tmp_path / p.tables.RUN_ROOT / "forecaster").mkdir()
    assert p._f1_available(tmp_path)


def test_audit_diagnostics_clean_clone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, bundle, out = tmp_path / "repo", tmp_path / "bundle", tmp_path / "scratch"
    bundle.mkdir()
    (bundle / p.MANIFEST).write_bytes(b"{}\n")
    (root / "configs").mkdir(parents=True)
    for name in (p.CONFIG_PATH, p.FAMILY_L_CONFIG_PATH):
        (root / name).write_bytes(b"synthetic config\n")
    rho = root / "results/study5/diagnostics/rho_table/rho_table.json"
    rho.parent.mkdir(parents=True)
    rho.write_bytes(b'{\r\n  "0.1": {"delta_vs_rho0": 0.2, "se_vs_rho0": 0.1}\r\n}\r\n')

    config = make_config()
    panel = make_panel(config)
    fold = p.folds.make_folds(panel, config, "test")[0]
    panel = replace(panel, missing_count=np.zeros_like(panel.missing_count), rv=panel.rv.copy())
    training = panel.active[fold.train_rows]
    (i, a), (j, b) = np.argwhere(training)[:2]
    panel.missing_count[fold.train_rows[i], a] = 2
    panel.rv[fold.train_rows[j], b] = config.forecaster.variance_floor

    source = Mock()
    locks = {"core_lock_sha256": "synthetic lock"}
    validate_runs = Mock(side_effect=AssertionError("raw runs are absent"))
    monkeypatch.setattr(p, "BundleSource", Mock(return_value=source))
    monkeypatch.setattr(p.tables, "evaluation_config", Mock(return_value=(config, {}, None, None)))
    monkeypatch.setattr(p.tables, "evaluation_locks", Mock(return_value=locks))
    monkeypatch.setattr(p, "load_inputs", Mock(return_value=(None, None, None)))
    monkeypatch.setattr(p, "build_panel_from_frames", Mock(return_value=panel))
    monkeypatch.setattr(p.runs, "validate_consumed_runs", validate_runs)

    assert set(p.run_audit_diagnostics(root, bundle, out)) == {
        HAR,
        SELECTION,
        "README.md",
        p.POSTHOC_MANIFEST,
    }
    source.validate.assert_called_once_with(root, "test", config, {}, set(), None, None)
    source.task.assert_not_called()
    validate_runs.assert_not_called()
    skip = (
        "skipped f1_ensemble_diagnostics.json: requires individual F1 seed units in "
        "results/study5/runs/forecaster (absent in a clean clone)\n"
    )
    assert capsys.readouterr().err == skip
    manifest_path = out / p.POSTHOC_MANIFEST
    manifest = json.loads(manifest_path.read_bytes())
    assert manifest["schema"] == "study5-posthoc-1"
    assert manifest["label"] == p.LABEL
    assert manifest["bundle_manifest_sha256"] == p._sha256(bundle / p.MANIFEST)
    assert manifest["config_hashes"] == {
        name: p._sha256(root / name) for name in (p.CONFIG_PATH, p.FAMILY_L_CONFIG_PATH)
    }
    assert manifest["lock_hashes"] == locks
    assert manifest["files"].keys() == {HAR, SELECTION, "README.md"}
    readme = (out / "README.md").read_text(encoding="utf-8")
    assert readme.startswith(f"# Study 5 post-hoc analyses\n\n{p.LABEL}\n")
    assert "## Additional audit diagnostics" in readme
    assert "precision.csv" not in readme
    selection = json.loads((out / SELECTION).read_bytes())
    assert selection["source_sha256"] == p._sha256_lf(rho)
    assert selection["source_sha256_normalisation"] == "LF line endings"
    assert selection["rho_delta_in_se"] == {"0.1": 2.0}

    har = json.loads((out / HAR).read_bytes())
    missing_only = training.copy()
    missing_only[i, a] = False
    missing_or_floor = missing_only.copy()
    missing_or_floor[j, b] = False
    for variant, mask, cells in (
        ("variant_missing_gt0", missing_only, 1),
        ("variant_missing_or_floor", missing_or_floor, 2),
    ):
        result = har[variant]
        expected = p.har.fit_har(
            np.log(panel.rv[fold.train_rows]),
            panel.har_raw[fold.train_rows],
            mask,
            config.forecaster.variance_floor,
            config.forecaster.har_min_rows_intercept,
        )
        assert result["cells"] == cells
        assert result["missing_days"] == 2
        assert result["beta"] == pytest.approx(expected.beta)
        assert result["smearing"] == pytest.approx(expected.smearing)
        assert result["smearing_change"] == pytest.approx(
            expected.smearing - har["original_smearing"]
        )
        assert result["max_absolute_beta_change"] == pytest.approx(
            np.max(np.abs(expected.beta - har["original_beta"]))
        )

    saved_f1 = b'{"saved": true}\n'
    (out / F1).write_bytes(saved_f1)
    entry = {"sha256": hashlib.sha256(saved_f1).hexdigest(), "requires_refit": False}
    manifest["files"][F1] = entry
    p.tables._write_json(manifest_path, manifest)
    assert set(p.run_audit_diagnostics(root, bundle, out)) == {HAR, SELECTION, p.POSTHOC_MANIFEST}
    assert capsys.readouterr().err == skip
    assert (out / F1).read_bytes() == saved_f1
    assert json.loads(manifest_path.read_bytes())["files"][F1] == entry

    (out / HAR).write_bytes(b"changed\n")
    with pytest.raises(ValueError, match=r"inventory mismatch: har_input_diagnostics\.json"):
        p.run_audit_diagnostics(root, bundle, out)


def _load_cli() -> object:
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "scripts" / "study5_posthoc.py"
    spec = importlib.util.spec_from_file_location("study5_posthoc_cli", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_happy_path_prints_written_files(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cli: Any = _load_cli()
    calls: list[tuple[str, Path]] = []

    def base(root: Path, bundle: Path, out: Path) -> dict[str, Any]:
        calls.append(("base", out))
        return {"files": {"precision.csv": {}, "README.md": {}, "unlisted.txt": {}}}

    def audit(root: Path, bundle: Path, out: Path) -> list[str]:
        calls.append(("audit", out))
        return [HAR, SELECTION, "posthoc_manifest.json"]

    monkeypatch.setattr(cli, "run_posthoc", base)
    monkeypatch.setattr(cli, "run_audit_diagnostics", audit)
    scratch = tmp_path / "scratch"
    monkeypatch.setattr("sys.argv", ["study5_posthoc.py", "--out", str(scratch)])
    cli.main()
    assert capsys.readouterr().out.splitlines() == [
        "wrote README.md",
        "wrote posthoc_manifest.json",
        "wrote precision.csv",
    ]
    monkeypatch.setattr(
        "sys.argv", ["study5_posthoc.py", "--audit-diagnostics", "--out", str(scratch)]
    )
    cli.main()
    assert capsys.readouterr().out.splitlines() == [
        f"wrote {HAR}",
        "wrote posthoc_manifest.json",
        f"wrote {SELECTION}",
    ]
    assert calls == [("base", scratch), ("audit", scratch)]
    monkeypatch.setattr(
        "sys.argv", ["study5_posthoc.py", "--audit-diagnostics", "--refresh-precision"]
    )
    with pytest.raises(SystemExit):
        cli.main()
