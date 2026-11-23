"""Synthetic D-067 release proofs, preserved raw evidence and hand accounting; never real fits."""

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from aatc.config import load_protocol
from aatc.study2 import production
from aatc.study2.artifacts import publish_json, read_arrays, write_arrays
from aatc.study2.inputs import draft
from aatc.study2.seal import digest, primary_proof
from aatc.study2.walk import walk_units

pytestmark = pytest.mark.unit


@pytest.fixture
def publisher():
    spec = importlib.util.spec_from_file_location(
        "a1a_human_release", "scripts/study2_release_a1a.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def diagnostic_bundle(years, weeks):
    folds = []
    for year in years:
        folds.append(
            dict(
                year=year,
                poisoning_passed=True,
                saved_input_reconstruction_passed=True,
                training=dict(
                    passed=True,
                    verdicts={"x": True, "normalizer_mean": True},
                    clean_sha256={"x": "same"},
                    poisoned_sha256={"x": "same"},
                ),
                timing=dict(
                    passed=True,
                    failures=[],
                    feature_columns=35,
                    feature_lookback=60,
                    decisions_checked=weeks // len(years),
                ),
                states=[
                    dict(
                        unit=f"{year}-{model}-{seed}",
                        passed=True,
                        failed_arrays=[],
                        production_state_sha256="equal",
                        poisoned_state_sha256="equal",
                    )
                    for model in ("mlp", "transformer")
                    for seed in range(5)
                ],
            )
        )
    return dict(
        diagnostics=dict(
            folds=folds,
            poisoning_passed=True,
            timing_passed=True,
            original_evidence_unchanged=True,
            gate_inputs={"transformer::CEQ-placebo-percentile": 100.0},
            attribution=dict(weeks=weeks, policies={"transformer": {}}),
        ),
        supplemental_timing=dict(
            passed=True,
            sleeve_failures=[],
            sleeve_decisions_checked=weeks,
            IRX=dict(
                passed=True, latest_quote_no_later_than_decision=True, decisions_checked=weeks
            ),
        ),
    )


@pytest.mark.parametrize("failure", ["state", "normalizer", "window", "coverage", "IRX"])
def test_release_requires_every_verdict_not_just_aggregate(publisher, failure):
    value = diagnostic_bundle([2013, 2014], 4)
    publisher.require_leak_checks(value, [2013, 2014], 4)
    broken = copy.deepcopy(value)
    fold = broken["diagnostics"]["folds"][0]
    if failure == "state":
        fold["states"][0]["poisoned_state_sha256"] = "different"
    elif failure == "normalizer":
        fold["training"]["verdicts"]["normalizer_mean"] = False
    elif failure == "window":
        fold["timing"]["failures"] = ["future quote"]
    elif failure == "coverage":
        fold["states"].pop()
    else:
        broken["supplemental_timing"]["IRX"]["passed"] = False
    with pytest.raises(ValueError):
        publisher.require_leak_checks(broken, [2013, 2014], 4)


def test_stitch_averages_allocations_and_retains_boundary_drift(publisher):
    config = load_protocol()
    q = np.broadcast_to(np.eye(4)[:3], (2, 3, 4))
    returns = np.array([[0.1, 0, 0, 0], [0, 0.1, 0, 0]])
    blocks = {}
    for name, a in {
        "diagnostic_static-0": [1 / 3] * 3,
        "linear-0": [1, 0, 0],
        "linear-1": [0, 1, 0],
    }.items():
        blocks[name] = [
            dict(
                allocations=np.array([a], dtype=float),
                sleeves=q[i : i + 1],
                returns=returns[i : i + 1],
                decision=np.array([i]),
                execution=np.array([i + 1]),
                exit=np.array([i + 2]),
                normalizer_mean=np.zeros(35),
                normalizer_std=np.ones(35),
            )
            for i in range(2)
        ]
    result = publisher.stitch_paths(blocks, ["linear"], [0, 1], config)
    np.testing.assert_array_equal(result["linear"]["allocations"], [[0.5, 0.5, 0], [0.5, 0.5, 0]])
    # End week 1: SPY=0.55/1.05=11/21, IEF=10/21. Rebalance turnover=1/21.
    expected = np.array([0.05, (1 - config.costs.kappa_bps_primary / 10000 / 21) * 1.05 - 1])
    np.testing.assert_allclose(result["linear"]["net"], expected, rtol=0, atol=1e-12)
    mean_seed_net = (result["linear-0"]["net"] + result["linear-1"]["net"]) / 2
    assert result["linear"]["net"][1] != mean_seed_net[1]
    blocks["linear-1"][0]["normalizer_mean"][0] = 1
    with pytest.raises(ValueError, match="inputs/dates differ"):
        publisher.stitch_paths(blocks, ["linear"], [0, 1], config)


def test_release_needs_explicit_authorization_before_any_write(publisher, tmp_path):
    publish_json(
        tmp_path / publisher.AUTHORIZATION,
        dict(actor="auto", decision="D-067 release decision", release_label=publisher.LABEL),
    )
    with pytest.raises(PermissionError):
        publisher.release(tmp_path)
    assert not (tmp_path / publisher.RELEASE).exists()
    assert not (tmp_path / publisher.RECEIPT).exists()


def test_full_synthetic_release_archives_raw_and_issues_bound_receipt(
    publisher, tmp_path, monkeypatch, synthetic_market
):
    config = load_protocol()
    config = config.model_copy(
        update={
            "walkforward": config.walkforward.model_copy(
                update={"first_test_year": 2011, "last_test_year": 2012}
            )
        }
    )
    spec = draft(Path.cwd())
    market = synthetic_market(64)
    start = market.calendar.searchsorted("2011-12-19")
    executions = (
        market.calendar[start + np.arange(5) * 5]
        .to_numpy()
        .astype("datetime64[ns]")
        .astype(np.int64)
    )
    source = tmp_path / "results/study2/runs/A1a"
    hashes = {}
    for unit in walk_units(spec, "A1a", [2011, 2012]):
        offset = (unit["year"] - 2011) * 2
        a = np.array([0.2 + 0.1 * unit["seed"], 0.6 - 0.1 * unit["seed"], 0.2])
        arrays = dict(
            allocations=np.tile(a, (2, 1)),
            sleeves=np.tile(np.eye(4)[:3], (2, 1, 1)),
            returns=np.full((2, 4), 0.001),
            normalizer_mean=np.zeros(35),
            normalizer_std=np.ones(35),
            decision=executions[offset : offset + 2] - 86400 * 10**9,
            execution=executions[offset : offset + 2],
            exit=executions[offset + 1 : offset + 3],
        )
        path = source / "units" / unit["id"]
        write_arrays(tmp_path, path / "arrays.npz", arrays, {})
        hashes[unit["id"]] = digest(path / "arrays.npz")
        publish_json(path / "complete.json", dict(unit=unit, arrays_sha256=hashes[unit["id"]]))
    bundle = diagnostic_bundle([2011, 2012], 4)
    publish_json(
        source / "BLOCKED.json",
        dict(
            passed=False,
            reason="hard stop 4; retain all outputs, do not continue or unseal",
            unit_hashes=hashes,
            suspicious=bundle["diagnostics"]["gate_inputs"],
        ),
    )
    publish_json(source / "FIRST_FOLD.json", dict(passed=True, year=2011, compared_units=21))
    publish_json(tmp_path / "docs/study2/freeze.json", {})
    cfg = tmp_path / "configs/study2/protocol.yaml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("execution:\n  variants: [A1a]\n", encoding="utf-8")
    bundle["original_protected_file_sha256"] = publisher.protected_inventory(tmp_path)
    publish_json(tmp_path / publisher.DIAGNOSTIC, bundle)
    diagnostic_hash = digest(tmp_path / publisher.DIAGNOSTIC)
    publish_json(
        tmp_path / publisher.AUTHORIZATION,
        dict(
            actor="human",
            decision="D-067 release decision",
            release_label=publisher.LABEL,
            diagnostic_sha256=diagnostic_hash,
            diagnostic_commit="synthetic",
        ),
    )
    frozen = dict(commit="synthetic", committed_at_utc="2000-01-01T00:00:00+00:00")
    monkeypatch.setattr(publisher, "DIAGNOSTIC_SHA256", diagnostic_hash)
    monkeypatch.setattr(publisher, "freeze_proof", lambda root: frozen)
    monkeypatch.setattr(publisher, "load_protocol", lambda: config)
    monkeypatch.setattr(publisher, "draft", lambda root: spec)
    monkeypatch.setattr(publisher, "load_primary", lambda root, until: market._frames)
    monkeypatch.setattr(publisher, "first_fold_barrier", lambda *args: None)
    monkeypatch.setattr(
        publisher.subprocess,
        "check_output",
        lambda *args, **kwargs: (tmp_path / publisher.DIAGNOSTIC).read_bytes(),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("evaluation/finalization must never run during release")

    for name in (
        "finish_walk",
        "bootstrap_pair",
        "placebo_null",
        "paired_estimands",
        "primary_receipt",
    ):
        monkeypatch.setattr(production, name, forbidden)
    before = publisher.protected_inventory(tmp_path)
    result = publisher.release(tmp_path)
    assert result["units"] == 42 and len(result["policies"]) == 26
    assert result["evaluation_status"] == "pending" and result["evaluation_computed"] is False
    assert result["checks"]["trained_states_checked"] == 20
    released = tmp_path / publisher.RELEASE
    assert (released / "archive/raw-metadata/BLOCKED.json").read_bytes() == (
        source / "BLOCKED.json"
    ).read_bytes()
    assert publisher.protected_inventory(tmp_path) == before
    assert not (source / "DONE.json").exists() and not (source / "stitched.npz").exists()
    receipt = primary_proof(tmp_path, frozen)
    assert receipt["release_label"] == publisher.LABEL and not receipt["evaluation_computed"]
    assert (tmp_path / publisher.RECEIPT).read_bytes() == (
        released / "primary_complete.json"
    ).read_bytes()
    check_c = json.loads((released / "check-c.json").read_text())
    assert check_c["release_label"] == publisher.LABEL
    assert check_c["attribution"]["label"] == publisher.LABEL
    assert check_c["recomputed"] is False
    saved = read_arrays(tmp_path, released / "stitched.npz", result["stitched_sha256"])
    assert "primary_CI" not in saved and "placebo_estimands" not in saved
    inventory = json.loads((released / "hashes.json").read_text())
    for name, expected in inventory["sha256"].items():
        assert digest(released / name) == expected
    with pytest.raises(FileExistsError):
        publisher.release(tmp_path)
    (released / "summary.json").write_bytes(b"tampered summary")
    with pytest.raises(PermissionError):
        primary_proof(tmp_path, frozen)
