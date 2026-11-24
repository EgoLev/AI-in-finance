"""Explicit human D-067 publication only: stitch saved paths, never fit or evaluate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aatc.config import IRX_DAYS_PER_YEAR, Protocol, load_protocol
from aatc.data.verify import align_irx
from aatc.data.view import MarketData
from aatc.study2.artifacts import publish, publish_json, write_arrays
from aatc.study2.inputs import BASE_ASSETS, draft, load_primary
from aatc.study2.production import arrays_for, first_fold_barrier
from aatc.study2.runner import records
from aatc.study2.seal import digest, freeze_proof, primary_proof
from aatc.study2.walk import replay_stitched, walk_units

LABEL = "hard stop 4 triggered; pre-registered leak checks passed; released under D-067"
DIAGNOSTIC_SHA256 = "a8426491109c8af12c962da9bd61c746b569742b842d294a9b3264e7ee2a70d7"
DIAGNOSTIC = "docs/study2/evidence/a1a-D067-diagnostics.json"
AUTHORIZATION = "docs/study2/evidence/a1a-D067-release-authorization.json"
RELEASE = "results/study2/releases/A1a-D067"
RECEIPT = "results/study2/primary_complete.json"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf-8"))


def protected_inventory(root: Path) -> dict[str, str]:
    """Hash raw run and sealed bytes opaquely, without decoding confirmation observations."""
    paths = list((root / "results/study2/runs/A1a").rglob("*"))
    paths += list((root / "data/study2/sealed_k").rglob("*"))
    paths += [root / "docs/study2/freeze.json", root / "configs/study2/protocol.yaml"]
    return {p.relative_to(root).as_posix(): digest(p) for p in paths if p.is_file()}


def require_leak_checks(bundle: dict[str, Any], years: list[int], weeks: int) -> None:
    """Require every saved state, training-array and timing verdict; no aggregate-only release."""
    d = bundle["diagnostics"]
    folds = d["folds"]
    if (
        not d["poisoning_passed"]
        or not d["timing_passed"]
        or not d["original_evidence_unchanged"]
        or [f["year"] for f in folds] != years
        or sum(f["timing"]["decisions_checked"] for f in folds) != weeks
    ):
        raise ValueError("D-067 all-fold leak checks failed or incomplete")
    for fold in folds:
        expected = {
            f"{fold['year']}-{model}-{seed}"
            for model in ("mlp", "transformer")
            for seed in range(5)
        }
        states, training, timing = fold["states"], fold["training"], fold["timing"]
        if (
            len(states) != len(expected)
            or {s["unit"] for s in states} != expected
            or not fold["poisoning_passed"]
            or not fold["saved_input_reconstruction_passed"]
            or not training["passed"]
            or not training["verdicts"]
            or not all(training["verdicts"].values())
            or training["clean_sha256"] != training["poisoned_sha256"]
            or not timing["passed"]
            or timing["failures"]
            or timing["feature_columns"] != 35
            or timing["feature_lookback"] != 60
        ):
            raise ValueError("D-067 individual fold/input verdict failed")
        if any(
            not s["passed"]
            or s["failed_arrays"]
            or s["production_state_sha256"] != s["poisoned_state_sha256"]
            for s in states
        ):
            raise ValueError("D-067 individual trained state failed")
    extra = bundle["supplemental_timing"]
    if (
        not extra["passed"]
        or extra["sleeve_failures"]
        or extra["sleeve_decisions_checked"] != weeks
        or not extra["IRX"]["passed"]
        or not extra["IRX"]["latest_quote_no_later_than_decision"]
        or extra["IRX"]["decisions_checked"] != weeks
        or d["attribution"]["weeks"] != weeks
        or set(d["attribution"]["policies"]) != {k.split("::")[0] for k in d["gate_inputs"]}
    ):
        raise ValueError("D-067 supplemental timing/attribution incomplete")


def stitch_paths(
    blocks: dict[str, list[dict[str, Any]]], models: list[str], seeds: list[int], config: Protocol
) -> dict[str, dict[str, Any]]:
    """Reuse saved decision targets, averaging seed allocations before continuous simulation."""
    for group in blocks.values():
        group.sort(key=lambda b: b["execution"][0])
    template = blocks["diagnostic_static-0"]
    for group in blocks.values():
        for shared, candidate in zip(template, group, strict=True):
            for key in (
                "decision",
                "execution",
                "exit",
                "sleeves",
                "returns",
                "normalizer_mean",
                "normalizer_std",
            ):
                a, b = shared[key], candidate[key]
                if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                    raise ValueError("fold inputs/dates differ across saved models/seeds")
    paths = {name: replay_stitched(group, config) for name, group in blocks.items()}
    anchor = [{**b, "allocations": np.full_like(b["allocations"], 1 / 3)} for b in template]
    paths["anchor"] = replay_stitched(anchor, config)
    for name in models:
        ensemble = [
            {
                **shared,
                "allocations": np.mean(
                    [blocks[f"{name}-{s}"][i]["allocations"] for s in seeds], axis=0
                ),
            }
            for i, shared in enumerate(template)
        ]
        paths[name] = replay_stitched(ensemble, config)
    return paths


def completion_receipt(
    frozen: dict[str, Any], summary: Path, root: Path, published_at: str
) -> dict[str, Any]:
    """Issue a real released-path completion proof, explicitly excluding statistical evaluation."""
    return dict(
        status="complete",
        variants={"A1a": "complete"},
        freeze_commit=frozen["commit"],
        completed_at_utc=published_at,
        artifact=summary.relative_to(root).as_posix(),
        artifact_sha256=digest(summary),
        release_label=LABEL,
        human_decision="D-067 release decision [human, 2026-11-23]",
        frozen_suspicious_gate_passed=False,
        evaluation_computed=False,
        evaluation_status="pending",
    )


def release(root: Path) -> dict[str, Any]:
    """Append a human-authorized release; every raw/confirmation file remains unchanged."""
    if (root / RELEASE).exists() or (root / RECEIPT).exists():
        raise FileExistsError("release/receipt already exists; never overwrite or repeat")
    if (root / "data/study2/unseal.json").exists() or (root / "results/study2/runs/K").exists():
        raise ValueError("this release requires K to remain sealed and unstarted")
    authorization = read_json(root / AUTHORIZATION)
    if (
        authorization["actor"] != "human"
        or authorization["decision"] != "D-067 release decision"
        or authorization["release_label"] != LABEL
        or authorization["diagnostic_sha256"] != DIAGNOSTIC_SHA256
        or digest(root / DIAGNOSTIC) != DIAGNOSTIC_SHA256
    ):
        raise PermissionError("explicit human release and exact reviewed diagnostic required")
    committed = subprocess.check_output(
        ["git", "show", f"{authorization['diagnostic_commit']}:{DIAGNOSTIC}"], cwd=root
    )
    if hashlib.sha256(committed).hexdigest() != DIAGNOSTIC_SHA256:
        raise ValueError("diagnostic evidence is not the reviewed committed version")
    frozen = freeze_proof(root)
    bundle = read_json(root / DIAGNOSTIC)
    before = protected_inventory(root)
    if before != bundle["original_protected_file_sha256"]:
        raise ValueError("original raw/sealed evidence changed since diagnosis")
    config, spec = load_protocol(), draft(root)
    years = list(range(config.walkforward.first_test_year, config.walkforward.last_test_year + 1))
    folder = root / "results/study2/runs/A1a"
    rows = records(folder)
    planned = {u["id"]: u for u in walk_units(spec, "A1a", years)}
    actual = {r["unit"]["id"]: r["unit"] for r in rows}
    if len(rows) != len(planned) or actual != planned:
        raise ValueError("full frozen fold/model/seed coverage required")
    blocked = read_json(folder / "BLOCKED.json")
    if (
        blocked.get("passed") is not False
        or blocked.get("reason") != "hard stop 4; retain all outputs, do not continue or unseal"
        or blocked["unit_hashes"] != {r["unit"]["id"]: r["arrays_sha256"] for r in rows}
        or blocked["suspicious"] != bundle["diagnostics"]["gate_inputs"]
    ):
        raise ValueError("human release applies only to this exact recorded hard stop 4")
    if not (folder / "FIRST_FOLD.json").exists():
        raise ValueError("original first-fold comparison record required, never write to raw run")
    first_fold_barrier(root, "A1a", rows)
    blocks: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        key = f"{row['unit']['model']}-{row['unit']['seed']}"
        blocks.setdefault(key, []).append(arrays_for(root, "A1a", row))
    weeks = sum(len(b["decision"]) for b in blocks["diagnostic_static-0"])
    require_leak_checks(bundle, years, weeks)
    paths = stitch_paths(blocks, spec["runtime"]["models"], spec["execution"]["seeds"], config)
    template = blocks["diagnostic_static-0"]
    decisions = np.concatenate([b["decision"] for b in template]).astype("datetime64[ns]")
    execution = paths["anchor"]["execution"].astype("datetime64[ns]")
    exits = paths["anchor"]["exit"].astype("datetime64[ns]")
    frames = load_primary(root, pd.Timestamp(spec["data"]["cutoff"]))
    market = MarketData({t: frames[t] for t in (*BASE_ASSETS, "^IRX")})
    rates = align_irx(market, config).reindex(pd.DatetimeIndex(decisions)).to_numpy()
    days = (exits - execution) / np.timedelta64(1, "D")
    rf = (1 + rates / 100) ** (days / IRX_DAYS_PER_YEAR) - 1
    arrays = dict(rf=rf, decision=decisions, execution=execution, exit=exits)
    arrays.update(
        {
            k + "::" + f: p[f]
            for k, p in paths.items()
            for f in ("net", "allocations", "sleeves", "returns")
        }
    )
    staging = root / "results/study2/staging" / ("D067-release-" + uuid.uuid4().hex)
    published_at = datetime.now(UTC).isoformat()
    write_arrays(
        root,
        staging / "stitched.npz",
        arrays,
        dict(
            variant="A1a",
            frozen_commit=frozen["commit"],
            release_label=LABEL,
            evaluation_computed=False,
        ),
    )
    for path in folder.rglob("*"):
        if path.is_file() and "units" not in path.relative_to(folder).parts:
            publish(staging / "archive/raw-metadata" / path.relative_to(folder), path.read_bytes())
    publish(staging / "archive/D067-diagnostics.json", (root / DIAGNOSTIC).read_bytes())
    publish(staging / "authorization.json", (root / AUTHORIZATION).read_bytes())
    publish_json(
        staging / "check-c.json",
        dict(
            release_label=LABEL,
            source_diagnostic_sha256=DIAGNOSTIC_SHA256,
            recomputed=False,
            attribution={**bundle["diagnostics"]["attribution"], "label": LABEL},
        ),
    )
    publish_json(staging / "raw-inventory.json", before)
    if before != protected_inventory(root):
        raise ValueError("original evidence changed during publication; no completion receipt")
    summary = dict(
        status="released",
        variant="A1a",
        release_label=LABEL,
        frozen_suspicious_gate_passed=False,
        human_release_authorized=True,
        evaluation_computed=False,
        evaluation_status="pending",
        published_at_utc=published_at,
        freeze_commit=frozen["commit"],
        units=len(rows),
        folds=years,
        weeks=weeks,
        policies=sorted(paths),
        stitched_sha256=digest(staging / "stitched.npz"),
        unit_hashes=blocked["unit_hashes"],
        original_evidence_unchanged=True,
        raw_run="results/study2/runs/A1a",
        raw_run_archived_in_place=True,
        blocked_sha256=digest(folder / "BLOCKED.json"),
        diagnostic_sha256=DIAGNOSTIC_SHA256,
        authorization_sha256=digest(root / AUTHORIZATION),
        checks=dict(
            future_poisoning_passed=True,
            causal_timing_passed=True,
            trained_states_checked=sum(len(f["states"]) for f in bundle["diagnostics"]["folds"]),
            input_decisions_checked=weeks,
            first_fold_compared_units=read_json(folder / "FIRST_FOLD.json")["compared_units"],
        ),
        source_script_sha256=digest(Path(__file__)),
        omitted_until_evaluation=[
            "primary estimates",
            "primary_CI",
            "placebo_estimands",
            "secondary contrasts",
            "Holm",
            "performance tables",
        ],
    )
    publish_json(staging / "summary.json", summary)
    # Build the receipt against the final public path, before exposing it at its canonical path.
    target = root / RELEASE
    target.parent.mkdir(parents=True, exist_ok=True)
    os.rename(staging, target)
    receipt = completion_receipt(frozen, target / "summary.json", root, published_at)
    publish_json(target / "primary_complete.json", receipt)
    inventory = {
        p.relative_to(target).as_posix(): digest(p) for p in target.rglob("*") if p.is_file()
    }
    publish_json(target / "hashes.json", dict(release_label=LABEL, sha256=inventory))
    publish(root / RECEIPT, (target / "primary_complete.json").read_bytes())
    primary_proof(root, frozen)  # Schema/hash validation only; never opens confirmation data.
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish-human-release", action="store_true", required=True)
    parser.parse_args()
    summary = release(Path.cwd())
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "release_label",
                    "units",
                    "weeks",
                    "policies",
                    "evaluation_status",
                    "stitched_sha256",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
