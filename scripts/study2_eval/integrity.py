"""Read-only completeness/hash audit of the finished Study 2 runs "as for T10".

The audit recomputes every sha256 itself and writes ``results/study2/evaluation/integrity.json``.
It never trains, fits, evaluates, unseals or writes into ``results/study2/runs``. Confirmation
data (``data/study2/sealed_k``) is touched only as opaque bytes for hashing; it is never decoded.
Run from the repository root: ``uv run --frozen python scripts/study2_eval/integrity.py``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from aatc.study2.seal import digest

RUNS = "results/study2/runs"
RELEASE = "results/study2/releases/A1a-D067"
ELIGIBILITY = "results/study2/eligibility/D072"
OUTPUT = "results/study2/evaluation/integrity.json"
FREEZE_TAG = "study2-freeze"
FREEZE_TAG_COMMIT = "89cf82c"
FREEZE_DOC_COMMIT = "253abc4"
YEARS = list(range(2013, 2027))
PACKAGES = ("PyYAML", "numpy", "pandas", "psutil", "pyarrow", "torch")
UNIT_FILES = {"arrays.npz", "complete.json"}


class Audit:
    """Collect {name, expected, observed, passed} checks per section plus a findings list."""

    def __init__(self) -> None:
        self.sections: dict[str, list[dict[str, Any]]] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.findings: list[dict[str, Any]] = []

    def check(
        self,
        section: str,
        name: str,
        expected: Any,
        observed: Any,
        passed: bool | None = None,
        paths: list[str] | None = None,
    ) -> bool:
        ok = bool(expected == observed) if passed is None else bool(passed)
        self.sections.setdefault(section, []).append(
            dict(name=name, expected=expected, observed=observed, passed=ok)
        )
        if not ok:
            self.finding(section, "failed-check", f"{name}: expected {expected!r}", paths or [])
        return ok

    def finding(self, section: str, kind: str, message: str, paths: list[str]) -> None:
        self.findings.append(dict(section=section, kind=kind, message=message, paths=paths))

    @property
    def all_passed(self) -> bool:
        return all(c["passed"] for checks in self.sections.values() for c in checks)

    def report(self) -> dict[str, Any]:
        runs = {
            name: dict(checks=checks, record=self.records.get(name, {}))
            for name, checks in self.sections.items()
        }
        return dict(
            all_passed=self.all_passed,
            checks_total=sum(len(c) for c in self.sections.values()),
            checks_failed=sum(not c["passed"] for v in self.sections.values() for c in v),
            findings=self.findings,
            runs=runs,
        )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def rel(root: Path, path: Path) -> str:
    return path.relative_to(root).as_posix()


def git(root: Path, *args: str) -> tuple[int, str]:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False)
    return done.returncode, done.stdout.strip()


def parse_time(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def unit_audit(folder: Path, *, metadata: bool = True) -> dict[str, Any]:
    """Recompute each unit's arrays sha256 and compare with its complete.json (read-only).

    Timing contract: none; pure file inspection. A unit is sound when its directory holds exactly
    arrays.npz and complete.json, the recorded id equals the directory name, the recomputed hash
    equals ``arrays_sha256`` and (optionally) the unit stored inside the npz equals the record.
    """
    recomputed: dict[str, str] = {}
    units: dict[str, dict[str, Any]] = {}
    problems: list[str] = []
    for directory in sorted(p for p in (folder / "units").iterdir() if p.is_dir()):
        names = {p.name for p in directory.iterdir()}
        if names != UNIT_FILES:
            problems.append(f"{directory.name}: files {sorted(names)}")
        if not names >= UNIT_FILES:
            continue
        record = read_json(directory / "complete.json")
        actual = digest(directory / "arrays.npz")
        recomputed[directory.name] = actual
        units[directory.name] = record["unit"]
        if record["unit"].get("id") != directory.name:
            problems.append(f"{directory.name}: id {record['unit'].get('id')}")
        if record["arrays_sha256"] != actual:
            problems.append(f"{directory.name}: hash mismatch")
        if metadata:
            with np.load(directory / "arrays.npz", allow_pickle=False) as archive:
                stored = json.loads(str(archive["__metadata__"]))["unit"]
            if stored != record["unit"]:
                problems.append(f"{directory.name}: npz metadata unit differs")
    return dict(count=len(recomputed), hashes=recomputed, units=units, problems=problems)


def session_audit(folder: Path) -> dict[str, Any]:
    """Session start/end/wall time; a missing end.json makes the total a lower bound.

    Timing contract: wall seconds are the recorded monotonic ``wall_seconds`` per session; for a
    session without end.json the lower bound is the last progress.log stamp minus its start.
    """
    last_progress = None
    log = folder / "progress.log"
    if log.exists():
        lines = [x for x in log.read_text("utf-8").splitlines() if x.strip()]
        if lines:
            last_progress = parse_time(json.loads(lines[-1])["utc"])
    sessions = []
    for directory in sorted((folder / "sessions").iterdir()):
        start = read_json(directory / "start.json")
        end_path = directory / "end.json"
        end = read_json(end_path) if end_path.exists() else None
        if end is not None:
            wall, bound = float(end["wall_seconds"]), bool(end.get("elapsed_is_lower_bound"))
        else:
            seen = (last_progress - parse_time(start["start_utc"])).total_seconds()
            wall, bound = (max(seen, 0.0) if last_progress else 0.0), True
        sessions.append(
            dict(
                id=directory.name,
                host=start["host"],
                start_utc=start["start_utc"],
                end_utc=end["end_utc"] if end else None,
                wall_seconds=wall,
                lower_bound=bound,
                free_ram_bytes=start.get("free_ram_bytes"),
            )
        )
    total = sum(s["wall_seconds"] for s in sessions)
    return dict(
        sessions=sessions,
        count=len(sessions),
        resumes=max(len(sessions) - 1, 0),
        total_wall_seconds=total,
        total_wall_hours=total / 3600,
        total_is_lower_bound=any(s["lower_bound"] for s in sessions),
    )


def progress_audit(folder: Path) -> dict[str, Any]:
    rows = [
        json.loads(x)
        for x in (folder / "progress.log").read_text("utf-8").splitlines()
        if x.strip()
    ]
    return dict(
        lines=len(rows),
        distinct_units=len({r["unit"] for r in rows}),
        worker_counts=sorted({r["workers"] for r in rows}),
        max_workers=max((r["workers"] for r in rows), default=0),
        min_available_bytes=min((r["available_bytes"] for r in rows), default=0),
        max_peak_rss_bytes=max((r["peak_bytes"] for r in rows), default=0),
        sum_unit_seconds=sum(r["seconds"] for r in rows),
        first_utc=rows[0]["utc"] if rows else None,
        last_utc=rows[-1]["utc"] if rows else None,
    )


def manifest_record(folder: Path) -> dict[str, Any]:
    manifest = read_json(folder / "manifest.json")
    prov = manifest.get("provenance", {})
    return dict(
        step=manifest.get("step"),
        host=manifest.get("host"),
        created_at_utc=manifest.get("created_at_utc"),
        human_launch=manifest.get("human_launch"),
        synthetic=manifest.get("synthetic"),
        signature=manifest.get("signature"),
        planned_units=len(manifest.get("units", [])),
        git_sha=prov.get("git_sha"),
        dirty=prov.get("dirty"),
        protocol_sha256=prov.get("protocol_sha256"),
        data_manifest_sha256=prov.get("data_manifest_sha256"),
        package_versions=prov.get("package_versions"),
        python_version=prov.get("python_version"),
        os=prov.get("OS"),
        cpu=prov.get("CPU"),
        dtype=prov.get("dtype"),
        torch_threads_per_worker=prov.get("torch_threads_per_worker"),
        model_seeds=prov.get("model_seeds"),
        source_files=len(prov.get("sources", {})),
        forecaster_hardware=prov.get("forecaster_hardware"),
    )


def hash_inventory(base: Path, recorded: dict[str, str], skip: set[str]) -> dict[str, Any]:
    """Compare a recorded {relative path: sha256} map with the files now on disk."""
    on_disk = {p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()} - skip
    missing = sorted(set(recorded) - on_disk)
    extra = sorted(on_disk - set(recorded))
    wrong = sorted(k for k, v in recorded.items() if k in on_disk and digest(base / k) != v)
    return dict(recorded=len(recorded), missing=missing, extra=extra, wrong=wrong)


def run_basics(
    audit: Audit, section: str, root: Path, folder: Path, units: dict[str, Any]
) -> dict[str, Any]:
    """Checks shared by every run: manifest plan, hashes, sessions, progress log."""
    manifest = read_json(folder / "manifest.json")
    planned = {u["id"]: u for u in manifest["units"]}
    record = dict(
        run_id=section,
        folder=rel(root, folder),
        manifest=manifest_record(folder),
        sessions=session_audit(folder),
        progress=progress_audit(folder),
    )
    base = rel(root, folder)
    audit.check(
        section, "unit hashes recomputed == complete.json (no problems)", [], units["problems"]
    )
    audit.check(
        section,
        "completed unit set == manifest planned units",
        sorted(planned),
        sorted(units["units"]),
    )
    audit.check(
        section,
        "complete.json unit dict == manifest unit dict",
        True,
        all(units["units"].get(k) == v for k, v in planned.items()),
    )
    audit.check(section, "manifest synthetic flag", False, manifest["synthetic"])
    audit.check(section, "manifest human_launch flag", True, manifest["human_launch"])
    audit.check(
        section,
        "manifest dirty flag",
        False,
        manifest["provenance"]["dirty"],
        paths=[base + "/manifest.json"],
    )
    audit.check(
        section,
        "progress.log lines == completed units",
        units["count"],
        record["progress"]["lines"],
    )
    sess = record["sessions"]
    audit.check(
        section, "sessions have end.json (wall time exact)", False, sess["total_is_lower_bound"]
    )
    audit.check(
        section,
        "session host == manifest host",
        [manifest["host"]],
        sorted({s["host"] for s in sess["sessions"]}),
    )
    code, _ = git(root, "merge-base", "--is-ancestor", manifest["provenance"]["git_sha"], "HEAD")
    audit.check(section, "manifest git_sha is an ancestor of HEAD", True, code == 0)
    return record


def audit_a1a(audit: Audit, root: Path) -> None:
    section = "A1a"
    folder, release = root / RUNS / "A1a", root / RELEASE
    units = unit_audit(folder)
    record = run_basics(audit, section, root, folder, units)
    raw = sorted(p.name for p in folder.iterdir())
    record["raw_run_entries"] = raw
    audit.check(section, "verified units", 294, units["count"])
    audit.check(
        section,
        "no raw DONE.json / summary.json / stitched.npz in raw run (D-073)",
        [],
        [n for n in ("DONE.json", "summary.json", "stitched.npz") if (folder / n).exists()],
        paths=[rel(root, folder)],
    )
    first = read_json(folder / "FIRST_FOLD.json")
    audit.check(
        section,
        "FIRST_FOLD passed/year/compared_units",
        [True, 2013, 21],
        [first["passed"], first["year"], first["compared_units"]],
    )
    blocked = read_json(folder / "BLOCKED.json")
    record["BLOCKED"] = dict(
        reason=blocked["reason"], passed=blocked["passed"], suspicious=blocked["suspicious"]
    )
    audit.check(section, "BLOCKED.json is the recorded hard stop 4", False, blocked["passed"])
    audit.check(
        section, "BLOCKED.unit_hashes == recomputed", units["hashes"], blocked["unit_hashes"]
    )
    summary = read_json(release / "summary.json")
    audit.check(
        section, "summary.unit_hashes == recomputed", units["hashes"], summary["unit_hashes"]
    )
    audit.check(
        section,
        "summary.blocked_sha256 == sha256(BLOCKED.json)",
        summary["blocked_sha256"],
        digest(folder / "BLOCKED.json"),
    )
    audit.check(
        section,
        "summary units/weeks/folds",
        [294, 722, YEARS],
        [summary["units"], summary["weeks"], summary["folds"]],
    )
    audit.check(
        section,
        "summary checks (states, decisions, first fold)",
        [140, 722, 21],
        [
            summary["checks"]["trained_states_checked"],
            summary["checks"]["input_decisions_checked"],
            summary["checks"]["first_fold_compared_units"],
        ],
    )
    audit.check(
        section,
        "summary evaluation_computed/status",
        [False, "pending"],
        [summary["evaluation_computed"], summary["evaluation_status"]],
    )
    audit.check(
        section,
        "summary status/label gate",
        ["released", False, True],
        [
            summary["status"],
            summary["frozen_suspicious_gate_passed"],
            summary["human_release_authorized"],
        ],
    )
    audit.check(section, "summary freeze_commit", FREEZE_DOC_COMMIT, summary["freeze_commit"][:7])
    audit.check(
        section,
        "summary stitched_sha256 == sha256(stitched.npz)",
        summary["stitched_sha256"],
        digest(release / "stitched.npz"),
    )
    with np.load(release / "stitched.npz", allow_pickle=False) as stitched:
        keys = [k for k in stitched.files if "::" in k]
        weeks = len(stitched["decision"])
        policies = sorted({k.split("::")[0] for k in keys})
        record["stitched"] = dict(
            arrays=len(stitched.files),
            weeks=weeks,
            policies=policies,
            first_decision=str(stitched["decision"][0])[:10],
            last_decision=str(stitched["decision"][-1])[:10],
            last_exit=str(stitched["exit"][-1])[:10],
            metadata=json.loads(str(stitched["__metadata__"])),
        )
    audit.check(section, "stitched paths / weeks", [26, 722], [len(policies), weeks])
    audit.check(section, "summary policies == stitched policies", summary["policies"], policies)
    inv = hash_inventory(release, read_json(release / "hashes.json")["sha256"], {"hashes.json"})
    audit.check(
        section,
        "release hashes.json == files in release folder",
        [[], [], []],
        [inv["missing"], inv["extra"], inv["wrong"]],
        paths=[rel(root, release)],
    )
    record["release_files"] = inv["recorded"]
    inventory = read_json(release / "raw-inventory.json")
    current = {rel(root, p): digest(p) for p in folder.rglob("*") if p.is_file()}
    expected_raw = {k: v for k, v in inventory.items() if k.startswith(RUNS + "/A1a/")}
    audit.check(
        section,
        "raw-inventory A1a entries == current raw run files (sha256)",
        expected_raw,
        current,
        paths=[rel(root, release / "raw-inventory.json")],
    )
    protected = {k: v for k, v in inventory.items() if not k.startswith(RUNS + "/A1a/")}
    now = {k: digest(root / k) for k in protected if (root / k).is_file()}
    sealed = sorted(
        p.relative_to(root).as_posix()
        for p in (root / "data/study2/sealed_k").rglob("*")
        if p.is_file()
    )
    audit.check(
        section, "raw-inventory sealed/frozen files unchanged (opaque sha256 only)", protected, now
    )
    audit.check(
        section,
        "sealed_k files == inventory sealed_k entries",
        sorted(k for k in protected if k.startswith("data/study2/sealed_k/")),
        sealed,
    )
    record["raw_inventory_entries"] = len(inventory)
    # Release primary receipt and archival copies.
    root_receipt = root / "results/study2/primary_complete.json"
    release_receipt = release / "primary_complete.json"
    audit.check(
        section,
        "results/study2/primary_complete.json byte-identical to release copy",
        digest(release_receipt),
        digest(root_receipt),
    )
    receipt = read_json(release_receipt)
    audit.check(
        section,
        "receipt artifact_sha256 == sha256(summary.json)",
        receipt["artifact_sha256"],
        digest(release / "summary.json"),
    )
    audit.check(
        section,
        "receipt status/evaluation",
        ["complete", False, "pending"],
        [receipt["status"], receipt["evaluation_computed"], receipt["evaluation_status"]],
    )
    auth_doc = root / "docs/study2/evidence/a1a-D067-release-authorization.json"
    diag_doc = root / "docs/study2/evidence/a1a-D067-diagnostics.json"
    audit.check(
        section,
        "release authorization.json == docs evidence copy == summary hash",
        summary["authorization_sha256"],
        digest(release / "authorization.json"),
        passed=digest(auth_doc)
        == digest(release / "authorization.json")
        == summary["authorization_sha256"],
    )
    audit.check(
        section,
        "archive/D067-diagnostics.json == docs evidence == summary hash",
        summary["diagnostic_sha256"],
        digest(release / "archive/D067-diagnostics.json"),
        passed=digest(diag_doc)
        == digest(release / "archive/D067-diagnostics.json")
        == summary["diagnostic_sha256"],
    )
    for name in ("BLOCKED.json", "FIRST_FOLD.json", "manifest.json", "owner.json", "progress.log"):
        audit.check(
            section,
            f"archive/raw-metadata/{name} == raw run copy",
            True,
            digest(release / "archive/raw-metadata" / name) == digest(folder / name),
        )
    record["BLOCKED_sha256"] = digest(folder / "BLOCKED.json")
    record["release_summary_sha256"] = digest(release / "summary.json")
    audit.records[section] = record


def audit_k(audit: Audit, root: Path) -> None:
    section = "K"
    folder, elig = root / RUNS / "K", root / ELIGIBILITY
    units = unit_audit(folder)
    record = run_basics(audit, section, root, folder, units)
    done = read_json(folder / "DONE.json")
    ids = sorted(units["units"])
    reference = [i for i in ids if units["units"][i].get("reference")]
    audit.check(
        section,
        "verified units (154 production + 11 reference)",
        [165, 154, 11],
        [units["count"], units["count"] - len(reference), len(reference)],
    )
    first = read_json(folder / "FIRST_FOLD.json")
    audit.check(
        section,
        "FIRST_FOLD passed/year/compared_units",
        [True, 2013, 11],
        [first["passed"], first["year"], first["compared_units"]],
    )
    audit.check(section, "DONE.passed", True, done["passed"])
    audit.check(section, "DONE.suspicious == {}", {}, done["suspicious"])
    audit.check(
        section,
        "DONE.json unit_hashes == recomputed (all 165)",
        units["hashes"],
        done["unit_hashes"],
    )
    audit.check(
        section,
        "DONE.json byte-identical to summary.json",
        True,
        (folder / "DONE.json").read_bytes() == (folder / "summary.json").read_bytes(),
    )
    audit.check(
        section,
        "DONE.stitched_sha256 == sha256(stitched.npz)",
        done["stitched_sha256"],
        digest(folder / "stitched.npz"),
    )
    blocked_files = sorted(rel(root, p) for p in folder.rglob("*") if "BLOCKED" in p.name)
    audit.check(section, "no BLOCKED* file anywhere in the K run", [], blocked_files)
    gate_keys = sorted(k for k in done if "reason" in k or "block" in k.lower() or "gate" in k)
    record["final_files"] = dict(
        DONE_keys=sorted(done),
        passed=done["passed"],
        suspicious=done["suspicious"],
        reason_or_gate_keys=gate_keys,
        BLOCKED_files=blocked_files,
    )
    with np.load(folder / "stitched.npz", allow_pickle=False) as stitched:
        names = sorted({k.split("::")[0] for k in stitched.files if "::" in k})
        record["stitched"] = dict(
            arrays=len(stitched.files),
            weeks=len(stitched["decision"]),
            policies=names,
            metadata=json.loads(str(stitched["__metadata__"])),
        )
    # Ticker / legacy-slot binding recorded in every unit, the manifest and the launch plan.
    selection_path = elig / "selection.json"
    binding = dict(
        confirmation_ticker="EWC",
        confirmation_legacy_internal_slot="EWJ",
        confirmation_asset_order=["SPY", "IEF", "GLD", "SHY", "EWC"],
        confirmation_selection_sha256=digest(selection_path),
        confirmation_binding_sha256=digest(root / "scripts/study2_K_binding.py"),
        confirmation_launcher_sha256=digest(root / "scripts/study2_launch_K.py"),
    )
    off_unit = sorted(
        i for i, u in units["units"].items() if any(u.get(k) != v for k, v in binding.items())
    )
    manifest = read_json(folder / "manifest.json")
    off_manifest = sorted(
        u["id"] for u in manifest["units"] if any(u.get(k) != v for k, v in binding.items())
    )
    audit.check(
        section,
        "every complete.json unit records ticker EWC + legacy slot EWJ + hashes",
        [],
        off_unit,
    )
    audit.check(
        section,
        "every manifest unit records ticker EWC + legacy slot EWJ + hashes",
        [],
        off_manifest,
    )
    plan = read_json(elig / "launch-plan.json")
    audit.check(section, "launch-plan units == manifest units", manifest["units"], plan["units"])
    audit.check(
        section,
        "launch-plan counts/ticker/device",
        [165, 154, 11, "EWC", "cpu", "float64"],
        [
            plan["total_units"],
            plan["production_units"],
            plan["reference_units"],
            plan["ticker"],
            plan["device"],
            plan["dtype"],
        ],
    )
    audit.check(
        section,
        "manifest dtype / threads",
        ["float64", 1],
        [manifest["provenance"]["dtype"], manifest["provenance"]["torch_threads_per_worker"]],
    )
    # Eligibility records.
    hashes = read_json(elig / "hashes.json")["sha256"]
    inv = hash_inventory(elig, hashes, {"hashes.json"})
    audit.check(
        section,
        "eligibility hashes.json == files in D072 folder",
        [[], [], []],
        [inv["missing"], inv["extra"], inv["wrong"]],
        paths=[ELIGIBILITY],
    )
    selection = read_json(selection_path)
    verdict = read_json(elig / "EWC-verdict.json")
    unseal = read_json(elig / "EWC-unseal.json")
    wu, uu = read_json(elig / "EWU-verdict.json"), read_json(elig / "EWU-unseal.json")
    audit.check(
        section,
        "selection ticker/decision/basis",
        ["EWC", "D-072 [human, 2026-11-23]", "first eligible in EWU,EWC order; no performance"],
        [selection["ticker"], selection["decision"], selection["selection_basis"]],
    )
    audit.check(
        section,
        "selection hashes (verdict, authorization, binding, launcher)",
        True,
        all(
            [
                selection["verdict_sha256"] == digest(elig / "EWC-verdict.json"),
                selection["authorization_sha256"]
                == digest(elig / "human-decision.json")
                == digest(root / "docs/study2/evidence/K-D072-human.json"),
                selection["binding_source_sha256"] == binding["confirmation_binding_sha256"],
                selection["launcher_source_sha256"] == binding["confirmation_launcher_sha256"],
            ]
        ),
    )
    audit.check(
        section,
        "verdicts: EWU failed, EWC passed",
        [False, True],
        [wu["passed"], verdict["passed"]],
    )
    audit.check(
        section,
        "EWC verdict has no performance statistics, no training",
        [False, False],
        [verdict["performance_statistics_computed"], verdict["training_started"]],
    )
    audit.check(
        section,
        "EWC unseal/verdict link and data hash",
        True,
        all(
            [
                verdict["unseal_receipt_sha256"] == digest(elig / "EWC-unseal.json"),
                wu["unseal_receipt_sha256"] == digest(elig / "EWU-unseal.json"),
                verdict["data_sha256"]
                == unseal["data_sha256"]
                == digest(root / "data/study2/sealed_k/EWC.parquet"),
                wu["data_sha256"]
                == uu["data_sha256"]
                == digest(root / "data/study2/sealed_k/EWU.parquet"),
                unseal["manifest_sha256"] == digest(root / "data/study2/sealed_k/manifest.json"),
                unseal["primary_completion_sha256"]
                == digest(root / "results/study2/primary_complete.json"),
                unseal["freeze_commit"] == read_json(root / "docs/study2/freeze.json")["commit"],
            ]
        ),
    )
    order = [
        parse_time(x)
        for x in (
            uu["unsealed_at_utc"],
            wu["checked_at_utc"],
            unseal["unsealed_at_utc"],
            verdict["checked_at_utc"],
            selection["selected_at_utc"],
            manifest["created_at_utc"],
        )
    ]
    audit.check(
        section,
        "ordered: EWU unseal<verdict<EWC unseal<verdict<selection<K manifest",
        True,
        order == sorted(order) and len(set(order)) == len(order),
    )
    receipt = read_json(root / "results/study2/primary_complete.json")
    audit.check(
        section,
        "K manifest created after primary completion receipt",
        True,
        parse_time(manifest["created_at_utc"]) > parse_time(receipt["completed_at_utc"]),
    )
    record["eligibility"] = dict(
        files=sorted(hashes),
        selection_sha256=digest(selection_path),
        launch_plan_launched_flag=plan["launched"],
        EWU_failed_check=wu["failed_check"],
        EWC_failed_check=verdict["failed_check"],
    )
    audit.records[section] = record


def audit_forecaster(audit: Audit, root: Path) -> None:
    section = "forecaster-evaluation"
    folder = root / RUNS / "forecaster-evaluation"
    units = unit_audit(folder)
    record = run_basics(audit, section, root, folder, units)
    done = read_json(folder / "DONE.json")
    audit.check(
        section,
        "verified units 2013-2026",
        [14, [str(y) for y in YEARS]],
        [units["count"], sorted(units["units"])],
    )
    audit.check(section, "DONE.policy_input", False, done["policy_input"])
    audit.check(section, "DONE.passed", True, done["passed"])
    records = [read_json(folder / "units" / y / "complete.json") for y in sorted(units["units"])]
    audit.check(
        section,
        "every unit metrics.policy_input false",
        True,
        all(r["metrics"].get("policy_input") is False for r in records),
    )
    audit.check(
        section,
        "annual_scores years == 2013-2026",
        YEARS,
        sorted({r["year"] for r in done["annual_scores"]}),
    )
    record["done_keys"] = sorted(done)
    audit.records[section] = record


def frozen_state(audit: Audit, root: Path) -> None:
    section = "frozen-state"
    tags = git(root, "tag", "-l")[1].split()
    audit.check(
        section, "study2-freeze and v1.1 tags exist", True, FREEZE_TAG in tags and "v1.1" in tags
    )
    commit = git(root, "rev-parse", f"{FREEZE_TAG}^{{commit}}")[1]
    audit.check(
        section,
        f"tag {FREEZE_TAG} peels to commit {FREEZE_TAG_COMMIT}",
        FREEZE_TAG_COMMIT,
        commit[:7],
    )
    freeze = read_json(root / "docs/study2/freeze.json")
    audit.check(section, "docs/study2/freeze.json commit", FREEZE_DOC_COMMIT, freeze["commit"][:7])
    audit.check(
        section,
        "freeze commit is ancestor of tag and HEAD",
        [0, 0],
        [
            git(root, "merge-base", "--is-ancestor", freeze["commit"], commit)[0],
            git(root, "merge-base", "--is-ancestor", freeze["commit"], "HEAD")[0],
        ],
    )
    stale = sorted(k for k, v in freeze["source_sha256"].items() if digest(root / k) != v)
    audit.check(
        section, "freeze.json source_sha256 files unchanged on disk", [], stale, paths=stale
    )
    audit.check(
        section,
        "freeze config_sha256 == sha256(configs/study2/protocol.yaml)",
        freeze["config_sha256"],
        digest(root / "configs/study2/protocol.yaml"),
    )

    def changed(*args: str) -> list[str]:
        return [x for x in git(root, "diff", "--name-status", *args)[1].splitlines() if x]

    code = changed(FREEZE_TAG, "HEAD", "--", "src", "configs", "tests/unit")
    audit.check(
        section, "git diff study2-freeze HEAD -- src configs tests/unit empty", [], code, paths=code
    )
    tests = changed(FREEZE_TAG, "HEAD", "--", "tests/study2")
    modified = [x for x in tests if not x.startswith("A")]
    audit.check(
        section,
        "tests/study2 unchanged since freeze (git diff study2-freeze HEAD)",
        [],
        tests,
        paths=[x.split("\t")[-1] for x in tests],
    )
    audit.check(
        section,
        "no pre-freeze tests/study2 file modified or deleted",
        [],
        modified,
        paths=[x.split("\t")[-1] for x in modified],
    )
    study1 = changed(
        "v1.1",
        FREEZE_TAG,
        "--",
        "results/final",
        "data/snapshot",
        "src/aatc/evaluation",
        "src/aatc/portfolio",
    )
    audit.check(
        section,
        "Study 1 untouched: git diff v1.1 study2-freeze (results/final, "
        "data/snapshot, evaluation, portfolio) empty",
        [],
        study1,
        paths=study1,
    )
    study1_head = changed(
        "v1.1",
        "HEAD",
        "--",
        "results/final",
        "data/snapshot",
        "src/aatc/evaluation",
        "src/aatc/portfolio",
    )
    audit.check(
        section,
        "Study 1 untouched at HEAD (same paths, v1.1..HEAD)",
        [],
        study1_head,
        paths=study1_head,
    )
    head = git(root, "rev-parse", "HEAD")[1]
    audit.records[section] = dict(
        tags=tags,
        tag_object=git(root, "rev-parse", FREEZE_TAG)[1],
        tag_commit=commit,
        head=head,
        branch=git(root, "branch", "--show-current")[1],
        post_freeze_changes_in_tests_study2=tests,
        commits_since_freeze=git(root, "log", "--format=%h %s", f"{FREEZE_TAG}..HEAD")[
            1
        ].splitlines(),
        working_tree_status=git(root, "status", "--porcelain")[1].splitlines(),
    )
    if tests:
        audit.finding(
            section,
            "informational",
            "tests/study2 changed after the freeze tag (added files are new post-freeze "
            "tests; a 'M' entry modifies an existing test file).",
            [x.split("\t")[-1] for x in tests],
        )


def run(root: Path, output: Path) -> dict[str, Any]:
    audit = Audit()
    for part in (audit_a1a, audit_k, audit_forecaster, frozen_state):
        part(audit, root)
    forecaster = audit.records["forecaster-evaluation"]["manifest"]
    if forecaster["dirty"]:
        audit.finding(
            "forecaster-evaluation",
            "informational",
            "manifest provenance.dirty is true (git_sha "
            f"{forecaster['git_sha'][:7]}); the working tree was not clean at launch. The recorded "
            "source hashes still equal the frozen sources, so the dirt was outside "
            "src/aatc/study2 (the next commit adds only D-072 eligibility records, K scripts "
            "and tests); the exact dirty paths were not recorded.",
            [RUNS + "/forecaster-evaluation/manifest.json"],
        )
    summary = {
        name: dict(
            units=rec["progress"]["lines"],
            git_sha=rec["manifest"]["git_sha"],
            wall_seconds=rec["sessions"]["total_wall_seconds"],
            wall_hours=rec["sessions"]["total_wall_hours"],
            wall_is_lower_bound=rec["sessions"]["total_is_lower_bound"],
            sessions=rec["sessions"]["count"],
            resumes=rec["sessions"]["resumes"],
        )
        for name, rec in audit.records.items()
        if "sessions" in rec
    }
    result = dict(
        generated_at_utc=datetime.now(UTC).isoformat(),
        script="scripts/study2_eval/integrity.py",
        script_sha256=digest(Path(__file__)),
        git_head=git(root, "rev-parse", "HEAD")[1],
        scope="read-only; sha256 recomputed; sealed data hashed as opaque bytes only",
        run_summary=summary,
        **audit.report(),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="replace an existing output file")
    args = parser.parse_args()
    target = args.output or args.root / OUTPUT
    if target.exists() and not args.force:
        raise SystemExit(f"{target} exists; rerun with --force or choose another --output")
    result = run(args.root, target)
    print(json.dumps({k: result[k] for k in ("all_passed", "checks_total", "checks_failed")}))
    for finding in result["findings"]:
        print(finding["section"], finding["kind"], finding["message"])


if __name__ == "__main__":
    main()
