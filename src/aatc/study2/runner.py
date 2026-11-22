"""Atomic per-unit execution for all long Study2 steps; invoked by the process-tree supervisor."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import psutil

from aatc.config import load_protocol
from aatc.execution import choose_workers
from aatc.study2.artifacts import publish_json, within, write_arrays
from aatc.study2.seal import digest


def unit_task(root_text: str, folder_text: str, unit: dict[str, Any]) -> dict[str, Any]:
    """Cold unit; publish its directory only after all primitive arrays and metadata are durable."""
    root, folder = Path(root_text), Path(folder_text)
    destination = folder / "units" / unit["id"]
    if destination.exists():
        raise FileExistsError("completed unit cannot be rerun")
    staging = root / "results/study2/staging" / uuid.uuid4().hex
    staging.mkdir(parents=True)
    start = time.monotonic()
    process = psutil.Process()
    peak = [process.memory_info().rss]
    finish = threading.Event()

    def sample() -> None:
        while not finish.wait(0.02):
            info = process.memory_info()
            peak[0] = max(peak[0], int(getattr(info, "peak_wset", info.rss)))

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        from aatc.study2.workflow import perform

        arrays, metrics = perform(root, unit)
        write_arrays(root, staging / "arrays.npz", arrays, {"unit": unit})
        info = process.memory_info()
        peak[0] = max(peak[0], int(getattr(info, "peak_wset", info.rss)))
        record = dict(
            unit=unit,
            metrics=metrics,
            seconds=time.monotonic() - start,
            peak_rss_bytes=peak[0],
            arrays_sha256=digest(staging / "arrays.npz"),
        )
        publish_json(staging / "complete.json", record)
        destination.parent.mkdir(parents=True, exist_ok=True)
        os.rename(staging, destination)
        return record
    finally:
        finish.set()
        sampler.join()


def records(folder: Path) -> list[dict[str, Any]]:
    """Read-only completion/hash inspection; partial staging outputs never count as complete."""
    result = []
    for path in sorted((folder / "units").glob("*/complete.json")):
        record = json.loads(path.read_text("utf-8"))
        if digest(path.parent / "arrays.npz") != record["arrays_sha256"]:
            raise ValueError("published unit hash mismatch")
        result.append(record)
    return result


def memory_class(unit: dict[str, Any]) -> str:
    """A new architecture/shape is measured serially before assuming any safe parallel pool."""
    shape = unit.get("year", 30 if unit.get("control") == "overfit" else 160)
    return json.dumps(
        [unit.get(key) for key in ("kind", "variant", "model", "device", "epochs")] + [shape],
        sort_keys=True,
    )


def status(root: Path, step: str) -> dict[str, Any]:
    """Never starts a process or touches training data; only inspect published units/manifests."""
    folder = root / "results/study2/runs" / step
    path = folder / "manifest.json"
    if not path.exists():
        return dict(step=step, state="not-started", done=0, total=None)
    manifest = json.loads(path.read_text("utf-8"))
    done = records(folder)
    from aatc.study2.status import describe

    return dict(
        **describe(folder, done),
        step=step,
        done=len(done),
        total=len(manifest["units"]),
        state="blocked"
        if (folder / "BLOCKED.json").exists()
        else "complete"
        if (folder / "DONE.json").exists()
        else "incomplete",
        hashes_verified=True,
        manifest=manifest,
    )


def execute(
    root: Path,
    step: str,
    units: list[dict[str, Any]],
    *,
    synthetic: bool = False,
    max_workers: int = 11,
    human_launch: bool = False,
) -> None:
    """Resume completed units only; first unknown unit measures peak before planning safe pools."""
    from aatc.study2.authorization import check

    check(root, step, synthetic=synthetic, human_launch=human_launch)
    if not synthetic and step in ("scratch-A1a", "A1a", "K", "forecaster-evaluation"):
        from aatc.study2.seal import freeze_proof

        freeze_proof(root)
    folder = within(root, root / "results/study2/runs" / step / "manifest.json").parent
    folder.mkdir(parents=True, exist_ok=True)
    signature = hashlib.sha256(json.dumps(units, sort_keys=True).encode()).hexdigest()
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text("utf-8"))
        if manifest["signature"] != signature or manifest["host"] != platform.node():
            raise ValueError("resume requires identical units and the original machine")
        if not synthetic and step in ("scratch-A1a", "A1a", "K", "forecaster-evaluation"):
            resume_provenance = manifest["provenance"]
            if (
                resume_provenance["protocol_sha256"]
                != digest(root / "configs/study2/protocol.yaml")
                or resume_provenance["package_versions"]
                != {n: version(n) for n in resume_provenance["package_versions"]}
                or resume_provenance["python_version"] != platform.python_version()
            ):
                raise ValueError("resume software/config differs from the frozen run")
    else:
        provenance: dict[str, Any] = {}
        if not synthetic:
            provenance = dict(
                git_sha=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=root, text=True
                ).strip(),
                dirty=bool(
                    subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True)
                ),
                protocol_sha256=digest(root / "configs/study2/protocol.yaml"),
                sources={
                    p.relative_to(root).as_posix(): digest(p)
                    for p in (root / "src/aatc/study2").glob("*.py")
                },
                data_manifest_sha256={
                    p.relative_to(root).as_posix(): digest(p)
                    for p in (root / "data").rglob("manifest.json")
                },
                torch_version=version("torch"),
                package_versions={
                    name: version(name)
                    for name in ("torch", "numpy", "pandas", "pyarrow", "psutil", "PyYAML")
                },
                python_version=platform.python_version(),
                CPU=platform.processor(),
                OS=platform.platform(),
                GPU="only forecaster may use GPU; see each forecaster hardware record",
                dtype="float32" if step.startswith("forecaster") else "float64",
                torch_threads_per_worker=1,
                model_seeds=[12345]
                if step.startswith("forecaster")
                else [0]
                if step.startswith("controls-")
                else sorted({u.get("seed", 0) for u in units}),
            )
            if step.startswith("forecaster"):
                provenance["forecaster_hardware"] = json.loads(
                    (root / "docs/study2/hardware.json").read_text("utf-8")
                )
        manifest = dict(
            step=step,
            signature=signature,
            host=platform.node(),
            units=units,
            synthetic=synthetic,
            human_launch=human_launch,
            provenance=provenance,
            created_at_utc=datetime.now(UTC).isoformat(),
        )
        publish_json(manifest_path, manifest)
    if (folder / "BLOCKED.json").exists():
        raise RuntimeError(
            "recorded failed control/runtime stop: never repair/retry without human decision"
        )
    if (folder / "DONE.json").exists():
        records(folder)
        if step == "A1a" and not synthetic:
            from aatc.study2.production import primary_receipt

            primary_receipt(root)
        return
    session = folder / "sessions" / uuid.uuid4().hex
    start = time.monotonic()
    publish_json(
        session / "start.json",
        dict(
            start_utc=datetime.now(UTC).isoformat(),
            host=platform.node(),
            pid=os.getpid(),
            free_ram_bytes=psutil.virtual_memory().available,
        ),
    )
    previous = records(folder)
    peaks: dict[str, int] = {}
    for record in previous:
        key = memory_class(record["unit"])
        peaks[key] = max(peaks.get(key, 0), record["peak_rss_bytes"])
    completed = {r["unit"]["id"] for r in previous}
    remaining = [u for u in units if u["id"] not in completed]
    try:
        while remaining:
            ready = remaining
            if not synthetic and step in ("A1a", "K"):
                from aatc.study2.production import first_fold_barrier

                first_year = load_protocol().walkforward.first_test_year
                first = [u for u in remaining if u["year"] == first_year]
                if first:
                    ready = first
                else:
                    try:
                        first_fold_barrier(root, step, records(folder))
                    except ValueError as error:
                        publish_json(folder / "BLOCKED.json", dict(reason=str(error)))
                        raise
            if memory_class(ready[0]) not in peaks:
                workers = 1
            else:
                known = []
                for unit in ready:
                    if memory_class(unit) not in peaks:
                        break
                    known.append(unit)
                peak = max(peaks[memory_class(u)] for u in known)
                workers = min(len(known), choose_workers(peak, max_workers=max_workers).workers)
            if any(u.get("device") == "cuda" for u in ready):
                workers = 1  # Single 4-GB GPU: never overbook independent CUDA contexts.
            group = ready[:workers]
            selected_ids = {u["id"] for u in group}
            remaining = [u for u in remaining if u["id"] not in selected_ids]
            availability = psutil.virtual_memory().available
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(unit_task, str(root), str(folder), u) for u in group]
                for future in futures:
                    record = future.result()
                    key = memory_class(record["unit"])
                    peaks[key] = max(peaks.get(key, 0), record["peak_rss_bytes"])
                    with (folder / "progress.log").open("a", encoding="utf-8", newline="\n") as log:
                        log.write(
                            json.dumps(
                                dict(
                                    utc=datetime.now(UTC).isoformat(),
                                    unit=record["unit"]["id"],
                                    workers=workers,
                                    available_bytes=availability,
                                    peak_bytes=record["peak_rss_bytes"],
                                    seconds=record["seconds"],
                                )
                            )
                            + "\n"
                        )
                    if record["metrics"].get("passed") is False:
                        publish_json(
                            folder / "BLOCKED.json",
                            dict(reason="failed control; no repair or retry", record=record),
                        )
                        for child in psutil.Process().children(recursive=True):
                            child.terminate()
                        raise RuntimeError("hard stop: failed control")
                    if record["metrics"].get("runtime_stop"):
                        publish_json(
                            folder / "BLOCKED.json",
                            dict(reason="measured runtime exceeds human ceiling", record=record),
                        )
                        raise RuntimeError("hard stop: measured runtime")
        from aatc.study2.workflow import finalize

        summary = finalize(root, step, records(folder))
        if summary.get("passed") is False:
            publish_json(folder / "BLOCKED.json", summary)
            raise RuntimeError("hard stop: aggregate control failed")
        publish_json(folder / "DONE.json", summary)
        if step == "A1a" and not synthetic:
            from aatc.study2.production import primary_receipt

            primary_receipt(root)
    finally:
        publish_json(
            session / "end.json",
            dict(
                end_utc=datetime.now(UTC).isoformat(),
                wall_seconds=time.monotonic() - start,
                elapsed_is_lower_bound=any(
                    not (p.parent / "end.json").exists()
                    for p in (folder / "sessions").glob("*/start.json")
                    if p.parent != session
                ),
            ),
        )


def main() -> None:
    from aatc.study2.workflow import plan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--workers", type=int, default=11)
    parser.add_argument("--human-launch", action="store_true")
    args = parser.parse_args()
    from aatc.study2.authorization import check

    check(args.root, args.step, synthetic=args.synthetic, human_launch=args.human_launch)
    execute(
        args.root,
        args.step,
        plan(args.root, args.step, synthetic=args.synthetic),
        synthetic=args.synthetic,
        max_workers=args.workers,
        human_launch=args.human_launch,
    )


if __name__ == "__main__":
    main()
