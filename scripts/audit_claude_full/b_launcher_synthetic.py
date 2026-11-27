"""B5 launcher audit with synthetic units only (no real data, no -HumanLaunch, no unseal).
Roots live in a scratch directory outside the repo. Run from the repo root with the project venv:
  .venv/Scripts/python.exe scripts/audit_claude_full/b_launcher_synthetic.py <scratch_dir>
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

REPO = Path(__file__).resolve().parents[2]
SCRATCH = Path(sys.argv[1])
PY = str(REPO / ".venv/Scripts/python.exe")
STEP = "audit-synth"
out: dict[str, object] = {}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def unit_hashes(root: Path) -> dict[str, str]:
    base = root / "results/study2/runs" / STEP / "units"
    return {
        d.name: sha(d / "arrays.npz")
        for d in sorted(base.glob("*"))
        if (d / "complete.json").exists()
    }


def fresh_root(name: str) -> Path:
    root = SCRATCH / name
    if root.exists():
        raise SystemExit(f"{root} exists; pick an empty scratch dir")
    (root / "results/study2").mkdir(parents=True)
    return root


def runner(root: Path, workers: int, extra=()):
    return subprocess.run(
        [
            PY,
            "-B",
            "-m",
            "aatc.study2.runner",
            "--step",
            STEP,
            "--root",
            str(root),
            "--synthetic",
            "--workers",
            str(workers),
            *extra,
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=600,
    )


# 1. worker-count independence (1 vs 3 workers) ------------------------------------------------
r1, r3 = fresh_root("w1"), fresh_root("w3")
a, b = runner(r1, 1), runner(r3, 3)
out["workers_1_exit"], out["workers_3_exit"] = a.returncode, b.returncode
h1, h3 = unit_hashes(r1), unit_hashes(r3)
out["worker_independence_identical_unit_bytes"] = h1 == h3 and len(h1) == 3
out["units_complete"] = len(h1)

# 2. resume skips only complete units ---------------------------------------------------------
base = r1 / "results/study2/runs" / STEP
before = {
    p.name: (sha(p / "arrays.npz"), (p / "complete.json").stat().st_mtime_ns)
    for p in sorted((base / "units").glob("*"))
}
shutil.rmtree(base / "units/unit-2")
(base / "DONE.json").unlink()
# orphan partial staging (as left by a killed unit) must not count as complete
orphan = r1 / "results/study2/staging/orphan"
orphan.mkdir(parents=True)
(orphan / "arrays.npz").write_bytes(b"partial")
c = runner(r1, 2)
after = {
    p.name: (sha(p / "arrays.npz"), (p / "complete.json").stat().st_mtime_ns)
    for p in sorted((base / "units").glob("*"))
}
out["resume_exit"] = c.returncode
out["resume_untouched_completed_units"] = all(before[k] == after[k] for k in ("unit-0", "unit-1"))
out["resume_recreated_unit2_identical_arrays"] = after["unit-2"][0] == before["unit-2"][0]
out["resume_done_written"] = (base / "DONE.json").exists()

# 3. tamper detection --------------------------------------------------------------------------
target = base / "units/unit-0/arrays.npz"
raw = target.read_bytes()
target.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
(base / "DONE.json").unlink()
d = runner(r1, 1)
out["tamper_exit_nonzero"] = d.returncode != 0
out["tamper_message"] = (d.stderr.strip().splitlines() or [""])[-1][:160]
target.write_bytes(raw)

# 4. supervisor: single-instance lock, full-tree stop, resume ---------------------------------
r4 = fresh_root("sup")
folder = r4 / "results/study2/runs" / STEP
folder.mkdir(parents=True)
(folder / "hold").write_text("x")
sup = [
    PY,
    "-B",
    "-u",
    "scripts/study2_runtime.py",
    "--step",
    STEP,
    "--synthetic",
    "--root",
    str(r4),
    "--workers",
    "2",
]
p1 = subprocess.Popen(sup, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
t0 = time.time()
while not (folder / "started.txt").exists() and time.time() - t0 < 120:
    time.sleep(0.2)
tree = psutil.Process(p1.pid).children(recursive=True)
out["supervisor_tree_size_while_running"] = len(tree)
p2 = subprocess.run(sup, cwd=REPO, capture_output=True, text=True, timeout=120)
out["second_instance_exit_nonzero"] = p2.returncode != 0
out["second_instance_error"] = (p2.stderr.strip().splitlines() or [""])[-1][:160]
stop = subprocess.run([*sup, "--stop"], cwd=REPO, capture_output=True, text=True, timeout=120)
out["stop_exit"] = stop.returncode
try:
    p1.wait(timeout=60)
except subprocess.TimeoutExpired:
    out["supervisor_did_not_exit_after_stop"] = True
time.sleep(1)
out["stop_tree_alive_after"] = sum(
    1
    for t in tree
    if psutil.pid_exists(t.pid) and psutil.Process(t.pid).create_time() == t.create_time()
)
owner = json.loads((folder / "owner.json").read_text())
out["owner_state_after_stop"] = owner["state"]
out["units_after_stop"] = (
    len(list((folder / "units").glob("*/complete.json"))) if (folder / "units").exists() else 0
)
(folder / "hold").unlink()
p3 = subprocess.run(
    [
        PY,
        "-B",
        "-u",
        "scripts/study2_runtime.py",
        "--step",
        STEP,
        "--synthetic",
        "--root",
        str(r4),
        "--workers",
        "2",
    ],
    cwd=REPO,
    capture_output=True,
    text=True,
    timeout=600,
)
out["resume_after_stop_exit"] = p3.returncode
h4 = unit_hashes(r4)
out["resume_after_stop_identical_to_clean"] = h4 == h1
print(json.dumps(out, indent=1))
(REPO / "scripts/audit_claude_full/out_b_launcher_synthetic.json").write_text(
    json.dumps(out, indent=1)
)
