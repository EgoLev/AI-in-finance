"""Record a committed D-066 freeze after passed controls/calibration; never fit or unseal."""

import hashlib
import json
import subprocess
from pathlib import Path

from aatc.study2.artifacts import publish_json
from aatc.study2.inputs import draft
from aatc.study2.seal import digest, gate_proof


def main() -> None:
    root = Path.cwd()
    spec = draft(root)
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        raise RuntimeError("commit the complete frozen source/config first")
    if spec["frozen"] is not True or spec["execution"]["variants"] != ["A1a"]:
        raise RuntimeError("only the human's revised frozen scope is allowed")
    calibration = None
    for step in ("controls-A1a-D066", "A1a-calibration", "controls-A1a-selected"):
        path = root / "results/study2/runs" / step / "DONE.json"
        evidence = json.loads(path.read_text("utf-8"))
        gate_proof(root, step, digest(path))
        if not evidence["passed"]:
            raise RuntimeError("failed gate, never manufacture a freeze")
        if step == "A1a-calibration":
            calibration = evidence
    if calibration is None or spec["calibration"]["selected_A1a"] != calibration["selected"]:
        raise RuntimeError("all selected settings must equal the actual registered selection")
    if spec["calibration"]["fixed_lambda"] != 0.5:
        raise RuntimeError("human fixed lambda must not change")
    config_hash = digest(root / "configs/study2/protocol.yaml")
    if (root / "configs/study2/protocol.lock").read_text("utf-8").strip() != config_hash:
        raise RuntimeError("config lock mismatch")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    paths = [*root.glob("src/aatc/**/*.py"), *root.glob("scripts/study2*.py")]
    paths += [
        root / p
        for p in (
            "scripts/run_study2.ps1",
            "scripts/t10_runtime.py",
            "pyproject.toml",
            "uv.lock",
            "environments/study2-forecaster/pyproject.toml",
            "environments/study2-forecaster/uv.lock",
        )
    ]
    hashes = {}
    for path in sorted(paths):
        name = path.relative_to(root).as_posix()
        raw = subprocess.check_output(["git", "show", f"{commit}:{name}"])
        if hashlib.sha256(raw).hexdigest() != digest(path):
            raise RuntimeError("committed source differs: " + name)
        hashes[name] = digest(path)
    proof = dict(
        commit=commit,
        protocol_sha256=digest(root / "docs/study2/PROTOCOL.md"),
        config_sha256=config_hash,
        source_sha256=hashes,
        data_manifest_sha256={
            p.relative_to(root).as_posix(): digest(p)
            for p in (root / "data").rglob("manifest.json")
        },
        gates={
            step: digest(root / "results/study2/runs" / step / "DONE.json")
            for step in ("controls-A1a-D066", "A1a-calibration", "controls-A1a-selected")
        },
        authority="D-066 [human]; A1b/A1c withdrawn, K=A1a C=EWJ; no real launch",
    )
    publish_json(root / "docs/study2/freeze.json", proof)
    print("Freeze proof recorded for committed source", commit)


if __name__ == "__main__":
    main()
