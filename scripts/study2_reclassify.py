"""D-052 repository-evidence audit and opaque relocation; never decode EFA/EEM."""

import ast
import hashlib
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from aatc.study2.seal import digest


def main() -> None:
    root = Path.cwd().resolve()
    old = root / "data/study2/sealed"
    target = root / "data/study2/primary_global"
    receipt = root / "docs/study2/reclassification.json"
    if receipt.exists() or target.exists():
        raise FileExistsError("reclassification is one-time, never overwrite")
    for marker in ("docs/study2/freeze.json", "data/study2/unseal.json"):
        if (root / marker).exists():
            raise ValueError("unexpected historical freeze/unseal: human review required")
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    commits = subprocess.check_output(["git", "rev-list", "v1.1..HEAD"], text=True).splitlines()
    evidence = {}
    for commit in commits:
        sources = {}
        for name in ("src/aatc/study2/data.py", "src/aatc/study2/seal.py"):
            blob = subprocess.check_output(["git", "show", f"{commit}:{name}"])
            tree = ast.parse(blob.decode("utf-8"))
            readers = [
                n
                for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "read_parquet"
            ]
            if len(readers) != (1 if name.endswith("seal.py") else 0):
                raise ValueError("historical decoder boundary changed; review required")
            sources[name] = hashlib.sha256(blob).hexdigest()
        for marker in ("docs/study2/freeze.json", "data/study2/unseal.json"):
            found = subprocess.run(
                ["git", "cat-file", "-e", f"{commit}:{marker}"], capture_output=True
            )
            if found.returncode == 0:
                raise ValueError("historical opening receipt found")
        evidence[commit] = sources
    metadata = json.loads((old / "manifest.json").read_text("utf-8"))
    for name, record in metadata["files"].items():
        if digest(old / name) != record["sha256"]:
            raise ValueError("acquisition hash changed")
        blob = subprocess.check_output(["git", "show", f"{head}:data/study2/sealed/{name}"])
        if hashlib.sha256(blob).hexdigest() != record["sha256"]:
            raise ValueError("committed acquisition differs")
    now = datetime.now(UTC).isoformat()
    report = dict(
        decision="D-052 [human] Revised A1 stage 1",
        audited_at_utc=now,
        pre_revision_head=head,
        history_source_sha256=evidence,
        conclusion=(
            "Repository history/code review supports acquisition-only handling: vendor frames "
            "serialized once; only hashes, row counts and date bounds recorded. The sole "
            "production decoder required absent freeze/unseal receipts; tests used synthetic "
            "temporary files. Runtime artifacts contain metadata only. No evidence of other "
            "EFA/EEM computation. This cannot prove absence of unrecorded external access."
        ),
        original_manifest_sha256=digest(old / "manifest.json"),
        files=metadata["files"],
        source="data/study2/sealed",
        destination="data/study2/primary_global",
        inspected_observations=False,
    )
    # Audit is written before relocation. Resolve every endpoint and check containment first.
    receipt.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    paths = [((old / name).resolve(), (target / name).resolve()) for name in metadata["files"]]
    for source, destination in paths:
        if root not in source.parents or root not in destination.parents:
            raise ValueError("move outside repository refused")
    target.mkdir()
    for source, destination in paths:
        source.rename(destination)
    metadata.update(sealed=False, reclassified_at_utc=now, authority="D-052 [human]")
    (target / "manifest.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    for name, record in metadata["files"].items():
        assert digest(target / name) == record["sha256"]
    print("Audit recorded before opaque relocation; EFA/EEM bytes unchanged, no decoding.")


if __name__ == "__main__":
    main()
