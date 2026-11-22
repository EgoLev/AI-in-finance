"""Post-hoc exploratory (not pre-registered): read-only preservation audit and export inventory."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from aatc.evaluation.primary import load_run

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    original_tag = subprocess.check_output(
        ["git", "rev-parse", "v1.0"], cwd=ROOT, text=True
    ).strip()
    assert original_tag == "0a60467e1ebd0c0e7edf06eb980bd0e09d633616"
    protected = [
        "configs",
        "docs/PROTOCOL.md",
        "data/snapshot",
        "results",
        ":!results/final/posthoc",
    ]
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", "v1.0", "--", *protected], cwd=ROOT, text=True
    ).strip()
    assert not changed, changed
    final = ROOT / "results/final"
    context = json.loads((final / "study_context.json").read_text("utf-8"))
    for name, expected in context["source_sha256"].items():
        assert digest(ROOT / name) == expected, name
    inventory = json.loads((final / "artifacts.json").read_text("utf-8"))["sha256"]
    for name, expected in inventory.items():
        assert digest(final / name) == expected, name
    primary = json.loads((final / "primary.json").read_text("utf-8"))
    # Read-only full provenance/hash verification; no fit, prediction or new performance estimate.
    _, _, completion, _ = load_run(ROOT / "results/runs" / primary["run_id"])
    audit = {
        "analysis_status": "Post-hoc exploratory (not pre-registered)",
        "v1_0_tag": original_tag,
        "protected_tracked_files_unchanged": True,
        "original_numerical_source_files_verified": len(context["source_sha256"]),
        "original_final_artifacts_verified": len(inventory),
        "raw_run_hashes_and_all_folds_verified": True,
        "folds": completion["years"],
        "run_id": primary["run_id"],
        "no_research_training": True,
        "hard_stop_4": "Original performance guards unchanged and passed; "
        "descriptive L1 rank is not a performance percentile.",
        "fresh_clone_evidence": "results/final/posthoc/fresh_clone.json",
        "quality_gates": "See HANDOVER.md final session: format, lint, strict mypy, "
        "fast suite and read-only real-snapshot checks.",
    }
    audit_path = ROOT / "docs/release_v1_1_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n")
    names = [
        "notebooks/report.ipynb",
        "notebooks/report.html",
        "README.md",
        "llm_use.md",
        "docs/LLM_USE.md",
        "docs/DECISIONS.md",
        "docs/release_v1_1_audit.json",
        "docs/presentation/artifacts.json",
        "results/final/posthoc/artifacts.json",
    ]
    index = {
        "analysis_status": "Post-hoc exploratory (not pre-registered)",
        "original_inventory_sha256": digest(final / "artifacts.json"),
        "sha256": {name: digest(ROOT / name) for name in names},
        "nested_inventories": [
            "results/final/artifacts.json",
            "results/final/posthoc/artifacts.json",
            "docs/presentation/artifacts.json",
        ],
    }
    (ROOT / "docs/release_v1_1.json").write_text(
        json.dumps(index, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        "Original tag, protocol/data/results, source and raw-run hashes passed; "
        "exports inventoried."
    )


if __name__ == "__main__":
    main()
