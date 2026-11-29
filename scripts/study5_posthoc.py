"""Write the exploratory Study 5 tables from the committed evaluation bundle.

Usage: python scripts/study5_posthoc.py [--audit-diagnostics | --refresh-precision] [--out DIR]
"""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Match the registered Study 5 launcher before importing numerical libraries.
for var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[var] = "1"

from aatc.study5.bundle import DEFAULT_BUNDLE  # noqa: E402
from aatc.study5.posthoc import DEFAULT_OUT, run_audit_diagnostics, run_posthoc  # noqa: E402
from aatc.study5.tables import _atomic_write, _write_json  # noqa: E402


def refresh_precision(out: Path) -> None:
    """Relabel the existing precision export without recomputing or fitting any estimator."""
    path = out / "precision.csv"
    manifest_path = out / "posthoc_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = manifest["files"]["precision.csv"]["sha256"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("precision.csv does not match its post-hoc inventory")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    h2_rows = [row for row in rows if row["contrast"] == "H2"]
    if len(h2_rows) != 1:
        raise ValueError("precision export must contain exactly one H2 row")
    h2 = h2_rows[0]
    if h2["ci_estimand"] == "R2 OOS log variance":
        low, high = h2["ci_low"], h2["ci_high"]
        h2["ci_low"], h2["ci_high"] = h2["estimate_ci_low"], h2["estimate_ci_high"]
        h2["ci_estimand"] = h2["estimand"]
        renames = {
            "estimate_ci_low": "registered_r2_ci_low",
            "estimate_ci_high": "registered_r2_ci_high",
        }
        fields = [renames.get(field, field) for field in fields]
        for row in rows:
            for old, new in renames.items():
                row[new] = row.pop(old)
        h2["registered_r2_ci_low"], h2["registered_r2_ci_high"] = low, high
    elif h2["ci_estimand"] != h2["estimand"]:
        raise ValueError("unknown H2 precision schema")

    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    _atomic_write(path, write)
    manifest["files"]["precision.csv"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    _write_json(manifest_path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / DEFAULT_BUNDLE)
    parser.add_argument("--out", type=Path, default=ROOT / DEFAULT_OUT)
    parser.add_argument(
        "--refresh-precision", action="store_true", help="Fix existing CI labels; no fits"
    )
    parser.add_argument(
        "--audit-diagnostics",
        action="store_true",
        help="Append HAR training-input and saved F1 seed diagnostics",
    )
    args = parser.parse_args()
    if args.refresh_precision and args.audit_diagnostics:
        parser.error("choose one diagnostic operation")
    if args.audit_diagnostics:
        run_audit_diagnostics(ROOT, args.bundle, args.out)
    elif args.refresh_precision:
        refresh_precision(args.out)
    else:
        run_posthoc(ROOT, args.bundle, args.out)


if __name__ == "__main__":
    main()
