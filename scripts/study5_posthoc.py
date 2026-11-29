"""Write the exploratory Study 5 tables from the committed evaluation bundle."""

import argparse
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
from aatc.study5.posthoc import DEFAULT_OUT, run_posthoc  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / DEFAULT_BUNDLE)
    parser.add_argument("--out", type=Path, default=ROOT / DEFAULT_OUT)
    args = parser.parse_args()
    run_posthoc(ROOT, args.bundle, args.out)


if __name__ == "__main__":
    main()
