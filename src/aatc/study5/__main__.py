"""Run the Study 5 command line interface."""

import os

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_var] = "1"

import aatc.study5.runs  # noqa: E402, F401
from aatc.study5.cli import app  # noqa: E402

app()
