"""Explicit experiment namespace, inherited by spawned worker processes."""

import os


def v2():
    return os.environ.get("AIF_PROTOCOL", "v1") == "v2"


def dry_chain():
    return v2() and os.environ.get("AIF_DRY_CHAIN") == "1"


def config_dir(root):
    return root / ("configs/iter2" if v2() else "configs")


def results_dir(root):
    base = root / ("results_iter2" if v2() else "results")
    return base / "dryrun" if dry_chain() else base
