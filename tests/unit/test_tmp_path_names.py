"""Tests for compact, collision-resistant temporary directory names."""

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "aatc_tests_root_conftest", Path(__file__).resolve().parents[1] / "conftest.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
_tmp_dir_name = _MODULE._tmp_dir_name


def test_tmp_dir_name_is_short_deterministic_and_distinguishes_prefixes():
    suffix = "a" * 32
    nodeid = "first/" + suffix
    name = _tmp_dir_name(nodeid)
    assert len(name) <= 45
    assert name == _tmp_dir_name(nodeid)
    assert name != _tmp_dir_name("second/" + suffix)
