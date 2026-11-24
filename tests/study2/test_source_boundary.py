"""Study 2 may use definitions, never Study 1 fitted-state paths/imports."""

import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.leakage


def scanner():
    spec = importlib.util.spec_from_file_location("study2_guard", "scripts/study2_guard_audit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_production_sources_have_no_forbidden_paths_or_imports():
    module = scanner()
    files = list(Path("src/aatc/study2").rglob("*.py"))
    assert files
    for path in files:
        assert (
            module.violations(
                path.read_text("utf-8"),
                allow_sealed_decoder=path.name in {"seal.py", "inputs.py"},
                allow_artifact_decoder=path.name == "artifacts.py",
            )
            == []
        ), path


@pytest.mark.parametrize(
    "source",
    [
        "x = 'results/final/allocations.csv'",
        "x = 'results/runs/run/model.npz'",
        "x = Path('results') / 'final' / 'weights'",
        "x = 'results' + '/' + 'runs'",
        "from aatc.walkforward import read_npz",
        "from aatc import walkforward",
        "from aatc.evaluation.primary import load_run",
        "import pickle",
        "import importlib",
        "x = torch.load('weights.pt')",
        "x = __import__('aatc.walkforward')",
        "x = pd.read_parquet('data/study2/sealed_k/EWJ.parquet')",
        "from torch import load",
    ],
)
def test_scanner_rejects_leakage_canaries(source):
    assert scanner().violations(source)
