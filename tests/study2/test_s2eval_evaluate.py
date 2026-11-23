"""Hand-computed synthetic checks for the Study 2 evaluation helpers (no real results read)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from aatc.evaluation.posthoc import replay

pytestmark = pytest.mark.unit

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/study2_eval/evaluate.py"


def load():
    spec = importlib.util.spec_from_file_location("study2_evaluate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_holm_pads_withdrawn_slots_with_one():
    ev = load()
    # Sorted: 0.01*26 = 0.26, 0.03*25 = 0.75; the 24 padded ones cannot lower these.
    assert ev.holm_padded([0.01, 0.03], 26) == pytest.approx([0.26, 0.75], abs=1e-15)
    # Original order is preserved: 0.0005*26 = 0.013 first in rank, 0.001*25 = 0.025.
    assert ev.holm_padded([0.001, 0.0005], 26) == pytest.approx([0.025, 0.013], abs=1e-15)
    # Capped at one: 0.04*26 = 1.04 -> 1, monotone max 0.05*25 = 1.25 -> 1.
    assert ev.holm_padded([0.05, 0.04], 26) == [1.0, 1.0]
    with pytest.raises(ValueError):
        ev.holm_padded([0.1] * 27, 26)


def test_centred_two_sided_p():
    ev = load()
    hat = np.array([1.0, -0.5])
    boot = np.array([[1.0, -0.5], [2.5, 0.0], [-0.2, -1.0], [1.9, 0.2]])
    # |boot-hat| col0 = 0, 1.5, 1.2, 0.9 -> 2 >= 1.0 -> 3/5; col1 = 0, .5, .5, .7 -> 3 -> 4/5.
    np.testing.assert_allclose(ev.centred_p(boot, hat), [0.6, 0.8], rtol=0, atol=1e-15)
    with pytest.raises(ValueError):
        ev.centred_p(boot[:, 0], hat)


def test_five_seed_ensemble_recomputation_and_replay():
    ev = load()
    seeds = [[0.7, 0.2, 0.1], [0.3, 0.3, 0.4], [0.5, 0.25, 0.25], [0.6, 0.2, 0.2], [0.4, 0.3, 0.3]]
    fold = {f"transformer_seed_{s}": np.array([a]) for s, a in enumerate(seeds)}
    fold["transformer_seed_5"] = np.array([[1.0, 0.0, 0.0]])
    folds = [fold, dict(fold)]
    five = ev.study1_ensemble(folds, "transformer", range(5))
    np.testing.assert_allclose(five, [[0.5, 0.25, 0.25]] * 2, rtol=0, atol=1e-15)
    six = ev.study1_ensemble(folds, "transformer", range(6))
    np.testing.assert_allclose(six[:, 0], [3.5 / 6] * 2, rtol=0, atol=1e-15)
    q = np.zeros((2, 3, 4))
    q[:, 0, 0] = q[:, 1, 1] = q[:, 2, 2] = 1.0
    r = np.array([[0.1, 0.0, 0.0, 0.0], [0.0, 0.2, 0.0, 0.0]])
    # Week 0: 0.5*0.1 = 0.05, no turnover. Week 1: drift turnover 1/21, gross 0.25*0.2 = 0.05,
    # net = (1 - 0.0005/21)*1.05 - 1 = 0.049975.
    net = replay(five, q, r, 0.0005)
    np.testing.assert_allclose(net, [0.05, 0.049975], rtol=0, atol=1e-12)


def test_exact_vertex_share_counter():
    ev = load()
    allocations = np.array(
        [[1.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.0, 1.0], [1 - 1e-7, 1e-7, 0.0]]
    )
    assert ev.vertex_share(allocations) == 0.5
    assert ev.vertex_share(np.full((3, 3), 1 / 3)) == 0.0


def test_clean_maps_nonfinite_to_null(tmp_path):
    ev = load()
    assert ev.clean({"a": np.float64("nan"), "b": [np.int64(2), np.float64(0.1)]}) == {
        "a": None,
        "b": [2, 0.1],
    }
