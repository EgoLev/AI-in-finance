"""Human T10 entry point: interrupted mini jobs resume exactly, and comparison gates later folds."""

import json
import logging

import numpy as np
import pytest

from aatc import walkforward as wf

pytestmark = [pytest.mark.integration, pytest.mark.slow]


@pytest.fixture(autouse=True)
def controlled_ram(monkeypatch):
    """Tiny fixture pools are independent of unrelated desktop memory pressure."""
    original = wf.choose_workers
    monkeypatch.setattr(
        wf,
        "choose_workers",
        lambda peak, **kwargs: original(
            peak, **{**kwargs, "available_bytes": 16 * 1024**3, "total_bytes": 16 * 1024**3}
        ),
    )


@pytest.mark.parametrize("interruption", [KeyboardInterrupt, MemoryError], ids=["ctrlc", "oom"])
def test_interrupt_resume(tmp_path, monkeypatch, caplog, interruption):
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", False))
    # Use the logging API: assigning .level leaves isEnabledFor's prior-test cache stale.
    caplog.set_level(logging.WARNING, logger=wf.LOGGER.name)
    assert not wf.LOGGER.isEnabledFor(logging.INFO)
    caplog.set_level(logging.INFO, logger=wf.LOGGER.name)
    root = tmp_path / "runs"
    baseline_id = wf.run_walkforward(root=root, synthetic=True, workers=1)
    reference = root / baseline_id
    original = wf.train_model
    calls = []

    def interrupt(name, *args, **kwargs):
        calls.append((name, kwargs["seed"]))
        if len(calls) == 2:
            raise interruption("synthetic interruption mid-fold")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(wf, "train_model", interrupt)
    with pytest.raises(interruption, match="mid-fold"):
        wf.start_t10(root=root, synthetic=True, workers=1, reference=reference)
    folder = wf.find_t10(root)
    run_id = folder.name
    saved = folder / "folds/2013/seeds/linear_0.npz"
    saved_bytes = saved.read_bytes()
    assert not (folder / "folds/2013/complete.json").exists()
    assert wf.t10_status(root)["remaining_jobs"] == 23
    end = json.loads(next((folder / "sessions").glob("*/end.json")).read_text("utf-8"))
    assert end["status"] == ("interrupted" if interruption is KeyboardInterrupt else "failed")
    assert end["workers_by_fold"] == {"2013": 1}
    # A hard-crash staging remnant is never considered a completed job.
    (root.parent / "cache/publication/abandoned-partial").write_bytes(b"partial")
    resumed_calls = []

    def resumed(name, *args, **kwargs):
        resumed_calls.append((name, kwargs["seed"]))
        return original(name, *args, **kwargs)

    monkeypatch.setattr(wf, "train_model", resumed)
    assert wf.start_t10(root=root, synthetic=True, workers=1, reference=reference) == run_id
    assert saved.read_bytes() == saved_bytes
    assert len(resumed_calls) == 23
    assert resumed_calls[:1] == [("linear", 1)]
    for year in (2013, 2014, 2015):
        actual = wf.read_npz(folder / f"folds/{year}/allocations.npz")
        expected = wf.read_npz(reference / f"folds/{year}/allocations.npz")
        assert actual.keys() == expected.keys()
        for name in actual:
            assert actual[name].dtype == expected[name].dtype
            assert actual[name].tobytes() == expected[name].tobytes()
    status = wf.t10_status(root)
    assert status["complete"] and status["hashes_verified"]
    assert status["remaining_jobs"] == 0 and status["fold2013_check_passed"]
    starts = list((folder / "sessions").glob("*/start.json"))
    assert len(starts) == 2
    for path in starts:
        start = json.loads(path.read_text("utf-8"))
        end = json.loads(path.with_name("end.json").read_text("utf-8"))
        assert start["start_utc"] <= end["end_utc"]
        assert start["host"] == end["host"] and start["free_ram_bytes"] > 0
    log = (root.parent / "cache/t10-progress.log").read_text("utf-8")
    assert "Fold 2013 jobs" in log and "rough ETA" in log and "run 24/24" in log

    def no_fit(*args, **kwargs):
        raise AssertionError("completed T10 must not refit")

    monkeypatch.setattr(wf, "train_model", no_fit)
    assert wf.start_t10(root=root, synthetic=True, reference=reference) == run_id
    # Check corruption on a completed file, rather than trusting its presence.
    with saved.open("ab") as handle:
        handle.write(b"corruption")
    with pytest.raises(ValueError, match="hash mismatch"):
        wf.t10_status(root)


def test_fold2013_mismatch_stops_before_2014_and_records_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", False))
    root = tmp_path / "runs"
    reference_id = wf.run_walkforward(root=root, synthetic=True, workers=1, fold=2013)
    original = wf.predict

    def different(*args, **kwargs):
        allocations = original(*args, **kwargs).clone()
        allocations[0, 0] = np.nextafter(float(allocations[0, 0]), np.inf)
        return allocations

    monkeypatch.setattr(wf, "predict", different)
    with pytest.raises(ValueError, match="STOP: fold-2013 byte reproducibility mismatch"):
        wf.start_t10(root=root, synthetic=True, workers=1, reference=root / reference_id)
    folder = wf.find_t10(root)
    assert (folder / "folds/2013/complete.json").exists()
    assert not (folder / "folds/2014").exists()
    assert not (folder / "checks/fold2013.json").exists()
    assert (
        json.loads(next((folder / "sessions").glob("*/end.json")).read_text())["status"] == "failed"
    )
    # Presence of a completed first fold must not bypass a previously failing comparison.
    with pytest.raises(ValueError, match="byte reproducibility mismatch"):
        wf.start_t10(root=root, synthetic=True, workers=1, reference=root / reference_id)
    assert not (folder / "folds/2014").exists()


def test_pool_abort(tmp_path, monkeypatch):
    """Interrupt while a two-process pool is active, then resume with one worker."""
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", False))
    root = tmp_path / "runs"
    reference_id = wf.run_walkforward(root=root, synthetic=True, workers=1)
    original_fold = wf.run_fold

    def interrupt(data, config, store, spy_weight, workers, execution, on_execution, on_progress):
        def progress(done, total):
            on_progress(done, total)
            if done:
                raise KeyboardInterrupt("active pool interruption")

        return original_fold(
            data, config, store, spy_weight, workers, execution, on_execution, progress
        )

    monkeypatch.setattr(wf, "run_fold", interrupt)
    with pytest.raises(KeyboardInterrupt, match="active pool"):
        wf.start_t10(root=root, synthetic=True, workers=2, reference=root / reference_id)
    folder = wf.find_t10(root)
    before = wf.artifact_hashes(folder / "folds/2013/seeds")
    assert before and not (folder / "folds/2013/complete.json").exists()
    monkeypatch.setattr(wf, "run_fold", original_fold)
    assert (
        wf.start_t10(root=root, synthetic=True, workers=1, reference=root / reference_id)
        == folder.name
    )
    wf.verify_hashes(folder / "folds/2013/seeds", before)
    for year in (2013, 2014, 2015):
        actual = wf.read_npz(folder / f"folds/{year}/allocations.npz")
        expected = wf.read_npz(root / reference_id / f"folds/{year}/allocations.npz")
        assert actual.keys() == expected.keys()
        assert all(actual[key].tobytes() == expected[key].tobytes() for key in actual)
    assert wf.t10_status(root)["complete"]
