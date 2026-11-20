"""Execution-only T10 guards, saved-measurement estimates and launcher contract."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from aatc import walkforward as wf
from aatc.cli import app
from aatc.execution import GIB

pytestmark = pytest.mark.unit


def test_saved_only_estimates_preserve_measurements_and_scale_ram():
    paths = [Path("results/runtime_estimate.json"), Path("results/runtime_probe.json")]
    before = [p.read_bytes() for p in paths]
    original = json.loads(before[0])
    launch_bytes = json.loads(before[1])["first_fold"]["execution"]["available_bytes"]
    assert wf.saved_runtime(launch_bytes)["estimated_hours"] == original["estimated_hours"]
    estimates = [wf.saved_runtime(n * GIB) for n in (4, 6, 8, 10, 12)]
    assert [e["estimated_hours"] for e in estimates] == sorted(
        [e["estimated_hours"] for e in estimates], reverse=True
    )
    assert estimates[0]["estimated_hours"] == pytest.approx(31.51402648753393)
    assert estimates[-1]["estimated_hours"] == pytest.approx(7.865082835836447)
    for estimate in estimates:
        assert estimate["mean_seed_seconds"] == original["mean_seed_seconds"]
        assert estimate["observed_peak_bytes"] == original["observed_peak_bytes"]
        assert all(1 <= f["execution"]["workers"] <= 11 for f in estimate["folds"])
    assert before == [p.read_bytes() for p in paths]


def test_eta_weights_missing_jobs_without_any_new_training(tmp_path, monkeypatch):
    estimate = wf.saved_runtime(8 * GIB)
    assert wf.remaining_runtime(tmp_path, 8 * GIB) == pytest.approx(estimate["estimated_seconds"])
    seed = tmp_path / "folds/2013/seeds/transformer_0.npz"
    seed.parent.mkdir(parents=True)
    seed.write_bytes(b"file presence only; ETA never reads performance")
    partial = wf.remaining_runtime(tmp_path, 8 * GIB)
    assert 0 < partial < estimate["estimated_seconds"]
    for fold in estimate["folds"]:
        folder = tmp_path / f"folds/{fold['year']}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "complete.json").write_bytes(b"{}")
    assert wf.remaining_runtime(tmp_path, 8 * GIB) == 0
    assert wf.remaining_runtime(tmp_path, GIB) is None


def test_posix_lock_cleanup_contract(tmp_path, monkeypatch):
    held = set()

    def flock(handle, operation):
        if operation == 3:
            if held:
                raise OSError("busy")
            held.add(handle.fileno())
        else:
            held.remove(handle.fileno())

    monkeypatch.setattr(wf, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(
        wf,
        "import_module",
        lambda name: SimpleNamespace(flock=flock, LOCK_EX=1, LOCK_NB=2, LOCK_UN=4),
    )
    with pytest.raises(RuntimeError), wf.t10_lock(tmp_path / "lock"):
        with pytest.raises(ValueError, match="already active"), wf.t10_lock(tmp_path / "lock"):
            pytest.fail("concurrent lock")
        raise RuntimeError("crash")
    assert not held


def test_os_lock_excludes_other_sessions_and_releases_on_abort(tmp_path):
    lock = tmp_path / "t10.lock"
    with pytest.raises(KeyboardInterrupt), wf.t10_lock(lock):
        with pytest.raises(ValueError, match="already active"), wf.t10_lock(lock):
            pytest.fail("second lock was acquired")
        raise KeyboardInterrupt
    with wf.t10_lock(lock):
        pass


def test_crashed_session_has_honest_recovery_record(tmp_path):
    store = wf.RunStore(tmp_path / "run", tmp_path / "cache")
    store.json("sessions/lost/start.json", {"start_utc": "2026-11-20T01:00:00Z"})
    store.json("sessions/finished/start.json", {"start_utc": "2026-11-20T02:00:00Z"})
    store.json("sessions/finished/end.json", {"end_utc": "2026-11-20T03:00:00Z"})
    wf.recover_sessions(store, "2026-11-20T04:00:00Z")
    path = store.folder / "sessions/lost/recovered.json"
    recovered = json.loads(path.read_text("utf-8"))
    assert recovered["end_utc"] is None and recovered["status"] == "process_lost"
    assert recovered["detected_utc"] == "2026-11-20T04:00:00Z"
    assert not (store.folder / "sessions/finished/recovered.json").exists()
    before = path.read_bytes()
    wf.recover_sessions(store, "2026-11-20T05:00:00Z")
    assert path.read_bytes() == before


def test_each_fold_plan_resamples_ram_with_saved_peak_estimator(monkeypatch):
    available = iter([6 * GIB, 12 * GIB])
    monkeypatch.setattr(
        wf.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(available=next(available), total=16 * GIB),
    )
    first = wf.measured_execution(2013, 351, 11)
    last = wf.measured_execution(2026, 1029, 11)
    assert first.available_bytes == 6 * GIB and first.workers == 6
    assert last.available_bytes == 12 * GIB and last.workers == 6
    assert first.dtype == last.dtype == "float64" and first.device == last.device == "cpu"
    assert first.torch_threads_per_worker == last.torch_threads_per_worker == 1


def test_auto_discovery_ignores_scratch_and_refuses_ambiguity(tmp_path):
    staging = tmp_path / "cache"
    wf.RunStore(tmp_path / "scratch", staging).json("manifest.json", {"synthetic": False})
    assert wf.find_t10(tmp_path) is None
    wf.RunStore(tmp_path / "t10", staging).json("manifest.json", {"purpose": "t10"})
    assert wf.find_t10(tmp_path) == tmp_path / "t10"
    wf.RunStore(tmp_path / "other", staging).json("manifest.json", {"purpose": "t10"})
    with pytest.raises(ValueError, match="ambiguous"):
        wf.find_t10(tmp_path)


def test_start_refuses_missing_reference_dirty_source_and_changed_provenance(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", True))
    with pytest.raises(ValueError, match="clean git"):
        wf.start_t10(root=root)
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", False))
    with pytest.raises(ValueError, match="original completed scratch"):
        wf.start_t10(root=root)
    wf.RunStore(root / "t10", tmp_path / "cache").json(
        "manifest.json", {"purpose": "t10", "git_sha": "other", "protocol_hash": "other"}
    )
    with pytest.raises(ValueError, match="provenance differs"):
        wf.start_t10(root=root)


@pytest.mark.parametrize("difference", ["provenance", "dtype", "shape"])
def test_first_fold_comparison_checks_identity_dtype_and_shape(tmp_path, difference):
    config = wf.mini_design(wf.load_protocol())
    current = wf.RunStore(tmp_path / "current", tmp_path / "cache")
    reference = wf.RunStore(tmp_path / "reference", tmp_path / "cache")
    identity = {
        "protocol_hash": "hash",
        "data_hash": "data",
        "config": {},
        "seeds": [0, 1],
        "synthetic": True,
    }
    current.json("manifest.json", identity)
    reference.json(
        "manifest.json",
        {**identity, "data_hash": "other"} if difference == "provenance" else identity,
    )
    current.npz("folds/2013/seeds/linear_0.npz", {"allocations": np.ones((1, 3), dtype=np.float64)})
    other = np.ones(
        (2 if difference == "shape" else 1, 3),
        dtype=np.float32 if difference == "dtype" else np.float64,
    )
    reference.npz("folds/2013/seeds/linear_0.npz", {"allocations": other})
    with pytest.raises(
        ValueError,
        match="provenance differs"
        if difference == "provenance"
        else "byte reproducibility mismatch",
    ):
        wf.compare_first_fold(current, reference.folder, config)
    assert not (current.folder / "checks/fold2013.json").exists()


def test_non_float64_worker_output_is_not_published(tmp_path, monkeypatch):
    config = wf.mini_design(wf.load_protocol())
    x = torch.zeros((2, 60, 35), dtype=torch.float64)
    data = SimpleNamespace(train=(x, x, x), test=(x, x, x))
    monkeypatch.setattr(wf, "train_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(wf, "predict", lambda *args: torch.zeros((2, 3), dtype=torch.float32))
    store = wf.RunStore(tmp_path / "run", tmp_path / "cache")
    with pytest.raises(ValueError, match="CPU/float64/single-thread"):
        wf._fit_seed("linear", 0, data, torch.zeros(3, dtype=torch.float64), config, store)
    assert not (store.folder / "seeds/linear_0.npz").exists()


def test_status_refuses_invalid_seed_missing_hashes_or_unchecked_completion(tmp_path):
    config = wf.mini_design(wf.load_protocol())
    folder = tmp_path / "t10"
    store = wf.RunStore(folder, tmp_path / "cache")
    store.json(
        "manifest.json", {"purpose": "t10", "config": config.model_dump(mode="json", by_alias=True)}
    )
    for name in wf.study_models(config):
        for seed in config.training.seeds:
            store.npz(
                f"folds/2013/seeds/{name}_{seed}.npz", {"allocations": np.array([[1.0, 0.0, 0.0]])}
            )
    path = folder / "folds/2013/seeds/linear_0.npz"
    path.unlink()
    store.npz(
        "folds/2013/seeds/linear_0.npz",
        {"allocations": np.array([[1.0, 0.0, 0.0]], dtype=np.float32)},
    )
    with pytest.raises(ValueError, match="invalid completed seed"):
        wf.t10_status(tmp_path)
    path.unlink()
    store.npz("folds/2013/seeds/linear_0.npz", {"allocations": np.array([[1.0, 0.0, 0.0]])})
    store.json("folds/2013/complete.json", {"artifact_hashes": {}})
    with pytest.raises(ValueError, match="seed hashes incomplete"):
        wf.t10_status(tmp_path)
    (folder / "folds/2013/complete.json").unlink()
    store.json("checks/fold2013.json", {"passed": False, "allocation_sha256": {}})
    with pytest.raises(ValueError, match="reproducibility check is invalid"):
        wf.t10_status(tmp_path)
    (folder / "checks/fold2013.json").unlink()
    store.json("completion.json", {"artifact_hashes": {}})
    with pytest.raises(ValueError, match="missing folds, seeds"):
        wf.t10_status(tmp_path)


def test_preflight_and_status_are_read_only_and_cannot_start_t10(monkeypatch):
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", False))
    monkeypatch.setattr(wf, "find_t10", lambda root: None)
    monkeypatch.setattr(
        wf.psutil, "virtual_memory", lambda: SimpleNamespace(available=8 * GIB, total=16 * GIB)
    )

    def no_run(*args, **kwargs):
        raise AssertionError("read-only command started a real run")

    monkeypatch.setattr(wf, "start_t10", no_run)
    cli = CliRunner()
    result = cli.invoke(app, ["t10", "--preflight"])
    assert result.exit_code == 0
    assert json.loads(result.output)["free_ram_gib"] == 8
    result = cli.invoke(app, ["t10", "--status"])
    assert result.exit_code == 0 and json.loads(result.output)["total_jobs"] == 560
    assert cli.invoke(app, ["t10", "--status", "--preflight"]).exit_code != 0
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", True))
    assert "clean git" in cli.invoke(app, ["t10", "--preflight"]).output
    monkeypatch.setattr(wf, "repository_state", lambda: ("abc1234", False))
    monkeypatch.setattr(
        wf.psutil, "virtual_memory", lambda: SimpleNamespace(available=GIB, total=16 * GIB)
    )
    assert wf.t10_preflight()["estimated_hours"] is None


def test_launcher_ascii_and_session_only_sleep_inhibition():
    raw = Path("scripts/run_t10.ps1").read_bytes()
    text = raw.decode("ascii")
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert "SetThreadExecutionState" in text and "finally" in text
    assert "2147483649" in text and "2147483648" in text
    assert "powercfg" not in text.lower()
    assert "--preflight" in text and "--status" in text
    assert "Read-Host" in text and "free_ram_gib -lt 6" in text
