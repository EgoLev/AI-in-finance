"""D-072 synthetic receipts/I/O wiring; no real market reads, fits or process launches."""

import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from aatc.study2 import production, runner, walk
from aatc.study2.artifacts import publish_json
from aatc.study2.seal import digest

pytestmark = pytest.mark.unit


def module(name):
    spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_corporate_action_column_only_hand_cases():
    eligibility = module("study2_K_eligibility")
    frame = pd.DataFrame(
        {"Stock Splits": [0.0, 0.25, 0.5]},
        index=pd.to_datetime(["2016-11-04", "2016-11-07", "2016-11-08"]),
    )
    assert eligibility.split_rows(frame) == [
        dict(date="2016-11-07", ratio=0.25),
        dict(date="2016-11-08", ratio=0.5),
    ]


def test_order_and_no_retry_guards(tmp_path):
    eligibility = module("study2_K_eligibility")
    with pytest.raises(PermissionError):
        eligibility.require_order(tmp_path, "EWJ")
    with pytest.raises(FileNotFoundError):
        eligibility.require_order(tmp_path, "EWC")
    path = tmp_path / eligibility.DIRECTORY / "EWU-verdict.json"
    publish_json(path, dict(ticker="EWU", passed=True))
    with pytest.raises(PermissionError):
        eligibility.require_order(tmp_path, "EWC")
    path.write_text(json.dumps(dict(ticker="EWU", passed=False)), encoding="utf-8")
    eligibility.require_order(tmp_path, "EWC")
    publish_json(tmp_path / eligibility.DIRECTORY / "EWC-unseal.json", {})
    with pytest.raises(PermissionError):
        eligibility.require_order(tmp_path, "EWC")


def test_verifier_function_is_exact_original_ast():
    old = subprocess.check_output(["git", "show", "c4db684:scripts/study2_launch_K.py"], text=True)
    current = Path("scripts/study2_launch_K.py").read_text("utf-8")

    def checker(raw):
        return ast.dump(
            next(
                n
                for n in ast.parse(raw).body
                if isinstance(n, ast.FunctionDef) and n.name == "verify_frames"
            )
        )

    assert checker(old) == checker(current)


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    binding = module("study2_K_binding")
    for name in (
        "scripts/study2_K_binding.py",
        "scripts/study2_launch_K.py",
        binding.AUTHORIZATION,
        "data/study2/sealed_k/EWU.parquet",
        "data/study2/sealed_k/EWC.parquet",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic opaque bytes")
    publish_json(
        tmp_path / "data/study2/unseal.json", dict(unsealed_at_utc="2000-01-02T00:00:00+00:00")
    )
    folder = tmp_path / binding.DIRECTORY
    for ticker, day, passed in (("EWU", 3, False), ("EWC", 5, True)):
        receipt = dict(
            ticker=ticker,
            data_sha256=digest(tmp_path / "data/study2/sealed_k" / (ticker + ".parquet")),
            primary_completion_sha256="primary",
            freeze_commit="freeze",
            human_authorization_sha256=digest(tmp_path / binding.AUTHORIZATION),
            unsealed_at_utc=f"2000-01-0{day}T00:00:00+00:00",
        )
        publish_json(folder / f"{ticker}-unseal.json", receipt)
        publish_json(
            folder / f"{ticker}-verdict.json",
            dict(
                ticker=ticker,
                data_sha256=receipt["data_sha256"],
                passed=passed,
                unseal_receipt_sha256=digest(folder / f"{ticker}-unseal.json"),
                checked_at_utc=f"2000-01-0{day + 1}T00:00:00+00:00",
            ),
        )
    selected = dict(
        ticker="EWC",
        decision="D-072 [human, 2026-11-23]",
        selection_basis="first eligible in EWU,EWC order; no performance",
        binding_source_sha256=digest(tmp_path / "scripts/study2_K_binding.py"),
        launcher_source_sha256=digest(tmp_path / "scripts/study2_launch_K.py"),
        authorization_sha256=digest(tmp_path / binding.AUTHORIZATION),
        verdict_sha256=digest(folder / "EWC-verdict.json"),
    )
    publish_json(tmp_path / binding.SELECTION, selected)
    monkeypatch.setattr(binding, "freeze_proof", lambda root: dict(commit="freeze"))
    monkeypatch.setattr(
        binding, "primary_proof", lambda root, freeze: dict(receipt_sha256="primary")
    )
    return binding, tmp_path


def test_binding_denies_wrong_ticker_and_changed_data_before_decoder(prepared, monkeypatch):
    binding, root = prepared
    calls = []
    monkeypatch.setattr(pd, "read_parquet", lambda path: calls.append(path))
    with pytest.raises(PermissionError):
        binding.load_bound_equity(root, "EWU", "EWJ")
    with pytest.raises(PermissionError):
        binding.load_bound_equity(root, "EWC", "SPY")
    (root / "data/study2/sealed_k/EWC.parquet").write_bytes(b"changed")
    with pytest.raises(PermissionError):
        binding.load_bound_equity(root, "EWC", "EWJ")
    assert not calls


def test_valid_binding_reads_only_selected_market_and_keeps_primary_context(prepared, monkeypatch):
    binding, root = prepared
    expected = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.date_range("2000-01-01", periods=2))
    calls = []

    def read(path):
        calls.append(path.name)
        return expected.copy()

    monkeypatch.setattr(pd, "read_parquet", read)
    primary = {"SPY": object(), "IEF": object()}
    monkeypatch.setattr(binding, "load_primary", lambda *args: dict(primary))
    frames = binding.bound_frames(root, pd.Timestamp("2000-01-01"), ticker="EWC")
    assert calls == ["EWC.parquet"] and frames["SPY"] is primary["SPY"]
    assert frames["IEF"] is primary["IEF"] and len(frames["EWJ"]) == 1


def test_binding_changes_only_io_and_records_actual_ticker_in_units(prepared, monkeypatch):
    binding, root = prepared
    for owner, name in ((production, "load_confirmation"), (walk, "confirmation_frames")):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    originals = (walk.fit_fold, walk.confirmation_batch, production.finish_walk, runner.unit_task)
    frozen_units = [
        dict(id="reference-2013-linear-0", model="linear", seed=0, year=2013),
        dict(id="2013-transformer-0", model="transformer", seed=0, year=2013),
    ]
    monkeypatch.setattr(production, "production_plan", lambda root, step: frozen_units)
    units = binding.bound_units(root, "EWC")
    assert originals == (
        walk.fit_fold,
        walk.confirmation_batch,
        production.finish_walk,
        runner.unit_task,
    )
    for original, unit in zip(frozen_units, units, strict=True):
        assert all(unit[k] == v for k, v in original.items())
        assert unit["confirmation_ticker"] == "EWC"
        assert unit["confirmation_asset_order"] == ["SPY", "IEF", "GLD", "SHY", "EWC"]
        assert unit["confirmation_legacy_internal_slot"] == "EWJ"


def test_controller_requires_human_and_initializes_every_worker(prepared, monkeypatch):
    binding, root = prepared
    with pytest.raises(PermissionError):
        binding.controller(root, "EWC", 11, human_launch=False)
    monkeypatch.setattr(binding, "bound_units", lambda *args: [{"confirmation_ticker": "EWC"}])
    captures = []

    def execute(root, step, units, **kwargs):
        captures.append((step, units, kwargs, runner.ProcessPoolExecutor.keywords))

    monkeypatch.setattr(runner, "execute", execute)
    binding.controller(root, "EWC", 11, human_launch=True)
    step, units, kwargs, pool = captures[0]
    assert units == [{"confirmation_ticker": "EWC"}]
    assert step == "K" and kwargs == dict(max_workers=11, human_launch=True)
    assert pool["initializer"] is binding.install_worker and pool["initargs"] == (str(root), "EWC")


def test_same_supervisor_only_rebinds_controller_command(prepared, monkeypatch):
    binding, root = prepared
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import study2_runtime
    from t10_runtime import WindowsJob

    monkeypatch.setattr(binding, "binding_proof", lambda *args: {})
    commands = []
    monkeypatch.setattr(
        WindowsJob, "spawn", lambda job, command, cwd: commands.append(command) or (1, 2)
    )

    def runtime():
        assert "--human-launch" in sys.argv and sys.argv[sys.argv.index("--step") + 1] == "K"
        WindowsJob.spawn(
            None,
            [
                sys.executable,
                "-B",
                "-u",
                "-m",
                "aatc.study2.runner",
                "--step",
                "K",
                "--root",
                str(root),
                "--workers",
                "11",
                "--human-launch",
            ],
            root,
        )
        return 0

    monkeypatch.setattr(study2_runtime, "main", runtime)
    assert binding.supervisor(root, "EWC", human_launch=True, status=False, stop=False) == 0
    command = commands[0]
    assert command[command.index("--ticker") + 1] == "EWC"
    assert "--controller" in command and "aatc.study2.runner" not in command
    with pytest.raises(PermissionError):
        binding.supervisor(root, "EWC", human_launch=False, status=False, stop=False)
