"""Extended tuning plan, reproduction guard, and Freeze B selection."""

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from aatc.study5 import evaluate, runs, tasks, tuning
from aatc.study5.config import StudyConfig, load_config
from aatc.study5.units import UnitStore

pytestmark = pytest.mark.unit


def test_extension_config_and_plan() -> None:
    config = load_config()
    assert config.training.extension_tasks == ("M1", "M2")
    assert config.training.epochs_extension == 1600
    units = tuning.ext_units(config)
    assert len(units) == len({u.unit_id for u in units}) == 189
    assert len(tuning.rho_units(config)) == 135
    assert {u.task for u in units} == {"A1", "M1", "M2"}
    assert set(units[:54]) <= set(tuning.tuning_units(config))
    assert "tuning_ext" in runs.ALL_RUNS
    for update in (
        {"epochs_extension": 800},
        {"extension_tasks": ["bad"]},
        {"extension_tasks": ["M1", "M1"]},
    ):
        data = config.model_dump(by_alias=True)
        data["training"].update(update)
        with pytest.raises(ValidationError):
            StudyConfig.model_validate(data)


def test_dispatch_uses_tuning_context(monkeypatch: pytest.MonkeyPatch) -> None:
    config = load_config()
    unit = tuning.ext_units(config)[0]
    seen = []
    monkeypatch.setattr(
        tasks,
        "context",
        lambda root, phase: seen.append((root, phase)) or type("Ctx", (), {"config": config})(),
    )
    monkeypatch.setattr(
        tasks, "tuning_unit", lambda unit, ctx, *, extended: ({}, {"ext": extended})
    )
    assert tasks.dispatch(unit, "tuning_ext", "root")[1] == {"ext": True}
    assert seen == [("root", "tuning")]


def test_summary_checks_prefix_and_selects_extended(tmp_path: Path) -> None:
    config = load_config()
    training = config.training.model_copy(
        update={
            "epochs_grid": (2, 4),
            "epochs_extension": 6,
            "lr_grid": (0.01,),
            "weight_decay_grid": (0.0,),
            "tuning_seeds": (0,),
        }
    )
    config = config.model_copy(update={"training": training})
    original = UnitStore(tmp_path / "tuning")
    extension = UnitStore(tmp_path / "custom_ext")
    bad_extension = UnitStore(tmp_path / "bad_ext")
    for unit in tuning.tuning_units(config):
        meta = {"lr": 0.01, "weight_decay": 0.0}
        original.write(
            unit,
            {
                "epochs": np.array([2, 4]),
                "validation": np.array([3.0, 2.0]),
                "train_value": np.array([2.0, 1.0]),
            },
            meta,
        )
        if unit.task in training.extension_tasks:
            values = np.array([3.0, 2.0, 1.0 if unit.task == "M1" else 4.0])
            arrays = {
                "epochs": np.array([2, 4, 6]),
                "validation": values,
                "train_value": np.array([2.0, 1.0, 0.5]),
            }
            extension.write(unit, arrays, meta)
            bad = dict(arrays)
            bad["train_value"] = np.array([2.0, 1.01, 0.5])
            bad_extension.write(unit, bad, meta)
    for unit in tuning.rho_units(config):
        arrays = {
            "epochs": np.array([2, 4]),
            "validation": np.array([4.0, 3.0]),
            "train_value": np.array([2.0, 1.0]),
        }
        extension.write(unit, arrays, {})
        bad_extension.write(unit, arrays, {})
    result = tuning.summarise(tmp_path / "tuning", config, ext_dir=tmp_path / "custom_ext")
    assert result["tuned"]["M1"]["epochs"] == 6
    assert result["boundary"]["M1"]
    assert result["tuned"]["M2"]["epochs"] == 4
    assert not result["boundary"]["M2"]
    assert result["boundary"]["A1"]
    assert result["tuned"]["A1"]["rho"] == 0.0
    best_unit = tuning.rho_units(config)[0]
    positive = UnitStore(tmp_path / "positive_ext")
    for unit in tuning.ext_units(config):
        arrays, meta = extension.read(unit)
        if unit == best_unit:
            arrays["validation"] = np.array([1.5, 1.0])
        positive.write(unit, arrays, meta)
    result = tuning.summarise(tmp_path / "tuning", config, ext_dir=tmp_path / "positive_ext")
    assert result["tuned"]["A1"]["rho"] == 0.001
    assert result["rho_table"][0.001]["value"] == 1.0
    assert result["boundary"]["A1"]
    with pytest.raises(ValueError, match="checkpoint mismatch in M1/1980/"):
        tuning.summarise(tmp_path / "tuning", config, ext_dir=tmp_path / "bad_ext")


def test_summary_refuses_missing_rho_unit(tmp_path: Path) -> None:
    config = load_config()
    training = config.training.model_copy(
        update={
            "epochs_grid": (2,),
            "lr_grid": (0.01,),
            "weight_decay_grid": (0.0,),
            "tuning_seeds": (0,),
            "extension_tasks": (),
        }
    )
    config = config.model_copy(update={"training": training})
    store = UnitStore(tmp_path / "tuning")
    for unit in tuning.tuning_units(config):
        store.write(
            unit,
            {"epochs": np.array([2]), "validation": np.array([1.0])},
            {"lr": 0.01, "weight_decay": 0.0},
        )
    with pytest.raises(ValueError, match="missing extended tuning unit"):
        tuning.summarise(tmp_path / "tuning", config)


def test_a1_gap_uses_rho_sibling(tmp_path: Path) -> None:
    config = load_config()
    data = config.model_dump(by_alias=True)
    data["training"]["tuned"]["A1"] = {"lr": 0.001, "weight_decay": 0.0, "epochs": 800, "rho": 0.01}
    config = StudyConfig.model_validate(data)
    store = UnitStore(tmp_path / "tuning_ext")
    for unit in tuning.rho_units(config):
        if unit.size == tasks.tuning_size(0.001, 0.0, 0.01):
            store.write(
                unit,
                {
                    "epochs": np.array([800]),
                    "validation": np.array([3.0]),
                    "train_value": np.array([1.0]),
                },
                {},
            )
    gap = evaluate.tuning_gap(config, tmp_path / "tuning", "A1")
    assert gap is not None and gap["gap"] == 2.0


def test_gap_uses_extended_sibling(tmp_path: Path) -> None:
    config = load_config()
    data = config.model_dump(by_alias=True)
    data["training"]["tuned"]["M1"] = {"lr": 0.001, "weight_decay": 0.0, "epochs": 1600}
    config = StudyConfig.model_validate(data)
    store = UnitStore(tmp_path / "tuning_ext")
    for unit in tuning.ext_units(config):
        if unit.task == "M1" and unit.size == tasks.tuning_size(0.001, 0.0):
            store.write(
                unit,
                {
                    "epochs": np.array([800, 1600]),
                    "validation": np.array([5.0, 3.0]),
                    "train_value": np.array([2.0, 1.0]),
                },
                {},
            )
    gap = evaluate.tuning_gap(config, tmp_path / "tuning", "M1")
    assert gap is not None and gap["gap"] == 2.0
