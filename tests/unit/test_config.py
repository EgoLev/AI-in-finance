"""Configuration completeness, immutability and exact-byte hashing."""

import copy
import hashlib
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from aatc.config import Protocol, load_protocol, protocol_sha256

pytestmark = pytest.mark.unit


def test_protocol_schema_and_immutability():
    config = load_protocol()
    assert config.assets == ("SPY", "IEF", "GLD", "SHY")
    if config.frozen:
        assert config.training.lambda_ in config.training.lambda_grid
        for name in type(config.training.epochs).model_fields:
            if name not in config.models.excluded:
                assert getattr(config.training.epochs, name) in config.training.epoch_grid
                assert getattr(config.training.optimizers, name) is not None
    else:
        assert config.training.lambda_ is None
    assert config.data.cutoff.isoformat() == "2026-11-13"
    assert config.features.mom_windows == (21, 63, 126)
    with pytest.raises(ValidationError, match="frozen"):
        config.data.cutoff = config.data.start


@pytest.mark.parametrize("section", [None, "data", "training", "models"])
@pytest.mark.parametrize("mutation", ["unknown", "missing"])
def test_unknown_and_missing_keys_fail(section, mutation):
    raw = yaml.safe_load(Path("configs/protocol.yaml").read_text(encoding="utf-8"))
    target = raw if section is None else raw[section]
    if mutation == "unknown":
        target["unknown"] = 1
    else:
        target.pop(next(iter(target)))
    with pytest.raises(ValidationError):
        Protocol.model_validate(raw)


def test_invalid_designs_rejected():
    raw = load_protocol().model_dump(by_alias=True)
    for section, key, value in [
        ("data", "cutoff", "2000-01-01"),
        ("schedule", "primary_weekday", 5),
        ("training", "dtype", "float32"),
        ("calibration", "dev_end", "2013-12-31"),
    ]:
        invalid = copy.deepcopy(raw)
        invalid[section][key] = value
        with pytest.raises(ValidationError):
            Protocol.model_validate(invalid)
    raw["frozen"] = True
    raw["training"]["lambda"] = None
    with pytest.raises(ValidationError, match="calibrated"):
        Protocol.model_validate(raw)


def test_raw_byte_hash(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_bytes(b"a: 1\r\n")
    assert protocol_sha256(path) == hashlib.sha256(b"a: 1\r\n").hexdigest()
    original = protocol_sha256(path)
    path.write_bytes(b"a: 1\n")
    assert protocol_sha256(path) != original
