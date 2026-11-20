"""The protocol schema is complete, immutable, and rejects misspelled parameters."""

from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from aatc import ASSETS, SLEEVES
from aatc.config import Protocol, load_protocol, protocol_sha256

pytestmark = pytest.mark.unit


def test_valid_file_loads(protocol_path: Path) -> None:
    protocol = load_protocol(protocol_path)
    assert protocol.assets == ASSETS
    assert protocol.sleeves_order == SLEEVES
    assert protocol.data.start == date(2005, 1, 1)
    assert protocol.training.lambda_ is None
    assert protocol.training.epochs.linear is None
    assert protocol.model_dump(by_alias=True)["training"]["lambda"] is None


def test_unknown_and_missing_keys_fail_at_every_level(protocol_path: Path) -> None:
    mapping = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))

    def visit(node: dict, path: tuple[str, ...]) -> None:
        bad = deepcopy(mapping)
        target = bad
        for part in path:
            target = target[part]
        target["unexpected_key"] = 0
        with pytest.raises(ValidationError, match="extra_forbidden"):
            Protocol.model_validate(bad)
        for key, value in node.items():
            bad = deepcopy(mapping)
            target = bad
            for part in path:
                target = target[part]
            del target[key]
            with pytest.raises(ValidationError, match="missing"):
                Protocol.model_validate(bad)
            if isinstance(value, dict):
                visit(value, (*path, key))

    visit(mapping, ())


def test_frozen_models_and_collections(protocol_path: Path) -> None:
    protocol = load_protocol(protocol_path)
    with pytest.raises(ValidationError, match="frozen_instance"):
        protocol.frozen = True
    with pytest.raises(ValidationError, match="frozen_instance"):
        protocol.training.lr = 1.0
    assert isinstance(protocol.training.seeds, tuple)


@pytest.mark.parametrize("key", ["assets", "sleeves_order"])
def test_fixed_orderings_are_validated(protocol_path: Path, key: str) -> None:
    mapping = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))
    mapping[key].reverse()
    with pytest.raises(ValidationError, match="ordering"):
        Protocol.model_validate(mapping)


def test_protocol_is_verbatim_appendix_a(protocol_path: Path) -> None:
    document = (protocol_path.parent.parent / "docs" / "PROTOCOL.md").read_text(encoding="utf-8")
    appendix = document.split("```yaml\n", 1)[1].split("```", 1)[0]
    assert protocol_path.read_bytes() == appendix.encode("utf-8")


def test_sha256_hashes_raw_bytes(tmp_path: Path) -> None:
    path = tmp_path / "bytes.yaml"
    path.write_bytes(b"abc")
    assert protocol_sha256(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
