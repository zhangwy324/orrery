"""Checks every producer of a contract runs on what it produces (ROADMAP R2)."""

import tempfile
from pathlib import Path

from orrery.common.core import ConfigError, Contract, load_config


def check_round_trip(contract: Contract) -> None:
    """Raise ``AssertionError`` unless ``contract`` survives being stored and read back.

    It must read back equal from its JSON, write the same bytes again, and load equal
    through ``load_config`` (JSON text is YAML 1.2). Plain functions, so a box's tests can
    call them without a test framework of Common's choosing.
    """
    schema = type(contract)
    text = contract.model_dump_json()
    back = schema.model_validate_json(text)
    if back != contract:
        raise AssertionError(f"{schema.__name__} does not read back equal from its JSON")
    if back.model_dump_json() != text:
        raise AssertionError(f"{schema.__name__} does not write the same JSON twice")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "contract.yaml"
        path.write_text(text, encoding="utf-8")
        try:
            loaded = load_config(path, schema)
        except ConfigError as e:
            raise AssertionError(f"{schema.__name__} does not load through load_config: {e}") from e
        if loaded != contract:
            raise AssertionError(f"{schema.__name__} does not load equal through load_config")
