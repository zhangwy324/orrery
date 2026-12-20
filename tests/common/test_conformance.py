import math
from typing import Any

import pytest
from pydantic import field_serializer

from orrery.common import Contract, check_round_trip


class _Ok(Contract):
    name: str
    sizes: tuple[int, ...] = ()
    scale: float = 1.0


def test_a_contract_that_round_trips_passes() -> None:
    check_round_trip(_Ok(name="1e3", sizes=(1, 2), scale=0.5))


def test_a_contract_that_does_not_read_back_equal_fails() -> None:
    with pytest.raises(AssertionError, match="does not read back equal"):
        check_round_trip(_Ok(name="x", scale=math.nan))


_calls = 0


class _Drifting(Contract):
    name: str

    @field_serializer("name")
    def _count(self, name: str) -> str:
        global _calls
        _calls += 1
        return f"{name}{_calls}"

    def __eq__(self, other: Any) -> bool:
        return isinstance(other, _Drifting)

    __hash__ = Contract.__hash__


def test_a_contract_that_writes_different_json_twice_fails() -> None:
    with pytest.raises(AssertionError, match="does not write the same JSON twice"):
        check_round_trip(_Drifting(name="x"))


def test_a_contract_that_loads_differently_through_load_config_fails() -> None:
    # PyYAML reads U+0085 (NEL) as a line break, even inside a quoted JSON string.
    with pytest.raises(AssertionError, match="does not load equal through load_config"):
        check_round_trip(_Ok(name="a\x85b"))


def test_a_contract_that_does_not_load_through_load_config_fails() -> None:
    # Infinity reads back from JSON (T7-D14) but is not a YAML 1.2 number.
    with pytest.raises(AssertionError, match="does not load through load_config"):
        check_round_trip(_Ok(name="x", scale=math.inf))
