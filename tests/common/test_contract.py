import math
from enum import StrEnum

import pytest
from pydantic import ValidationError

from orrery.common import Contract


class Kind(StrEnum):
    DENSE = "dense"
    MOE = "moe"


class Layer(Contract):
    width: int
    kind: Kind = Kind.DENSE


class Sample(Contract):
    name: str
    layers: tuple[Layer, ...]
    scale: float = 1.0
    tags: frozenset[str] = frozenset()
    note: str | None = None


def _sample() -> Sample:
    return Sample(
        name="tiny",
        layers=(Layer(width=64), Layer(width=128, kind=Kind.MOE)),
        scale=0.5,
        tags=frozenset({"a", "b"}),
    )


def test_contract_round_trips_through_json_to_an_equal_value() -> None:
    sample = _sample()
    assert Sample.model_validate_json(sample.model_dump_json()) == sample


def test_contract_round_trip_keeps_infinity_and_nan() -> None:
    sample = Sample(name="x", layers=(), scale=math.inf)
    back = Sample.model_validate_json(sample.model_dump_json())
    assert back.scale == math.inf
    nan = Sample.model_validate_json(Sample(name="x", layers=(), scale=math.nan).model_dump_json())
    assert math.isnan(nan.scale)


def test_contract_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        Layer.model_validate({"width": 64, "widht": 32})


def test_contract_rejects_wrong_types() -> None:
    with pytest.raises(ValidationError, match="width"):
        Layer.model_validate({"width": "wide"})


def test_contract_rejects_missing_required_fields() -> None:
    with pytest.raises(ValidationError, match="width"):
        Layer.model_validate({})


def test_contract_cannot_be_changed_after_construction() -> None:
    layer = Layer(width=64)
    with pytest.raises(ValidationError, match="frozen"):
        layer.width = 32  # pyright: ignore[reportAttributeAccessIssue]


def test_equal_contracts_hash_equal() -> None:
    assert hash(_sample()) == hash(_sample())
