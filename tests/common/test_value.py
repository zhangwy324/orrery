import math
import pickle
import warnings

import pytest
from pydantic import JsonValue, ValidationError

from orrery.common import (
    MAX_DERIVATION_DEPTH,
    Contract,
    Derivation,
    FrozenMap,
    Provenance,
    Unit,
    UnitError,
    Value,
)


def _step_time() -> Value:
    compute = Value(magnitude=2.1, unit=Unit.S, provenance=Provenance.MODELED)
    comm = Value(
        magnitude=0.8,
        unit=Unit.S,
        provenance=Provenance.MODELED,
        derivation=Derivation(
            formula="bytes / bandwidth",
            inputs=FrozenMap(
                {
                    "bytes": Value(magnitude=40.0, unit=Unit.GB, provenance=Provenance.MODELED),
                    "bandwidth": Value(
                        magnitude=50.0, unit=Unit.GB_PER_S, provenance=Provenance.ASSUMED
                    ),
                }
            ),
            source="catalog: NVLink 4",
        ),
    )
    return Value(
        magnitude=2.9,
        unit=Unit.S,
        provenance=Provenance.MODELED,
        band=(2.6, 3.3),
        derivation=Derivation(
            formula="compute + comm", inputs=FrozenMap({"compute": compute, "comm": comm})
        ),
    )


def test_provenance_has_the_four_prd_labels() -> None:
    assert {p.value for p in Provenance} == {"measured", "modeled", "extrapolated", "assumed"}


def test_value_with_nested_derivations_round_trips_through_json() -> None:
    value = _step_time()
    back = Value.model_validate_json(value.model_dump_json())
    assert back == value
    assert back.derivation is not None
    assert value.derivation is not None
    assert back.derivation.inputs["comm"].derivation == value.derivation.inputs["comm"].derivation


def test_value_serializes_provenance_as_its_label() -> None:
    assert '"provenance":"modeled"' in _step_time().model_dump_json()


def test_equal_values_hash_equal_even_with_derivations() -> None:
    assert hash(_step_time()) == hash(_step_time())


def test_derivations_differing_in_an_input_are_not_equal() -> None:
    one = Value(magnitude=1, unit=Unit.S, provenance=Provenance.MODELED)
    two = Value(magnitude=2, unit=Unit.S, provenance=Provenance.MODELED)
    a = Derivation(formula="x", inputs=FrozenMap({"x": one}))
    b = Derivation(formula="x", inputs=FrozenMap({"x": two}))
    assert a != b


def test_value_rejects_an_unknown_unit_when_read() -> None:
    with pytest.raises(ValidationError, match="unit"):
        Value.model_validate_json('{"magnitude": 1.0, "unit": "secs", "provenance": "assumed"}')


def test_value_reads_its_unit_from_the_symbol() -> None:
    text = '{"magnitude": 1.0, "unit": "GB/s", "provenance": "assumed"}'
    assert Value.model_validate_json(text).unit is Unit.GB_PER_S


def test_value_rejects_a_unit_symbol_given_in_python() -> None:
    with pytest.raises(ValidationError, match="unit"):
        Value(magnitude=1.0, unit="s", provenance=Provenance.ASSUMED)  # pyright: ignore[reportArgumentType]


def test_value_rejects_an_unknown_provenance() -> None:
    with pytest.raises(ValidationError, match="provenance"):
        Value.model_validate_json('{"magnitude": 1.0, "unit": "s", "provenance": "guessed"}')


@pytest.mark.parametrize("magnitude", [math.inf, -math.inf, math.nan])
def test_value_rejects_a_non_finite_magnitude(magnitude: float) -> None:
    with pytest.raises(ValidationError, match="magnitude"):
        Value(magnitude=magnitude, unit=Unit.S, provenance=Provenance.MODELED)


@pytest.mark.parametrize("band", [(2.0, 2.5), (3.5, 4.0), (4.0, 2.0)])
def test_value_rejects_a_band_that_does_not_contain_the_magnitude(
    band: tuple[float, float],
) -> None:
    with pytest.raises(ValidationError, match="does not contain the magnitude"):
        Value(magnitude=3.0, unit=Unit.S, provenance=Provenance.MODELED, band=band)


def test_value_accepts_a_band_touching_the_magnitude() -> None:
    value = Value(magnitude=3.0, unit=Unit.S, provenance=Provenance.MODELED, band=(3.0, 3.0))
    assert value.band == (3.0, 3.0)


def test_value_rejects_a_non_finite_band() -> None:
    with pytest.raises(ValidationError, match="band edges must be finite"):
        Value(magnitude=3.0, unit=Unit.S, provenance=Provenance.MODELED, band=(0.0, math.inf))


def test_value_rejects_unknown_fields_nested_in_a_derivation() -> None:
    data: JsonValue = {
        "magnitude": 1.0,
        "unit": "s",
        "provenance": "modeled",
        "derivation": {
            "formula": "x",
            "inputs": {"x": {"magnitude": 1.0, "unit": "s", "provenance": "modeled", "u": 1}},
        },
    }
    with pytest.raises(ValidationError, match=r"derivation\.inputs\.x\.u"):
        Value.from_json_data(data)


def test_value_to_converts_magnitude_and_band_and_keeps_the_rest() -> None:
    value = _step_time()
    in_ms = value.to(Unit.MS)
    assert in_ms.unit is Unit.MS
    assert in_ms.magnitude == pytest.approx(2900.0)
    assert in_ms.band == pytest.approx((2600.0, 3300.0))
    assert in_ms.provenance is value.provenance
    assert in_ms.derivation == value.derivation


def test_value_to_rejects_another_dimension() -> None:
    with pytest.raises(UnitError, match="cannot convert"):
        _step_time().to(Unit.GB)


def test_value_is_a_contract() -> None:
    assert isinstance(_step_time(), Contract)


def _chain(depth: int) -> Value:
    value = Value(magnitude=1.0, unit=Unit.S, provenance=Provenance.MODELED)
    for _ in range(depth):
        value = Value(
            magnitude=1.0,
            unit=Unit.S,
            provenance=Provenance.MODELED,
            derivation=Derivation(formula="prev", inputs=FrozenMap({"prev": value})),
        )
    return value


def test_derivations_up_to_the_depth_limit_round_trip_through_json() -> None:
    value = _chain(MAX_DERIVATION_DEPTH)
    assert Value.model_validate_json(value.model_dump_json()) == value


def test_derivations_deeper_than_the_limit_are_rejected() -> None:
    with pytest.raises(ValidationError, match="nest more than"):
        _chain(MAX_DERIVATION_DEPTH + 1)


def test_derivations_deeper_than_the_limit_are_rejected_when_read() -> None:
    text = _chain(MAX_DERIVATION_DEPTH).model_dump_json()
    deeper = (
        '{"magnitude":1.0,"unit":"s","provenance":"modeled","derivation":{"formula":"p","inputs":{"p":'
        + text
        + "}}}"
    )
    with pytest.raises(ValidationError, match="nest more than"):
        Value.model_validate_json(deeper)


def test_equal_derivations_serialize_to_the_same_bytes_whatever_the_input_order() -> None:
    a = Value(magnitude=1.0, unit=Unit.S, provenance=Provenance.MODELED)
    b = Value(magnitude=2.0, unit=Unit.S, provenance=Provenance.MODELED)
    ab = Derivation(formula="a + b", inputs=FrozenMap({"a": a, "b": b}))
    ba = Derivation(formula="a + b", inputs=FrozenMap({"b": b, "a": a}))
    assert ab == ba
    assert hash(ab) == hash(ba)
    assert ab.model_dump_json() == ba.model_dump_json()


def test_a_derivations_inputs_cannot_be_changed_in_place() -> None:
    value = _step_time()
    assert value.derivation is not None
    extra = Value(magnitude=1.0, unit=Unit.S, provenance=Provenance.MODELED)
    with pytest.raises(TypeError, match="does not support item assignment"):
        value.derivation.inputs["extra"] = extra  # pyright: ignore[reportIndexIssue]
    with pytest.raises(TypeError, match="does not support item deletion"):
        del value.derivation.inputs["comm"]  # pyright: ignore[reportIndexIssue]
    assert value == _step_time()


def test_value_with_nested_derivations_round_trips_through_pickle() -> None:
    value = _step_time()
    back = pickle.loads(pickle.dumps(value))
    assert back == value
    assert hash(back) == hash(value)
    assert back.derivation is not None
    assert isinstance(back.derivation.inputs, FrozenMap)
    assert back.model_dump_json() == value.model_dump_json()


def test_a_pickled_derivation_keeps_its_depth_limit() -> None:
    deepest = pickle.loads(pickle.dumps(_chain(MAX_DERIVATION_DEPTH)))
    with pytest.raises(ValidationError, match="nest more than"):
        Value(
            magnitude=1.0,
            unit=Unit.S,
            provenance=Provenance.MODELED,
            derivation=Derivation(formula="prev", inputs=FrozenMap({"prev": deepest})),
        )


def test_a_derivation_reads_its_inputs_back_as_a_frozen_map() -> None:
    back = Value.model_validate_json(_step_time().model_dump_json())
    assert back.derivation is not None
    assert isinstance(back.derivation.inputs, FrozenMap)


def test_a_derivation_takes_its_inputs_as_a_frozen_map_not_a_dict() -> None:
    x = Value(magnitude=1.0, unit=Unit.S, provenance=Provenance.MODELED)
    with pytest.raises(ValidationError, match="instance of FrozenMap"):
        Derivation(formula="x", inputs={"x": x})  # pyright: ignore[reportArgumentType]


def test_a_derivation_parses_the_values_in_its_inputs() -> None:
    with pytest.raises(ValidationError, match=r"inputs\.x"):
        Derivation(formula="x", inputs=FrozenMap({"x": 1.0}))  # pyright: ignore[reportArgumentType]


def test_a_derivation_defaults_to_no_inputs() -> None:
    assert Derivation(formula="catalogue value").inputs == {}


def test_a_derivation_writes_its_default_inputs_into_its_json_schema_without_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        schema = Derivation.model_json_schema()
    default = schema["$defs"]["Derivation"]["properties"]["inputs"]["default"]
    assert default == {}
    assert default == Derivation(formula="x").model_dump(mode="json")["inputs"]
