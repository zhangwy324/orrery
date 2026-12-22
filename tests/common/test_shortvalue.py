import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError

from orrery.common import (
    ConfigError,
    Derivation,
    Provenance,
    TimeValue,
    TokensValue,
    TrainingJobRequest,
    TrainingTargetRequest,
    Unit,
    Value,
    load_config,
    short_form,
)


def _value(magnitude: float, unit: Unit) -> Value:
    return Value(magnitude=magnitude, unit=unit, provenance=Provenance.ASSUMED)


def _load(tmp_path: Path, side: str, field: str, text: str) -> TrainingJobRequest:
    path = tmp_path / "request.yaml"
    path.write_text(f"{side}:\n  {field}: {text}\n", encoding="utf-8")
    return load_config(path, TrainingJobRequest)


@pytest.mark.parametrize(
    ("side", "field", "short", "full"),
    [
        ("target", "time_limit", "24 h", "{magnitude: 24, unit: h, provenance: assumed}"),
        ("proxy", "time_budget", "90 min", "{magnitude: 90, unit: min, provenance: assumed}"),
        *(
            (
                side,
                "training_tokens",
                "1.5e13 tokens",
                "{magnitude: 15000000000000, unit: tokens, provenance: assumed}",
            )
            for side in ("target", "proxy")
        ),
    ],
)
def test_a_request_file_may_give_a_quantity_in_short(
    side: str, field: str, short: str, full: str, tmp_path: Path
) -> None:
    request = _load(tmp_path, side, field, short)
    assert request == _load(tmp_path, side, field, full)
    assert getattr(getattr(request, side), field).provenance is Provenance.ASSUMED
    assert TrainingJobRequest.model_validate_json(request.model_dump_json()) == request


@pytest.mark.parametrize(
    ("text", "magnitude", "unit"),
    [
        ("24h", 24, Unit.H),
        ("24  h", 24, Unit.H),
        ("'24 h'", 24, Unit.H),
        ("1.5 d", 1.5, Unit.D),
        (".5 d", 0.5, Unit.D),
        ("+2. d", 2, Unit.D),
        ("1E+3 ms", 1000, Unit.MS),
        ("25e-1 us", 2.5, Unit.US),
        ("7 ns", 7, Unit.NS),
        ("30 s", 30, Unit.S),
    ],
)
def test_a_short_time_is_a_number_and_a_unit(
    text: str, magnitude: float, unit: Unit, tmp_path: Path
) -> None:
    request = _load(tmp_path, "target", "time_limit", text)
    assert request.target.time_limit == _value(magnitude, unit)


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("24", "24"),
        ("1.5", "1.5"),
        ("true", "True"),
        ("h", "'h'"),
        ("''", "''"),
        ("24 hours", "'24 hours'"),
        ("24 H", "'24 H'"),
        ("24 GB", "'24 GB'"),
        ("24 tokens", "'24 tokens'"),
        ("1:30:00", "'1:30:00'"),
        ("1 d 12 h", "'1 d 12 h'"),
        ("1,400 d", "'1,400 d'"),
        ("1_400 d", "'1_400 d'"),
        ("inf h", "'inf h'"),
        ("'24 h '", "'24 h '"),
        ("\u0662\u0664 h", "'\u0662\u0664 h'"),
    ],
)
def test_a_time_that_is_not_a_number_and_a_unit_is_refused_with_how_to_write_it(
    text: str, found: str, tmp_path: Path
) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, "target", "time_limit", text)
    assert caught.value.problems == [
        "target.time_limit: write a time as a number and its unit (ns, us, ms, s, min, h, d), "
        f"such as 24 h, not {found}"
    ]


@pytest.mark.parametrize("text", ["15000", "15 trillion tokens", "15e12", "24 h", "5 tokens/s"])
def test_a_token_count_that_is_not_a_number_and_tokens_is_refused(
    text: str, tmp_path: Path
) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, "proxy", "training_tokens", text)
    (problem,) = caught.value.problems
    assert problem.startswith(
        "proxy.training_tokens: write a token count as a number and its unit (tokens), such as "
        "1.5e13 tokens, not "
    )


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("0 h", "target: time limit must be positive"),
        ("-1 h", "target: time limit must be positive"),
        ("1e400 h", "target.time_limit: '1e400 h' is too large"),
        ("[24, h]", "target.time_limit: Input should be an object"),
    ],
)
def test_a_time_limit_out_of_range_or_of_another_shape_is_refused(
    text: str, problem: str, tmp_path: Path
) -> None:
    with pytest.raises(ConfigError, match=re.escape(problem)):
        _load(tmp_path, "target", "time_limit", text)


def test_the_full_form_keeps_its_provenance_and_band(tmp_path: Path) -> None:
    full = "{magnitude: 24, unit: h, provenance: modeled, band: [20, 30]}"
    assert _load(tmp_path, "target", "time_limit", full).target.time_limit == Value(
        magnitude=24, unit=Unit.H, provenance=Provenance.MODELED, band=(20, 30)
    )


def test_the_full_form_keeps_its_derivation(tmp_path: Path) -> None:
    derivation = "{formula: a + a, inputs: {a: {magnitude: 12, unit: h, provenance: assumed}}}"
    full = f"{{magnitude: 24, unit: h, provenance: modeled, derivation: {derivation}}}"
    limit = _load(tmp_path, "target", "time_limit", full).target.time_limit
    assert limit is not None and limit.derivation is not None
    assert limit.derivation.inputs["a"] == _value(12, Unit.H)
    request = TrainingJobRequest(target=TrainingTargetRequest(time_limit=limit))
    assert TrainingJobRequest.model_validate_json(request.model_dump_json()) == request


@pytest.mark.parametrize(
    ("full", "problems"),
    [
        (
            "{magnitude: '24', unit: hour, provenance: assumed, per: day}",
            ["magnitude: Input should be a valid number", "unit: Input should be", "per: Extra"],
        ),
        ("{magnitude: 24}", ["unit: Field required", "provenance: Field required"]),
        ("{magnitude: 24, unit: h, provenance: assumed, band: [1, 2]}", [" band (1.0, 2.0)"]),
    ],
)
def test_each_problem_of_the_full_form_is_named_by_its_field(
    full: str, problems: list[str], tmp_path: Path
) -> None:
    with pytest.raises(ConfigError) as caught:
        _load(tmp_path, "target", "time_limit", full)
    assert len(caught.value.problems) == len(problems)
    for found, expected in zip(caught.value.problems, problems, strict=True):
        assert re.match(r"target\.time_limit[.:]" + re.escape(expected), found)


def test_a_request_built_in_python_takes_the_short_form_too() -> None:
    target = TrainingTargetRequest.model_validate({"time_limit": "24 h"})
    assert target == TrainingTargetRequest(time_limit=_value(24, Unit.H))
    with pytest.raises(ValidationError, match="write a time"):
        TrainingTargetRequest.model_validate({"time_limit": 24})


def test_a_full_form_given_in_python_is_parsed_as_strictly_as_any_value() -> None:
    full = {"magnitude": 24, "unit": Unit.H, "provenance": Provenance.ASSUMED}
    target = TrainingTargetRequest.model_validate({"time_limit": full})
    assert target.time_limit == _value(24, Unit.H)
    with pytest.raises(ValidationError, match="instance of Unit"):
        TrainingTargetRequest.model_validate({"time_limit": {**full, "unit": "h"}})


@pytest.mark.parametrize("field", ["time_limit", "training_tokens"])
def test_the_json_schema_of_a_request_allows_the_short_form(field: str) -> None:
    schema: dict[str, Any] = TrainingTargetRequest.model_json_schema()
    assert {"type": "string"} in schema["properties"][field]["anyOf"]


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (_value(24, Unit.H), "24 h"),
        (_value(1.5, Unit.D), "1.5 d"),
        (_value(1e-7, Unit.D), "1e-7 d"),
        (_value(1e-10, Unit.D), "1e-10 d"),
        (_value(1234567, Unit.S), "1234567 s"),
        (_value(0.1 + 0.2, Unit.S), "0.30000000000000004 s"),
        (_value(1.5e13, Unit.TOKENS), "1.5e13 tokens"),
        (_value(1.23456789e25, Unit.TOKENS), "1.23456789e25 tokens"),
    ],
)
def test_the_short_form_of_a_value_reads_back_as_it(value: Value, text: str) -> None:
    assert short_form(value) == text
    field = TimeValue if value.unit is not Unit.TOKENS else TokensValue
    assert TypeAdapter[Value](field).validate_python(text) == value


@pytest.mark.parametrize(
    "value",
    [
        Value(magnitude=24, unit=Unit.H, provenance=Provenance.MODELED),
        Value(magnitude=24, unit=Unit.H, provenance=Provenance.ASSUMED, band=(20, 30)),
        Value(
            magnitude=24,
            unit=Unit.H,
            provenance=Provenance.ASSUMED,
            derivation=Derivation(formula="a day"),
        ),
    ],
)
def test_a_value_the_short_form_would_lose_part_of_has_none(value: Value) -> None:
    assert short_form(value) is None
