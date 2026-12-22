import math
import pickle
from enum import StrEnum
from typing import Any, cast

import pytest
from pydantic import ValidationError

from orrery.common import (
    Contract,
    FrozenJson,
    FrozenMap,
    HuggingFaceModel,
    RunId,
    RunRecord,
    check_round_trip,
    freeze_json,
    thaw_json,
)


class _Payload(Contract):
    data: FrozenJson = None


def test_freezing_turns_objects_into_frozen_maps_and_arrays_into_tuples() -> None:
    frozen = freeze_json({"a": [1, {"b": [True, None]}], "c": "x", "d": 1.5})
    assert isinstance(frozen, FrozenMap)
    inner = frozen["a"]
    assert inner == (1, FrozenMap({"b": (True, None)}))
    assert isinstance(inner, tuple) and isinstance(inner[1], FrozenMap)
    assert isinstance(inner[1]["b"], tuple)


def test_a_payload_field_parses_plain_json_data_given_in_python() -> None:
    data: Any = {"z": [1, 2], "a": {"k": "v"}}  # pyright wants the frozen form
    assert _Payload(data=data).data == freeze_json(data)
    assert _Payload.model_validate({"data": data}).data == freeze_json(data)


def test_a_frozen_payload_is_kept_by_freezing_again() -> None:
    frozen = freeze_json({"a": [1, 2]})
    assert freeze_json(frozen) == frozen
    assert _Payload(data=frozen).data == frozen


def test_a_payload_cannot_be_changed_in_place() -> None:
    payload = _Payload(data=freeze_json({"a": [1]}))
    data: Any = payload.data
    with pytest.raises(TypeError):
        data["a"] = 2
    with pytest.raises(TypeError):
        data["a"][0] = 2
    with pytest.raises(AttributeError):
        data["a"].append(2)


def test_payloads_differing_only_in_key_order_serialize_to_the_same_bytes() -> None:
    a = _Payload(data=freeze_json({"b": 1, "a": {"y": 2, "x": 3}}))
    b = _Payload(data=freeze_json({"a": {"x": 3, "y": 2}, "b": 1}))
    assert a == b and hash(a) == hash(b)
    assert a.model_dump_json() == b.model_dump_json() == '{"data":{"a":{"x":3,"y":2},"b":1}}'


def test_payloads_parsed_from_json_in_different_key_orders_are_equal() -> None:
    a = _Payload.model_validate_json('{"data": {"b": [1, 2], "a": null}}')
    b = _Payload.model_validate_json('{"data": {"a": null, "b": [1, 2]}}')
    assert a == b
    assert a.model_dump_json() == b.model_dump_json()
    assert a.data == freeze_json({"a": None, "b": [1, 2]})


_SAMPLES: list[object] = [None, True, 0, -3, 2.5, "", "x", [], {}, [[{}]]]


@pytest.mark.parametrize("data", _SAMPLES)
def test_a_payload_round_trips_through_json(data: object) -> None:
    check_round_trip(_Payload(data=freeze_json(data)))


def test_a_payload_keeps_infinity_and_nan() -> None:
    back = _Payload.model_validate_json(
        _Payload(data=freeze_json([math.inf, math.nan])).model_dump_json()
    )
    assert isinstance(back.data, tuple)
    assert back.data[0] == math.inf
    nan = back.data[1]
    assert isinstance(nan, float) and math.isnan(nan)


def test_a_payload_keeps_bools_ints_and_floats_apart() -> None:
    frozen = freeze_json([True, 1, 1.0])
    assert isinstance(frozen, tuple)
    assert [type(v) for v in frozen] == [bool, int, float]
    back = _Payload.model_validate_json(_Payload(data=frozen).model_dump_json()).data
    assert isinstance(back, tuple)
    assert [type(v) for v in back] == [bool, int, float]


class _Colour(StrEnum):
    RED = "red"


class _Name(str):
    pass


def _contains_itself() -> list[object]:
    loop: list[object] = []
    loop.append(loop)
    return loop


@pytest.mark.parametrize(
    ("data", "where"),
    [
        ({1, 2}, r"\(top level\): a set value"),
        ({"a": {1: "x"}}, r"\(top level\)\.a: key 1 is not a string"),
        ({"a": [0, _Colour.RED]}, r"\(top level\)\.a\[1\]: a _Colour value"),
        ([_Name("x")], r"\(top level\)\[0\]: a _Name value"),
        ({"a": object()}, r"\(top level\)\.a: a object value"),
        ({"a": b"x"}, r"\(top level\)\.a: a bytes value"),
        (_contains_itself(), r"\(top level\)\[0\]: a value that contains itself"),
    ],
)
def test_data_that_is_not_json_is_refused_where_it_is(data: object, where: str) -> None:
    with pytest.raises(ValueError, match=where):
        freeze_json(data)
    with pytest.raises(ValidationError, match=where):
        _Payload.model_validate({"data": data})


def test_the_error_for_data_that_is_not_json_survives_pickling() -> None:
    with pytest.raises(ValueError) as caught:
        freeze_json({"a": [b"x"]})
    back = pickle.loads(pickle.dumps(caught.value))
    assert type(back) is type(caught.value)
    assert str(back) == str(caught.value) == "(top level).a[0]: a bytes value has no JSON form"


def test_a_value_repeated_without_a_loop_is_accepted() -> None:
    shared = [1]
    assert freeze_json([shared, shared]) == ((1,), (1,))


def test_thawing_gives_back_plain_dicts_and_lists() -> None:
    data = {"a": [1, {"b": [None]}], "c": "x"}
    thawed = thaw_json(freeze_json(data))
    assert thawed == data
    assert isinstance(thawed, dict)
    assert isinstance(thawed["a"], list) and isinstance(thawed["a"][1], dict)


def test_a_payload_field_has_a_json_schema() -> None:
    assert "data" in _Payload.model_json_schema()["properties"]


def test_a_run_record_config_given_in_any_key_order_writes_the_same_record() -> None:
    def record(config: object) -> str:
        return RunRecord.capture(RunId("run-1"), 0, freeze_json(config)).model_dump_json()

    assert record({"model": "tiny", "tokens": 1}) == record({"tokens": 1, "model": "tiny"})


def test_a_hugging_face_config_is_stored_with_its_keys_sorted() -> None:
    model = HuggingFaceModel(config=freeze_json({"vocab_size": 8, "hidden_size": 4}))
    assert isinstance(model.config, FrozenMap)
    assert list(model.config) == ["hidden_size", "vocab_size"]


def test_a_frozen_map_with_a_non_string_key_is_refused() -> None:
    bad: object = FrozenMap(cast("dict[str, str]", {1: "x"}))  # possible at runtime
    with pytest.raises(ValueError, match=r"\(top level\)\.b: key 1 is not a string"):
        freeze_json({"a": 1, "b": bad})
    with pytest.raises(ValueError, match="key 1 is not a string"):
        freeze_json(bad)


def test_a_payload_dumps_to_plain_dicts_and_lists_in_python_mode() -> None:
    dumped: Any = _Payload(data=freeze_json({"a": [1, {"b": 2}]})).model_dump()
    assert dumped == {"data": {"a": [1, {"b": 2}]}}
    assert type(dumped["data"]) is dict
    assert type(dumped["data"]["a"]) is list
    assert type(dumped["data"]["a"][1]) is dict
