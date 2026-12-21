import collections
import enum
import json
import math
from collections.abc import Iterable, Mapping, MutableSequence, Sequence
from enum import StrEnum
from typing import Annotated, Any, NewType

import pytest
import typing_extensions
from pydantic import BaseModel, JsonValue, ValidationError

from orrery.common import (
    Contract,
    Derivation,
    FrozenJson,
    FrozenMap,
    Provenance,
    Unit,
    Value,
    escape_json_line_breaks,
    freeze_json,
    thaw_json,
)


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
    tags: tuple[str, ...] = ()
    note: str | None = None


def _sample() -> Sample:
    return Sample(
        name="tiny",
        layers=(Layer(width=64), Layer(width=128, kind=Kind.MOE)),
        scale=0.5,
        tags=("a", "b"),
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


_BREAKS = {"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"}


@pytest.mark.parametrize("indent", [None, 2])
def test_contract_json_writes_yaml_1_1_line_breaks_as_escapes(indent: int | None) -> None:
    text = "a\x85b\u2028c\u2029d"
    sample = Sample(name=text, layers=(), tags=(text,), note="\u2028")
    written = sample.model_dump_json(indent=indent)
    assert not any(char in written for char in _BREAKS)
    assert written.count("\\u0085") == 2 and written.count("\\u2028") == 3
    assert written.count("\\u2029") == 2
    assert json.loads(written) == json.loads(BaseModel.model_dump_json(sample, indent=indent))
    assert Sample.model_validate_json(written) == sample


def test_contract_json_without_yaml_1_1_line_breaks_is_pydantics_own() -> None:
    # Other non-ASCII text, and escapes already in the text, are written as before (NFR-1).
    sample = Sample(name='café ✓ \\u2028 \n\t"', layers=(Layer(width=1),), tags=("日本",))
    assert sample.model_dump_json() == BaseModel.model_dump_json(sample)
    assert "café ✓" in sample.model_dump_json()


def test_escaping_json_line_breaks_changes_only_those_characters() -> None:
    raw = json.dumps({"k\x85": "a\u2028b\u2029", "café": "\\u2028"}, ensure_ascii=False)
    escaped = escape_json_line_breaks(raw)
    assert escaped == raw.replace("\x85", "\\u0085").replace("\u2028", "\\u2028").replace(
        "\u2029", "\\u2029"
    )
    assert json.loads(escaped) == json.loads(raw)
    assert escape_json_line_breaks('{"café": 1}') == '{"café": 1}'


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


def _seconds(magnitude: float, formula: str | None = None) -> Value:
    derivation = None if formula is None else Derivation(formula=formula)
    return Value(
        magnitude=magnitude, unit=Unit.S, provenance=Provenance.MODELED, derivation=derivation
    )


def test_a_set_of_values_type_checks_and_keeps_one_of_each_equal_value() -> None:
    # Pyright checks this file: the set literal must type-check, not only run.
    values: set[Value] = {_seconds(1.0), _seconds(1.0), _seconds(2.0), _seconds(1.0, "a + b")}
    assert len(values) == 3
    assert _seconds(1.0, "a + b") in values
    assert _seconds(3.0) not in values


def test_a_subclass_hashes_over_its_own_fields_too() -> None:
    class Deep(Layer):
        depth: int

    assert hash(Deep(width=8, depth=1)) == hash(Deep(width=8, depth=1))
    assert hash(Deep(width=8, depth=1)) != hash(Deep(width=8, depth=2))


@pytest.mark.parametrize("width", ["64", True, 64.0])
def test_contract_does_not_coerce_into_an_int(width: object) -> None:
    with pytest.raises(ValidationError, match="width"):
        Layer(width=width)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValidationError, match="width"):
        Layer.model_validate_json(f'{{"width": {json.dumps(width)}}}')


def test_contract_does_not_coerce_a_number_into_a_string() -> None:
    with pytest.raises(ValidationError, match="name"):
        Sample.model_validate_json('{"name": 5, "layers": []}')


def test_contract_accepts_an_int_for_a_float() -> None:
    assert Sample(name="x", layers=(), scale=2).scale == 2.0


def test_contract_reads_arrays_as_tuples_and_strings_as_enums_from_json() -> None:
    sample = Sample.model_validate_json(
        '{"name": "x", "layers": [{"width": 8, "kind": "moe"}], "tags": ["a"]}'
    )
    assert sample.layers == (Layer(width=8, kind=Kind.MOE),)
    assert sample.tags == ("a",)


def test_contract_requires_an_enum_member_in_python() -> None:
    with pytest.raises(ValidationError, match="kind"):
        Layer(width=8, kind="moe")  # pyright: ignore[reportArgumentType]


def test_a_nested_contract_given_as_a_dict_in_python_is_parsed_strictly() -> None:
    layers: Any = ({"width": 8, "kind": Kind.MOE}, Layer(width=16))  # pyright refuses a dict
    sample = Sample(name="x", layers=layers)
    assert sample.layers == (Layer(width=8, kind=Kind.MOE), Layer(width=16))
    assert Sample.model_validate({"name": "x", "layers": layers}) == sample
    for bad in ({"width": "8"}, {"width": 8, "kind": "moe"}, {"width": 8, "depth": 1}):
        with pytest.raises(ValidationError, match=r"layers\.0\."):
            Sample(name="x", layers=(bad,))  # pyright: ignore[reportArgumentType]


class _Holder(Contract):
    layer: Layer


def test_a_subclass_instance_with_extra_fields_is_refused_for_a_contract_field() -> None:
    class Deep(Layer):
        depth: int

    with pytest.raises(ValidationError, match=r"layer\.depth"):
        _Holder(layer=Deep(width=8, depth=5))


def test_a_subclass_instance_without_extra_fields_is_read_as_the_declared_type() -> None:
    class Named(Layer):
        def label(self) -> str:
            return f"{self.kind}-{self.width}"

    holder = _Holder(layer=Named(width=8, kind=Kind.MOE))
    assert type(holder.layer) is Layer
    assert holder.layer == Layer(width=8, kind=Kind.MOE)
    assert _Holder.model_validate_json(holder.model_dump_json()) == holder


def test_an_instance_of_the_declared_type_is_kept_as_given() -> None:
    layer = Layer(width=8)
    assert _Holder(layer=layer).layer is layer


def test_from_json_data_parses_decoded_json_strictly() -> None:
    data: JsonValue = {"name": "x", "layers": [{"width": 8, "kind": "moe"}]}
    assert Sample.from_json_data(data).layers == (Layer(width=8, kind=Kind.MOE),)
    with pytest.raises(ValidationError, match="width"):
        Sample.from_json_data({"name": "x", "layers": [{"width": "8"}]})


class _Bag(Contract):
    counts: FrozenJson = None
    sizes: tuple[int, ...] = ()


@pytest.mark.parametrize("data", [{"counts": {1: 2}}, {"counts": {None: 2}}, {"sizes": {1, 2}}])
def test_from_json_data_rejects_data_that_is_not_json(data: object) -> None:
    # json.dumps would quietly turn these into {"1": 2}, {"null": 2}, or fail with TypeError.
    with pytest.raises(ValidationError):
        _Bag.from_json_data(data)  # pyright: ignore[reportArgumentType]


def test_from_json_data_reads_a_payload_in_its_frozen_form() -> None:
    frozen = freeze_json({"counts": {"a": [1, 2]}, "sizes": [3]})
    assert _Bag.from_json_data(frozen) == _Bag.from_json_data(thaw_json(frozen))
    assert _Bag.from_json_data(frozen).sizes == (3,)


class _Flag(enum.Flag):  # its members are iterable, but immutable
    A = 1
    B = 2


class _Plain(BaseModel):  # not frozen: a field of this type could change in place
    v: int = 0


type _ListAlias[T] = list[T]
type _Tree = int | tuple[_Tree, ...]  # recursive, and immutable
_Ints = NewType("_Ints", list[int])
_ExtensionsAlias = typing_extensions.TypeAliasType("_ExtensionsAlias", dict[str, int])  # noqa: UP040


def _define(annotation: Any, **namespace: Any) -> type[Contract]:
    """A Contract subclass with one field ``x`` of type ``annotation``."""
    return type("Probe", (Contract,), {"__annotations__": {"x": annotation}, **namespace})


@pytest.mark.parametrize(
    "annotation",
    [
        list[int],
        set[int],
        frozenset[int],
        dict[str, int],
        collections.deque[int],
        Sequence[int],
        MutableSequence[int],
        Mapping[str, int],
        JsonValue,
        tuple[list[int], ...],
        tuple[int, set[str]],
        list[int] | None,
        Annotated[dict[str, int], "note"],
        tuple[Annotated[list[int], "note"], ...],
        Iterable[int],
        _Plain,
        _ListAlias[int],
        _Ints,
        _ExtensionsAlias,
        FrozenMap[list[int]],  # read-only, but its values are not
    ],
)
def test_a_contract_with_a_mutable_field_type_is_refused_when_defined(annotation: Any) -> None:
    with pytest.raises(TypeError, match=r"Probe\.x has the mutable type"):
        _define(annotation)


@pytest.mark.parametrize(
    "annotation",
    [
        int,
        str,
        bytes,
        float,
        tuple[int, ...],
        tuple[str, int],
        tuple[Layer, ...] | None,
        Kind,
        Layer,
        _Tree,
        _Flag,
        FrozenJson,
        _Bag,  # a contract holding a JSON payload
        FrozenMap[int],
        FrozenMap[tuple[Layer, ...]],
        tuple[Annotated[int, list], ...],  # pydantic strips a top-level Annotated
        type[list],  # pyright: ignore[reportMissingTypeArgument]
    ],
)
def test_a_contract_with_immutable_field_types_is_accepted(annotation: Any) -> None:
    _define(annotation)


def test_a_subclass_cannot_add_a_mutable_field() -> None:
    with pytest.raises(TypeError, match=r"Child\.extra has the mutable type"):

        class Child(Layer):  # pyright: ignore[reportUnusedClass]
            extra: list[int] = []  # noqa: RUF012


def test_a_forward_reference_is_checked_once_it_resolves() -> None:
    class Later(Contract):
        x: "Pending"  # noqa: F821  # pyright: ignore[reportUndefinedVariable]

    with pytest.raises(TypeError, match=r"Later\.x has the mutable type"):
        Later.model_rebuild(_types_namespace={"Pending": list[int]})
