import copy
import pickle
from typing import Any

import pytest
from pydantic import Field, ValidationError

from orrery.common import Contract, FrozenMap


class _Counts(Contract):
    counts: FrozenMap[int] = Field(default_factory=FrozenMap)


def test_a_frozen_map_iterates_in_name_order() -> None:
    m = FrozenMap({"b": 2, "c": 3, "a": 1})
    assert list(m) == ["a", "b", "c"]
    assert list(m.items()) == [("a", 1), ("b", 2), ("c", 3)]


def test_a_frozen_map_reads_like_a_mapping() -> None:
    m = FrozenMap({"a": 1})
    assert m["a"] == 1
    assert m.get("z") is None
    assert "a" in m
    assert len(m) == 1
    with pytest.raises(KeyError):
        m["z"]


def test_a_frozen_map_equals_any_mapping_with_the_same_items_whatever_their_order() -> None:
    assert FrozenMap({"a": 1, "b": 2}) == FrozenMap({"b": 2, "a": 1})
    assert FrozenMap({"a": 1, "b": 2}) == {"b": 2, "a": 1}
    assert FrozenMap({"a": 1}) != FrozenMap({"a": 2})
    assert FrozenMap({"a": 1}) != FrozenMap({"b": 1})


def test_equal_frozen_maps_hash_equal() -> None:
    assert hash(FrozenMap({"a": 1, "b": 2})) == hash(FrozenMap({"b": 2, "a": 1}))
    assert len({FrozenMap({"a": 1, "b": 2}), FrozenMap({"b": 2, "a": 1})}) == 1


def test_a_frozen_map_with_an_unhashable_value_does_not_hash() -> None:
    with pytest.raises(TypeError, match="unhashable"):
        hash(FrozenMap({"a": [1]}))


def test_a_frozen_map_cannot_be_changed() -> None:
    m = FrozenMap({"a": 1})
    with pytest.raises(TypeError, match="does not support item assignment"):
        m["b"] = 2  # pyright: ignore[reportIndexIssue]
    with pytest.raises(TypeError, match="does not support item deletion"):
        del m["a"]  # pyright: ignore[reportIndexIssue]
    for method in ("update", "pop", "popitem", "clear", "setdefault"):
        assert not hasattr(m, method)
    with pytest.raises(AttributeError):
        m.extra = 1  # pyright: ignore[reportAttributeAccessIssue]
    assert m == {"a": 1}


def test_a_frozen_map_does_not_change_with_the_mapping_it_was_made_from() -> None:
    source = {"a": 1}
    m = FrozenMap(source)
    source["b"] = 2
    assert m == {"a": 1}


def test_a_frozen_map_defaults_to_empty() -> None:
    assert FrozenMap[int]() == {}
    assert len(FrozenMap[int]()) == 0


@pytest.mark.parametrize("protocol", range(pickle.HIGHEST_PROTOCOL + 1))
def test_a_frozen_map_round_trips_through_pickle(protocol: int) -> None:
    m = FrozenMap({"b": 2, "a": 1})
    back: FrozenMap[int] = pickle.loads(pickle.dumps(m, protocol=protocol))
    assert type(back) is FrozenMap
    assert back == m
    assert list(back) == ["a", "b"]


def test_a_frozen_map_deep_copies_equal() -> None:
    m = FrozenMap({"a": (1, 2)})
    assert copy.deepcopy(m) == m


def test_a_frozen_map_of_a_narrower_value_type_is_a_frozen_map_of_a_wider_one() -> None:
    # Checked by pyright: FrozenMap is covariant in its value type, like Mapping.
    narrow = FrozenMap({"a": 1})
    wide: FrozenMap[float] = narrow
    assert wide == narrow


def test_a_frozen_map_field_without_a_value_type_is_refused() -> None:
    with pytest.raises(TypeError, match="must name its value type"):

        class _Bare(Contract):  # pyright: ignore[reportUnusedClass]
            counts: FrozenMap  # pyright: ignore[reportMissingTypeArgument]


def test_a_frozen_map_shows_its_items() -> None:
    assert repr(FrozenMap({"b": 2, "a": 1})) == "FrozenMap({'a': 1, 'b': 2})"


def test_a_frozen_map_field_is_written_as_a_json_object_sorted_by_name() -> None:
    record = _Counts(counts=FrozenMap({"b": 2, "a": 1}))
    assert record.model_dump_json() == '{"counts":{"a":1,"b":2}}'
    assert record.model_dump() == {"counts": {"a": 1, "b": 2}}


def test_a_frozen_map_field_round_trips_through_json() -> None:
    record = _Counts(counts=FrozenMap({"b": 2, "a": 1}))
    back = _Counts.model_validate_json(record.model_dump_json())
    assert back == record
    assert isinstance(back.counts, FrozenMap)


def test_a_frozen_map_field_sorts_what_it_reads() -> None:
    back = _Counts.model_validate_json('{"counts": {"b": 2, "a": 1}}')
    assert list(back.counts) == ["a", "b"]
    assert back.model_dump_json() == '{"counts":{"a":1,"b":2}}'


def test_a_contract_with_a_frozen_map_field_hashes() -> None:
    a = _Counts(counts=FrozenMap({"a": 1, "b": 2}))
    b = _Counts(counts=FrozenMap({"b": 2, "a": 1}))
    assert hash(a) == hash(b)
    assert len({a, b}) == 1


def test_a_contract_with_a_frozen_map_field_round_trips_through_pickle() -> None:
    record = _Counts(counts=FrozenMap({"a": 1}))
    assert pickle.loads(pickle.dumps(record)) == record


@pytest.mark.parametrize("text", ['{"counts": {"a": "1"}}', '{"counts": [["a", 1]]}'])
def test_a_frozen_map_field_reads_strictly(text: str) -> None:
    with pytest.raises(ValidationError, match="counts"):
        _Counts.model_validate_json(text)


@pytest.mark.parametrize("counts", [{"a": 1}, FrozenMap({"a": "1"}), FrozenMap({"a": True})])
def test_a_frozen_map_field_parses_strictly_in_python(counts: Any) -> None:
    with pytest.raises(ValidationError, match="counts"):
        _Counts(counts=counts)


def test_a_frozen_map_cannot_be_subclassed() -> None:
    # Checked by pyright: a subclass fixing the value type would not work as a field type.
    class _Ints(FrozenMap[int]):  # pyright: ignore[reportGeneralTypeIssues]
        pass

    assert issubclass(_Ints, FrozenMap)
