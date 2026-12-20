import typing

import pytest
import typing_extensions
from pydantic import JsonValue, TypeAdapter, ValidationError

from orrery.common import (
    Calibration,
    Contract,
    Derivation,
    KnobRole,
    NonBlank,
    Placement,
    ScalingKnob,
    fixtures,
)


def _present[T](value: T | None) -> T:
    assert value is not None
    return value


# Every name and source field of every contract, with a valid instance holding it.
_CASES: list[tuple[Contract, str]] = [
    (fixtures.h100_accelerator(), "name"),
    (_present(fixtures.dgx_h100_node().intra_node_link), "name"),
    (fixtures.dgx_h100_node(), "name"),
    (fixtures.multi_rack_cluster().tiers[0], "name"),
    (fixtures.multi_rack_cluster().storage, "name"),
    (fixtures.multi_rack_cluster(), "name"),
    (Placement(cluster="c", nodes=(0,), accelerators_per_node=1), "cluster"),
    (_present(fixtures.desktop_host_profile().accelerator), "name"),
    (fixtures.desktop_host_profile(), "cpu"),
    (fixtures.desktop_host_profile(), "os"),
    (Calibration(accelerator="gpu", source="a run"), "accelerator"),
    (Calibration(accelerator="gpu", source="a run"), "source"),
    (fixtures.large_dense_preset(), "name"),
    (fixtures.large_dense_preset(), "model_source"),
    (fixtures.large_dense_preset(), "cluster_source"),
    (fixtures.large_dense_preset(), "plan_source"),
    (ScalingKnob(role=KnobRole.WIDTH, key="hidden_size"), "key"),
    (Derivation(formula="a + b", source="a citation"), "formula"),
    (Derivation(formula="a + b", source="a citation"), "source"),
]

# Fields holding a plain str that are versions, not names or sources.
_NOT_NAMES = {
    ("SoftwareVersions", "orrery"),
    ("SoftwareVersions", "python"),
    ("SoftwareVersions", "platform"),
    ("HostAccelerator", "driver_version"),
    ("HostAccelerator", "cuda_version"),
    ("HostProfile", "torch_version"),
    ("SoftwareVersions", "packages"),  # package names to their versions
}

_BLANKS = ["", " ", "\t\n", "\u00a0", "\u3000", "\u0085", "\u2028 \u2029"]


@pytest.mark.parametrize("blank", _BLANKS, ids=ascii)
@pytest.mark.parametrize(
    ("contract", "field"), _CASES, ids=[f"{type(c).__name__}.{f}" for c, f in _CASES]
)
def test_a_name_or_source_field_refuses_a_blank_string(
    contract: Contract, field: str, blank: str
) -> None:
    data = contract.model_dump(mode="json")
    type(contract).from_json_data(data)  # the instance is valid as it stands
    with pytest.raises(ValidationError) as caught:
        type(contract).from_json_data({**data, field: blank})
    assert [error["loc"][:1] for error in caught.value.errors()] == [(field,)]


def _strings(annotation: object) -> set[str]:
    """Where ``annotation`` holds ``str``: as ``"NonBlank"``, or as a bare ``"str"``."""
    if annotation == NonBlank:
        return {"NonBlank"}
    if annotation is str:
        return {"str"}
    if annotation is JsonValue:  # a JSON payload, stored as given
        return set()
    if isinstance(annotation, typing.TypeAliasType | typing_extensions.TypeAliasType):
        return _strings(annotation.__value__)
    held: set[str] = set()
    for arg in typing.get_args(annotation):
        held |= _strings(arg)
    return held


def _all_contracts(cls: type[Contract] = Contract) -> list[type[Contract]]:
    below = cls.__subclasses__()
    return below + [c for sub in below for c in _all_contracts(sub)]


def test_every_str_field_is_a_name_or_source_or_a_version() -> None:
    # Guards _CASES: a field holding str anywhere in its type (a tuple, a union) must be
    # NonBlank and in _CASES, or be listed in _NOT_NAMES.
    found: dict[str, set[tuple[str, str]]] = {"NonBlank": set(), "str": set()}
    for cls in _all_contracts():
        if not cls.__module__.startswith("orrery."):
            continue  # contracts defined by tests
        for name, info in cls.model_fields.items():
            for kind in _strings(info.rebuild_annotation()):
                found[kind].add((cls.__name__, name))
    assert found["NonBlank"] == {(type(c).__name__, f) for c, f in _CASES}
    assert found["str"] == _NOT_NAMES


def test_non_blank_keeps_surrounding_whitespace_and_refuses_non_strings() -> None:
    adapter: TypeAdapter[str] = TypeAdapter(NonBlank)
    assert adapter.validate_python(" a name ") == " a name "
    assert adapter.validate_python("\u200b") == "\u200b"  # not whitespace to str.isspace
    for not_a_str in (b"a name", 5):
        with pytest.raises(ValidationError, match="Input should be a valid string"):
            adapter.validate_python(not_a_str)


def test_derivation_source_may_still_be_absent() -> None:
    assert Derivation(formula="a + b").source is None
    data: JsonValue = {"formula": "a + b", "source": None}
    assert Derivation.from_json_data(data).source is None


def test_a_name_field_writes_min_length_into_its_json_schema() -> None:
    schema = Placement.model_json_schema()
    assert schema["properties"]["cluster"] == {"minLength": 1, "title": "Cluster", "type": "string"}
