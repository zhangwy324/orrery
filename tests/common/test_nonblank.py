import typing
from typing import Annotated

import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError

import orrery.common as common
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

# Plain-str fields that are not names or sources: version strings captured from the
# interpreter and the profiler.
_NOT_NAMES = {
    ("SoftwareVersions", "orrery"),
    ("SoftwareVersions", "python"),
    ("SoftwareVersions", "platform"),
    ("HostAccelerator", "driver_version"),
    ("HostAccelerator", "cuda_version"),
    ("HostProfile", "torch_version"),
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


def _bare(annotation: object) -> object:
    return (
        typing.get_args(annotation)[0] if typing.get_origin(annotation) is Annotated else annotation
    )


def _str_or_optional_str(annotation: object) -> bool:
    members = {_bare(a) for a in typing.get_args(annotation)}
    return annotation is str or members == {str, type(None)}


def test_every_plain_str_field_is_a_name_or_source_or_a_version() -> None:
    # Guards _CASES: a new str field must be added to it (as NonBlank) or to _NOT_NAMES.
    contracts = [
        obj
        for obj in vars(common).values()
        if isinstance(obj, type) and issubclass(obj, Contract) and obj is not Contract
    ]
    plain = {
        (cls.__name__, name)
        for cls in contracts
        for name, info in cls.model_fields.items()
        if _str_or_optional_str(info.annotation)
    }
    covered = {(type(c).__name__, f) for c, f in _CASES}
    assert plain == covered | _NOT_NAMES


def test_non_blank_keeps_surrounding_whitespace_and_refuses_non_strings() -> None:
    adapter: TypeAdapter[str] = TypeAdapter(NonBlank)
    assert adapter.validate_python(" a name ") == " a name "
    assert adapter.validate_python("\u200b") == "\u200b"  # not whitespace to str.isspace
    with pytest.raises(ValidationError):
        adapter.validate_python(5, strict=True)


def test_derivation_source_may_still_be_absent() -> None:
    assert Derivation(formula="a + b").source is None
    data: JsonValue = {"formula": "a + b", "source": None}
    assert Derivation.from_json_data(data).source is None


def test_a_name_field_writes_min_length_into_its_json_schema() -> None:
    schema = Placement.model_json_schema()
    assert schema["properties"]["cluster"] == {"minLength": 1, "title": "Cluster", "type": "string"}
