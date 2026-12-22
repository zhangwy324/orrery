import typing

import pytest
import typing_extensions
from pydantic import JsonValue, TypeAdapter, ValidationError

from orrery.common import (
    ArtifactRef,
    Bound,
    Calibration,
    Contract,
    DatasetSource,
    Derivation,
    FrozenJson,
    FrozenMap,
    KnobRole,
    NonBlank,
    Placement,
    Promotion,
    PromotionState,
    Provenance,
    ScalingKnob,
    ScriptedGate,
    Unit,
    Value,
    VirtualTime,
    fixtures,
    standard_metrics,
)

_GATE = ScriptedGate(suite="heldout", task="loss", bound=Bound.AT_MOST, threshold=3.5, score=3.4)
_PROMOTION = Promotion(
    id=1,
    ref=fixtures.staged_model_version().ref,
    stage=fixtures.staged_model_version().stage,
    actor="release-manager",
    reason="ready",
    started=VirtualTime(0),
)
_REFUSED = Promotion.model_validate(
    {**dict(_PROMOTION), "state": PromotionState.REFUSED, "ended": VirtualTime(0), "refusal": "no"}
)


def _present[T](value: T | None) -> T:
    assert value is not None
    return value


# Every name, source and optional version field of every contract, with a valid instance
# holding it.
_CASES: list[tuple[Contract, str]] = [
    (fixtures.h100_accelerator(), "name"),
    (_present(fixtures.dgx_h100_node().intra_node_link), "name"),
    (fixtures.dgx_h100_node(), "name"),
    (fixtures.multi_rack_cluster().tiers[0], "name"),
    (fixtures.multi_rack_cluster().storage, "name"),
    (fixtures.multi_rack_cluster(), "name"),
    (Placement(cluster="c", nodes=(0,), accelerators_per_node=1), "cluster"),
    (_present(fixtures.desktop_host_profile().accelerator), "name"),
    (_present(fixtures.desktop_host_profile().accelerator), "driver_version"),
    (_present(fixtures.desktop_host_profile().accelerator), "cuda_version"),
    (fixtures.desktop_host_profile(), "cpu"),
    (fixtures.desktop_host_profile(), "os"),
    (fixtures.desktop_host_profile(), "torch_version"),
    (Calibration(accelerator="gpu", provenance=Provenance.MEASURED, source="a run"), "accelerator"),
    (Calibration(accelerator="gpu", provenance=Provenance.MEASURED, source="a run"), "source"),
    (fixtures.large_dense_preset(), "name"),
    (fixtures.large_dense_preset(), "model_source"),
    (fixtures.large_dense_preset(), "cluster_source"),
    (fixtures.large_dense_preset(), "plan_source"),
    (ScalingKnob(role=KnobRole.WIDTH, key="hidden_size"), "key"),
    (Derivation(formula="a + b", source="a citation"), "formula"),
    (Derivation(formula="a + b", source="a citation"), "source"),
    (standard_metrics.JOB_PROGRESS, "help"),
    (ArtifactRef(name="loss-curve", path="plots/loss.png"), "name"),
    (ArtifactRef(name="loss-curve", path="plots/loss.png"), "path"),
    (fixtures.fineweb_edu_source(), "subset"),
    (fixtures.fineweb_edu_source(), "split"),
    (
        DatasetSource.model_validate({**dict(fixtures.fineweb_edu_source()), "revision": "main"}),
        "revision",
    ),
    (fixtures.fineweb_edu_data_record(), "licence"),
    (fixtures.tiny_dense_eval_job(), "suite"),
    (fixtures.tiny_dense_eval_result(), "suite"),
    (fixtures.preset_training_request().target, "preset"),
    (fixtures.preset_training_resolution().proxy_plan[0], "note"),
    (fixtures.preset_training_resolution().conflicts[0], "reason"),
    (fixtures.oversized_proxy_infeasible(), "reason"),
    (fixtures.eval_request(), "suite"),
    (fixtures.passing_gate_result(), "task"),
    (fixtures.staged_model_version().history[0], "actor"),
    (fixtures.staged_model_version().history[0], "reason"),
    (fixtures.tiny_dense_model_version(), "registered_by"),
    (fixtures.training_job_events().events[5], "reason"),
    (_PROMOTION, "actor"),
    (_PROMOTION, "reason"),
    (_REFUSED, "refusal"),
    (
        _GATE,
        "suite",
    ),
    (
        _GATE,
        "task",
    ),
]

# NonBlank fields _CASES cannot blank whole: label values, checked in test_metrics, and a
# data record's filters and an eval's tasks, checked in test_execution, and the fields a
# rule sets, checked in test_request.
_NON_BLANK_INSIDE = {
    ("MetricSample", "labels"),
    ("DataRecord", "filters"),
    ("EvalJob", "tasks"),
    ("RuleApplication", "fields"),
    ("EvalJobRequest", "tasks"),
}

# Fields holding a plain str: the run record's software versions.
_NOT_NAMES = {
    ("SoftwareVersions", "orrery"),
    ("SoftwareVersions", "python"),
    ("SoftwareVersions", "platform"),
    ("SoftwareVersions", "packages"),  # package names to their versions
    ("ServingRequest", "prompt"),  # text sent to the engine: whitespace is text
    ("RequestResult", "text"),  # text the engine returned, possibly empty
}

_BLANKS = ["", " ", "\t\n", "\u00a0", "\u3000", "\u0085", "\u2028 \u2029"]


@pytest.mark.parametrize("blank", _BLANKS)
@pytest.mark.parametrize(
    ("contract", "field"), _CASES, ids=[f"{type(c).__name__}.{f}" for c, f in _CASES]
)
def test_a_name_source_or_optional_version_field_refuses_a_blank_string(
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
    if annotation == FrozenJson:  # a JSON payload: its strings are data, not names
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
    # It does not see FrozenMap keys, which are plain str: Derivation.inputs names are
    # checked by hand in the tests below, and a map keyed by package names (versions, not
    # names) needs no check.
    found: dict[str, set[tuple[str, str]]] = {"NonBlank": set(), "str": set()}
    for cls in _all_contracts():
        if not cls.__module__.startswith("orrery.common."):
            continue  # defined by a test, or by another box, whose own tests cover it
        for name, info in cls.model_fields.items():
            for kind in _strings(info.rebuild_annotation()):
                found[kind].add((cls.__name__, name))
    cases = {(type(c).__name__, f) for c, f in _CASES}
    assert found["NonBlank"] == cases | _NON_BLANK_INSIDE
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


def test_optional_versions_may_still_be_absent() -> None:
    profile = fixtures.desktop_host_profile()
    accelerator = _present(profile.accelerator)
    bare = accelerator.model_copy(update={"driver_version": None, "cuda_version": None})
    data = profile.model_copy(update={"accelerator": bare, "torch_version": None}).model_dump(
        mode="json"
    )
    back = type(profile).from_json_data(data)
    assert back.torch_version is None
    assert _present(back.accelerator).driver_version is None
    assert _present(back.accelerator).cuda_version is None


_ONE = Value(magnitude=1.0, unit=Unit.S, provenance=Provenance.MODELED)


def _located_messages(error: ValidationError) -> list[tuple[tuple[int | str, ...], str]]:
    return [(e["loc"], e["msg"]) for e in error.errors()]


@pytest.mark.parametrize("blank", _BLANKS)
def test_a_derivation_refuses_a_blank_input_name_at_its_key(blank: str) -> None:
    with pytest.raises(ValidationError) as caught:
        Derivation(formula="x", inputs=FrozenMap({"x": _ONE, blank: _ONE}))
    assert _located_messages(caught.value) == [
        (("inputs", blank, "[key]"), f"input name {blank!r} is blank")
    ]


@pytest.mark.parametrize("blank", _BLANKS)
def test_a_derivation_refuses_a_blank_input_name_at_its_key_when_read(blank: str) -> None:
    one: JsonValue = _ONE.model_dump(mode="json")
    Derivation.from_json_data({"formula": "x", "inputs": {"x": one}})  # valid as it stands
    with pytest.raises(ValidationError) as caught:
        Derivation.from_json_data({"formula": "x", "inputs": {"x": one, blank: one}})
    assert _located_messages(caught.value) == [
        (("inputs", blank, "[key]"), f"input name {blank!r} is blank")
    ]


def test_a_derivation_reports_every_blank_input_name_at_its_own_key() -> None:
    inputs = FrozenMap({"x": _ONE, "": _ONE, " ": _ONE, "y": _ONE, "\t": _ONE})
    with pytest.raises(ValidationError) as caught:
        Derivation(formula="x + y", inputs=inputs)
    assert _located_messages(caught.value) == [
        (("inputs", blank, "[key]"), f"input name {blank!r} is blank")
        for blank in ("", "\t", " ")  # in the map's sorted order
    ]


def test_a_blank_input_name_in_a_nested_derivation_is_located_through_the_value() -> None:
    one: dict[str, JsonValue] = _ONE.model_dump(mode="json")
    inner: JsonValue = {"formula": "z", "inputs": {" ": one}}
    outer: JsonValue = {"formula": "x", "inputs": {"x": {**one, "derivation": inner}}}
    with pytest.raises(ValidationError) as caught:
        Derivation.from_json_data(outer)
    assert _located_messages(caught.value) == [
        (("inputs", "x", "derivation", "inputs", " ", "[key]"), "input name ' ' is blank")
    ]


def test_a_derivation_keeps_an_input_name_with_surrounding_whitespace() -> None:
    derivation = Derivation(formula="x", inputs=FrozenMap({" x ": _ONE}))
    assert list(derivation.inputs) == [" x "]


def test_a_name_field_writes_min_length_into_its_json_schema() -> None:
    schema = Placement.model_json_schema()
    assert schema["properties"]["cluster"] == {"minLength": 1, "title": "Cluster", "type": "string"}


def test_a_derivation_writes_its_input_name_rule_into_its_json_schema() -> None:
    schema = Derivation.model_json_schema()
    assert schema["$ref"] == "#/$defs/Derivation"  # it holds Values, which hold Derivations
    inputs = schema["$defs"]["Derivation"]["properties"]["inputs"]
    assert inputs["propertyNames"] == {"minLength": 1}
