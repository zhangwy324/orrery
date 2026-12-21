from collections.abc import Callable

import pytest
from pydantic import ValidationError

from orrery.common import (
    Bound,
    CheckpointRef,
    GateResult,
    InMemoryRegistry,
    Lineage,
    ModelName,
    ModelRegistry,
    ModelVersion,
    ModelVersionRef,
    RunId,
    Stage,
    StageChange,
    VirtualTime,
    check_registry,
    check_round_trip,
    fixtures,
)


def test_the_in_memory_registry_passes_conformance() -> None:
    check_registry(InMemoryRegistry)


def test_the_in_memory_registry_satisfies_the_protocol() -> None:
    registry: ModelRegistry = InMemoryRegistry()
    assert registry.names() == ()


@pytest.mark.parametrize(
    "fixture",
    [
        fixtures.tiny_dense_lineage,
        fixtures.tiny_dense_model_version,
        fixtures.staged_model_version,
        fixtures.passing_gate_result,
        fixtures.failing_gate_result,
    ],
)
def test_the_registry_fixtures_round_trip(fixture: Callable[[], ModelVersion]) -> None:
    check_round_trip(fixture())


def test_a_version_reads_back_as_the_cli_writes_it() -> None:
    ref = ModelVersionRef.parse("chat-model:v4")
    assert (ref.name, ref.version) == ("chat-model", 4)
    assert str(ref) == "chat-model:v4"


@pytest.mark.parametrize(
    "text", ["chat-model", "chat-model:v0", "chat-model:v04", "chat-model:4", ":v1", "a:b:v1"]
)
def test_a_version_written_otherwise_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match="not a model version"):
        ModelVersionRef.parse(text)


def test_a_version_that_is_not_text_is_refused() -> None:
    with pytest.raises(ValueError, match="not a model version"):
        ModelVersionRef.parse(4)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("name", ["chat-model", "Llama-3.1-8B", "m", "a_b"])
def test_a_model_name_of_ascii_letters_digits_and_separators_is_accepted(name: str) -> None:
    assert ModelName(name) == name


@pytest.mark.parametrize("name", ["", "-x", ".x", "x.", "a/b", "a:b", "a b", "é"])
def test_a_model_name_outside_portable_ascii_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="not a model name"):
        ModelName(name)


def test_a_model_name_in_json_must_be_a_string() -> None:
    with pytest.raises(ValidationError):
        ModelVersionRef.model_validate_json('{"name": 5, "version": 1}')


def _gate(bound: Bound, threshold: float) -> GateResult:
    return GateResult(
        result=fixtures.tiny_dense_eval_result(),
        task="heldout/loss",
        bound=bound,
        threshold=threshold,
    )


@pytest.mark.parametrize(
    ("bound", "threshold", "passed"),
    [
        (Bound.AT_MOST, 3.5, True),
        (Bound.AT_MOST, 3.4, True),  # the score is 3.4: a bound is inclusive
        (Bound.AT_MOST, 3.3, False),
        (Bound.AT_LEAST, 3.3, True),
        (Bound.AT_LEAST, 3.4, True),
        (Bound.AT_LEAST, 3.5, False),
    ],
)
def test_a_gate_passes_when_its_tasks_score_is_on_the_bounds_side(
    bound: Bound, threshold: float, passed: bool
) -> None:
    gate = _gate(bound, threshold)
    assert gate.score == 3.4
    assert gate.passed is passed


def test_a_gate_on_a_task_the_eval_did_not_score_is_refused() -> None:
    with pytest.raises(ValidationError, match="no score for the gate's task"):
        GateResult(
            result=fixtures.tiny_dense_eval_result(),
            task="mmlu",
            bound=Bound.AT_LEAST,
            threshold=0.5,
        )


@pytest.mark.parametrize("threshold", [float("inf"), float("nan")])
def test_a_gate_threshold_is_finite(threshold: float) -> None:
    with pytest.raises(ValidationError, match="finite"):
        _gate(Bound.AT_MOST, threshold)


def test_a_gate_does_not_store_whether_it_passed() -> None:
    with pytest.raises(ValidationError, match="passed"):
        GateResult.model_validate({**dict(fixtures.passing_gate_result()), "passed": True})


def _change(**fields: object) -> StageChange:
    base: dict[str, object] = {
        "from_stage": Stage.CANDIDATE,
        "to_stage": Stage.STAGING,
        "actor": "release-manager",
        "t": VirtualTime(7200),
        "reason": "gates pass",
    }
    return StageChange.model_validate({**base, **fields})


def test_a_move_to_the_stage_a_version_is_in_is_refused() -> None:
    with pytest.raises(ValidationError, match="already in staging"):
        _change(from_stage=Stage.STAGING)


def test_a_move_on_a_failed_gate_needs_an_override_which_is_recorded() -> None:
    failed = fixtures.failing_gate_result()
    with pytest.raises(ValidationError, match="needs an override"):
        _change(gates=(fixtures.passing_gate_result(), failed))
    assert _change(gates=(failed,), overridden=True).overridden


def test_an_override_with_every_gate_passed_is_refused() -> None:
    with pytest.raises(ValidationError, match="overrides nothing"):
        _change(gates=(fixtures.passing_gate_result(),), overridden=True)
    with pytest.raises(ValidationError, match="overrides nothing"):
        _change(overridden=True)


@pytest.mark.parametrize("field", ["actor", "reason"])
def test_a_move_says_who_and_why(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        _change(**{field: " "})


def _version(**fields: object) -> ModelVersion:
    return ModelVersion.model_validate({**dict(fixtures.tiny_dense_model_version()), **fields})


def test_a_version_starts_as_a_candidate_and_its_stage_follows_its_history() -> None:
    assert fixtures.tiny_dense_model_version().stage is Stage.CANDIDATE
    staged = fixtures.staged_model_version()
    assert staged.stage is Stage.STAGING
    assert staged.run_id == "run-1"
    assert staged.ref == ModelVersionRef(name=ModelName("chat-model"), version=1)


def test_a_version_does_not_store_its_stage() -> None:
    with pytest.raises(ValidationError, match="stage"):
        _version(stage=Stage.PRODUCTION)


def test_a_version_history_moves_from_where_the_last_change_left_it() -> None:
    with pytest.raises(ValidationError, match="from production follows one to candidate"):
        _version(history=(_change(from_stage=Stage.PRODUCTION),))
    staged = _change()
    with pytest.raises(ValidationError, match="from candidate follows one to staging"):
        _version(history=(staged, _change(t=VirtualTime(8000))))
    promoted = _change(from_stage=Stage.STAGING, to_stage=Stage.PRODUCTION)
    assert _version(history=(staged, promoted)).stage is Stage.PRODUCTION


def test_a_version_history_never_goes_back_in_time() -> None:
    with pytest.raises(ValidationError, match="before 3600"):
        _version(history=(_change(t=VirtualTime(3599)),))
    later = _change(from_stage=Stage.STAGING, to_stage=Stage.PRODUCTION, t=VirtualTime(7199))
    with pytest.raises(ValidationError, match="before 7200"):
        _version(history=(_change(), later))
    # Changes at one moment keep their order.
    same = _change(from_stage=Stage.STAGING, to_stage=Stage.PRODUCTION)
    assert _version(history=(_change(), same)).stage is Stage.PRODUCTION


def test_a_versions_checkpoint_is_of_the_run_its_lineage_records() -> None:
    with pytest.raises(ValidationError, match="checkpoint is of run-2"):
        _version(checkpoint=CheckpointRef(run_id=RunId("run-2"), step=10))


@pytest.mark.parametrize("parent", ["chat-model:v1", "chat-model:v2"])
def test_a_versions_parent_of_its_own_name_is_an_earlier_version(parent: str) -> None:
    lineage = fixtures.tiny_dense_lineage()
    later = Lineage.model_validate({**dict(lineage), "parent": ModelVersionRef.parse(parent)})
    with pytest.raises(ValidationError, match="not an earlier version"):
        _version(lineage=later)


def test_a_versions_parent_may_be_an_earlier_version_or_another_models() -> None:
    lineage = fixtures.tiny_dense_lineage()
    for version, parent in ((2, "chat-model:v1"), (1, "base-model:v7")):
        ref = ModelVersionRef.parse(parent)
        parented = Lineage.model_validate({**dict(lineage), "parent": ref})
        assert _version(version=version, lineage=parented).lineage.parent == ref


def test_a_versions_gates_evaluated_its_own_checkpoint() -> None:
    gate = fixtures.passing_gate_result()
    other = CheckpointRef(run_id=RunId("run-1"), step=5)
    moved = gate.model_validate(
        {
            **dict(gate),
            "result": gate.result.model_validate({**dict(gate.result), "checkpoint": other}),
        }
    )
    with pytest.raises(ValidationError, match="not this version's checkpoint"):
        _version(history=(_change(gates=(moved,)),))


def test_a_versions_lineage_holds_its_run_record_whole() -> None:
    version = fixtures.tiny_dense_model_version()
    read = ModelVersion.model_validate_json(version.model_dump_json())
    assert read.lineage.record == fixtures.tiny_dense_run_record()
    assert read.lineage.data == (fixtures.fineweb_edu_data_record(),)


# Registries that break one rule, to show conformance catches it.


class _NoCopies(InMemoryRegistry):
    """Gives back the version it keeps, so a caller can change it."""

    def get(self, ref: ModelVersionRef) -> ModelVersion:
        return self._versions[ref.name][ref.version - 1]


class _NamesInRegistrationOrder(InMemoryRegistry):
    def names(self) -> tuple[ModelName, ...]:
        return tuple(ModelName(n) for n in self._versions)


class _TrustsParents(InMemoryRegistry):
    def register(
        self,
        name: ModelName,
        checkpoint: CheckpointRef,
        lineage: Lineage,
        actor: str,
        t: VirtualTime,
    ) -> ModelVersion:
        bare = Lineage.model_validate({**dict(lineage), "parent": None})
        version = super().register(name, checkpoint, bare, actor, t)
        kept = ModelVersion.model_validate({**dict(version), "lineage": lineage})
        self._versions[name][-1] = kept
        return kept


class _ReturnsTheVersionBeforeTheMove(InMemoryRegistry):
    def set_stage(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        t: VirtualTime,
        reason: str,
        gates: tuple[GateResult, ...] = (),
        overridden: bool = False,
    ) -> ModelVersion:
        before = self.versions(ref.name)
        moved = super().set_stage(ref, stage, actor, t, reason, gates, overridden)
        return before[ref.version - 1] if ref.version <= len(before) else moved


class _OneInProduction(InMemoryRegistry):
    def set_stage(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        t: VirtualTime,
        reason: str,
        gates: tuple[GateResult, ...] = (),
        overridden: bool = False,
    ) -> ModelVersion:
        if stage is Stage.PRODUCTION and any(
            v.stage is Stage.PRODUCTION for v in self.versions(ref.name) if v.ref != ref
        ):
            raise ValueError("another version is in production")
        return super().set_stage(ref, stage, actor, t, reason, gates, overridden)


class _HoldsANameFromTheStart(InMemoryRegistry):
    def names(self) -> tuple[ModelName, ...]:
        return super().names() or (ModelName("base-model"),)


class _RecordsTheActorInCapitals(InMemoryRegistry):
    def register(
        self,
        name: ModelName,
        checkpoint: CheckpointRef,
        lineage: Lineage,
        actor: str,
        t: VirtualTime,
    ) -> ModelVersion:
        return super().register(name, checkpoint, lineage, actor.upper(), t)


class _GivesVersionsNewestFirst(InMemoryRegistry):
    def versions(self, name: ModelName) -> tuple[ModelVersion, ...]:
        return tuple(reversed(super().versions(name)))


class _CapitalisesReasons(InMemoryRegistry):
    def set_stage(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        t: VirtualTime,
        reason: str,
        gates: tuple[GateResult, ...] = (),
        overridden: bool = False,
    ) -> ModelVersion:
        return super().set_stage(ref, stage, actor, t, reason.capitalize(), gates, overridden)


def _latest_only(version: ModelVersion) -> ModelVersion:
    return version.model_copy(update={"history": version.history[-1:]})


class _GivesOnlyTheLatestChange(InMemoryRegistry):
    def get(self, ref: ModelVersionRef) -> ModelVersion:
        return _latest_only(super().get(ref))

    def set_stage(
        self,
        ref: ModelVersionRef,
        stage: Stage,
        actor: str,
        t: VirtualTime,
        reason: str,
        gates: tuple[GateResult, ...] = (),
        overridden: bool = False,
    ) -> ModelVersion:
        return _latest_only(super().set_stage(ref, stage, actor, t, reason, gates, overridden))


class _GetsTheFirstVersionForAnyOther(InMemoryRegistry):
    def get(self, ref: ModelVersionRef) -> ModelVersion:
        super().get(ref)  # a version not registered still raises KeyError
        return super().get(ModelVersionRef(name=ref.name, version=1))


class _GetsAVersionWithoutItsStageChanges(InMemoryRegistry):
    def get(self, ref: ModelVersionRef) -> ModelVersion:
        return super().get(ref).model_copy(update={"history": ()})


@pytest.mark.parametrize(
    ("make_registry", "match"),
    [
        (_NoCopies, "changed through a version it gave back"),
        (_NamesInRegistrationOrder, "names, sorted"),
        (_TrustsParents, "takes an unregistered parent"),
        (_ReturnsTheVersionBeforeTheMove, "stage change whole"),
        (_OneInProduction, "refuses the first back in production"),
        (_HoldsANameFromTheStart, "a new registry holds versions"),
        (_RecordsTheActorInCapitals, "does not register a version as given"),
        (_GivesVersionsNewestFirst, "does not give back the versions it registered"),
        (_CapitalisesReasons, "does not record a stage change whole"),
        (_GivesOnlyTheLatestChange, "does not record every stage change in order"),
        (_GetsTheFirstVersionForAnyOther, "does not give back the versions it registered"),
        (_GetsAVersionWithoutItsStageChanges, "does not record a stage change whole"),
    ],
)
def test_conformance_catches_a_registry_that_breaks_the_contract(
    make_registry: Callable[[], ModelRegistry], match: str
) -> None:
    with pytest.raises(AssertionError, match=match):
        check_registry(make_registry)
