"""The model registry: named model versions, their lineage, stage and promotion history.

It mirrors the MLflow and Weights & Biases model registries (FR-MR-1): a model name has
versions numbered 1, 2, ... in the order they were registered, each pointing to a run and
one of its checkpoints. A version starts as a candidate and moves between stages by
recorded changes, each with who, when and why (FR-MR-2) and the gate results it was
promoted on (FR-MR-3). The registry lives in box 5 (T2-D8); box 4's release module runs
the gates and calls it, and box 6 reads it (T2-D10).

Every refusal by a registry is a ``ValueError`` that changes nothing.
"""

import math
import re
from enum import StrEnum
from typing import Any, ClassVar, Protocol, Self

from pydantic import Field, GetCoreSchemaHandler, field_validator, model_validator
from pydantic_core import CoreSchema, core_schema

from orrery.common.contracts.execution import CheckpointRef, DataRecord, EvalResult
from orrery.common.contracts.runrecord import RunRecord
from orrery.common.contracts.workload import ModelSpec
from orrery.common.core import Contract, NonBlank, RunId, VirtualTime

_MODEL_NAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9_-])?")


class ModelName(str):
    """A registered model's name, ``"chat-model"``: ASCII letters, digits, ``.``, ``_``, ``-``.

    It starts with a letter or digit and does not end with ``.``, so ``"<name>:v<n>"``
    reads back unambiguously; case matters. Anything else raises ``ValueError``. In JSON it
    is a plain string.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        if not isinstance(value, str) or not _MODEL_NAME.fullmatch(value):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"not a model name: {value!r}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls,
            core_schema.str_schema(strict=True),
            serialization=core_schema.plain_serializer_function_ser_schema(str, when_used="json"),
        )


_REF = re.compile(r"(?P<name>[^:]+):v(?P<version>[1-9][0-9]*)")


class ModelVersionRef(Contract):
    """One version of a registered model: ``chat-model:v4`` is ``name="chat-model", version=4``."""

    name: ModelName
    version: int = Field(ge=1)

    @classmethod
    def parse(cls, text: str) -> Self:
        """Read ``"<name>:v<n>"``, as the CLI takes it; anything else raises ``ValueError``."""
        match = _REF.fullmatch(text) if isinstance(text, str) else None  # pyright: ignore[reportUnnecessaryIsInstance]
        if match is None:
            raise ValueError(f"not a model version: {text!r}; write it as <name>:v<n>")
        return cls(name=ModelName(match["name"]), version=int(match["version"]))

    def __str__(self) -> str:
        return f"{self.name}:v{self.version}"


class Stage(StrEnum):
    """A model version's stage (FR-MR-1). Every version starts as a candidate."""

    CANDIDATE = "candidate"
    STAGING = "staging"
    PRODUCTION = "production"
    ARCHIVED = "archived"


class Bound(StrEnum):
    """Which side of its threshold a gate's score must be on to pass."""

    AT_LEAST = "at_least"
    AT_MOST = "at_most"


class GateResult(Contract):
    """One release gate, as it was run: an eval's ``result`` and the bound one task's score met.

    The gate passes when the score of ``task`` in ``result`` is at least (or at most)
    ``threshold``, a finite number in the score's own unit. Whether higher is better is the
    gate's to say (T11-D10). ``passed`` follows from the score; it is not stored.
    """

    result: EvalResult
    task: NonBlank
    bound: Bound
    threshold: float

    @field_validator("threshold")
    @classmethod
    def _finite(cls, threshold: float) -> float:
        if not math.isfinite(threshold):
            raise ValueError(f"a gate's threshold is finite, not {threshold}")
        return threshold

    @model_validator(mode="after")
    def _task_scored(self) -> Self:
        if self.task not in self.result.scores:
            raise ValueError(f"the eval result has no score for the gate's task {self.task!r}")
        return self

    @property
    def score(self) -> float:
        """The task's score, in its own unit."""
        return self.result.scores[self.task].magnitude

    @property
    def passed(self) -> bool:
        if self.bound is Bound.AT_LEAST:
            return self.score >= self.threshold
        return self.score <= self.threshold


class StageChange(Contract):
    """One move of a version between stages: from, to, who, when, why, and its gates (FR-MR-2).

    ``gates`` are the results the move was made on, none for a stage without gates. A move
    with a failed gate is made only when the user overrides, which ``overridden`` records
    (FR-MR-3); an override with every gate passed overrides nothing, so is refused.
    """

    from_stage: Stage
    to_stage: Stage
    actor: NonBlank
    t: VirtualTime
    reason: NonBlank
    gates: tuple[GateResult, ...] = ()
    overridden: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.from_stage is self.to_stage:
            raise ValueError(f"a version already in {self.to_stage} cannot move to it")
        failed = [gate.task for gate in self.gates if not gate.passed]
        if failed and not self.overridden:
            raise ValueError(f"gates failed on {failed}: the move needs an override")
        if self.overridden and not failed:
            raise ValueError("an override with no failed gate overrides nothing")
        return self


class Lineage(Contract):
    """Where a version came from (FR-MR-1): its model, data, run record and parent version.

    Self-contained, so a version reads on its own (T13-D2): ``model`` is the model the
    checkpoint holds, ``data`` the run's ``DataRecord``s in the order it read them, and
    ``record`` the run's ``RunRecord`` (its config, seed, software, host and resolved
    request). ``parent`` is the version it was trained from, if any.
    """

    __hash__: ClassVar[None] = None  # a run record is unhashable

    model: ModelSpec
    data: tuple[DataRecord, ...]
    record: RunRecord
    parent: ModelVersionRef | None = None


class ModelVersion(Contract):
    """A registered model version (FR-MR-1): its name and number, run, checkpoint and lineage.

    ``registered_by`` registered it at ``registered_at``, as a candidate; ``history`` holds
    every stage change since, in order, each from the stage the one before moved to and no
    earlier than it. ``stage`` follows from the history. Gates evaluate this version's
    checkpoint. Box 5 produces it; boxes 4 and 6 read it (T2-D10).
    """

    __hash__: ClassVar[None] = None  # its lineage holds a run record

    name: ModelName
    version: int = Field(ge=1)
    checkpoint: CheckpointRef
    lineage: Lineage
    registered_by: NonBlank
    registered_at: VirtualTime
    history: tuple[StageChange, ...] = ()

    @property
    def ref(self) -> ModelVersionRef:
        return ModelVersionRef(name=self.name, version=self.version)

    @property
    def run_id(self) -> RunId:
        """The run whose checkpoint this version is."""
        return self.checkpoint.run_id

    @property
    def stage(self) -> Stage:
        return self.history[-1].to_stage if self.history else Stage.CANDIDATE

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.lineage.record.run_id != self.checkpoint.run_id:
            raise ValueError(
                f"the checkpoint is of {self.checkpoint.run_id}, the lineage's record of "
                f"{self.lineage.record.run_id}"
            )
        parent = self.lineage.parent
        if parent is not None and parent.name == self.name and parent.version >= self.version:
            raise ValueError(f"{self.ref}'s parent {parent} is not an earlier version")
        stage, t = Stage.CANDIDATE, self.registered_at
        for change in self.history:
            if change.from_stage is not stage:
                raise ValueError(f"a change from {change.from_stage} follows one to {stage}")
            if change.t < t:
                raise ValueError(f"a change at {float(change.t)} s is before {float(t)} s")
            for gate in change.gates:
                if gate.result.checkpoint != self.checkpoint:
                    raise ValueError(
                        f"a gate evaluated {gate.result.checkpoint.run_id} step "
                        f"{gate.result.checkpoint.step}, not this version's checkpoint"
                    )
            stage, t = change.to_stage, change.t
        return self


class ModelRegistry(Protocol):
    """Where model versions are kept: box 5 provides it, ``InMemoryRegistry`` is the fake.

    Versions come back as copies: changing what a caller got back changes nothing here.
    Every refusal raises ``ValueError`` and records nothing. Checked by ``check_registry``.
    """

    def register(
        self,
        name: ModelName,
        checkpoint: CheckpointRef,
        lineage: Lineage,
        actor: str,
        t: VirtualTime,
    ) -> ModelVersion:
        """Register ``checkpoint`` as the next version of ``name``, a candidate.

        The first version of a name is 1, each next one more. Refused unless the
        checkpoint and the lineage's record are of one run, the parent (if any) is
        registered, and ``actor`` is ``NonBlank``.
        """
        ...

    def get(self, ref: ModelVersionRef) -> ModelVersion:
        """The version ``ref`` names. Raises ``KeyError`` if it is not registered."""
        ...

    def versions(self, name: ModelName) -> tuple[ModelVersion, ...]:
        """Every version of ``name``, in version order; empty for a name never registered."""
        ...

    def names(self) -> tuple[ModelName, ...]:
        """Every registered name, sorted."""
        ...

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
        """Move ``ref`` to ``stage``, recording the change, and give back the version.

        Any stage may follow any other, but not itself (T13-D3); several versions of a
        name may share a stage. The registry checks no gate itself: box 4 runs them and
        hands over their results (T2-D9). Refused for a version not registered, and for
        what ``StageChange`` and ``ModelVersion`` refuse: the same stage, a blank actor or
        reason, a time before the version's latest change or registration, a failed gate
        without ``overridden``, ``overridden`` with no failed gate, and a gate that
        evaluated another checkpoint.
        """
        ...
