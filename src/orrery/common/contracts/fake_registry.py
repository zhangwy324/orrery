"""An in-memory stand-in for box 5's model registry, for every box's tests."""

from pydantic import ValidationError

from orrery.common.contracts.execution import CheckpointRef
from orrery.common.contracts.registry import (
    GateResult,
    Lineage,
    ModelName,
    ModelVersion,
    ModelVersionRef,
    Stage,
    StageChange,
)
from orrery.common.core import VirtualTime


def _copy(version: ModelVersion) -> ModelVersion:
    # A run record's config is a JSON payload a caller could change in place.
    return ModelVersion.model_validate_json(version.model_dump_json())


class InMemoryRegistry:
    """A ``ModelRegistry`` that keeps every version in memory. It passes ``check_registry``."""

    def __init__(self) -> None:
        self._versions: dict[str, list[ModelVersion]] = {}

    def _find(self, ref: ModelVersionRef) -> ModelVersion | None:
        versions = self._versions.get(ref.name, [])
        return versions[ref.version - 1] if ref.version <= len(versions) else None

    def register(
        self,
        name: ModelName,
        checkpoint: CheckpointRef,
        lineage: Lineage,
        actor: str,
        t: VirtualTime,
    ) -> ModelVersion:
        if lineage.parent is not None and self._find(lineage.parent) is None:
            raise ValueError(f"the parent {lineage.parent} is not registered")
        versions = self._versions.get(name, [])
        try:
            version = ModelVersion(
                name=name,
                version=len(versions) + 1,
                checkpoint=checkpoint,
                lineage=lineage,
                registered_by=actor,
                registered_at=t,
            )
        except ValidationError as error:
            raise ValueError(f"not a model version: {error}") from error
        version = _copy(version)
        self._versions.setdefault(name, []).append(version)
        return _copy(version)

    def get(self, ref: ModelVersionRef) -> ModelVersion:
        version = self._find(ref)
        if version is None:
            raise KeyError(f"{ref} is not registered")
        return _copy(version)

    def versions(self, name: ModelName) -> tuple[ModelVersion, ...]:
        return tuple(_copy(v) for v in self._versions.get(name, []))

    def names(self) -> tuple[ModelName, ...]:
        return tuple(sorted(ModelName(name) for name in self._versions))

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
        current = self._find(ref)
        if current is None:
            raise ValueError(f"{ref} is not registered")
        try:
            change = StageChange(
                from_stage=current.stage,
                to_stage=stage,
                actor=actor,
                t=t,
                reason=reason,
                gates=gates,
                overridden=overridden,
            )
            moved = ModelVersion.model_validate(
                {**dict(current), "history": (*current.history, change)}
            )
        except ValidationError as error:
            raise ValueError(f"not a stage change: {error}") from error
        self._versions[ref.name][ref.version - 1] = moved
        return _copy(moved)
