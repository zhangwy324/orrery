"""What every result records so it can be reproduced: seed, software, host and config (NFR-1)."""

import importlib.metadata
import platform
from typing import ClassVar, Self, cast

from pydantic import BaseModel, JsonValue

from orrery.common.contracts.host import HostProfile
from orrery.common.core import Contract, RunId


class SoftwareVersions(Contract):
    """The software a run used: Orrery, Python, the platform and every installed package."""

    # packages is a mapping sorted by name when captured, not changed in place.
    mutable_fields: ClassVar[frozenset[str]] = frozenset({"packages"})
    __hash__: ClassVar[None]  # for pyright: unhashable (T21-D3)

    orrery: str
    python: str
    platform: str
    packages: dict[str, str]

    @classmethod
    def capture(cls) -> Self:
        """The versions of the running interpreter and its installed packages."""
        packages: dict[str, str] = {}
        for dist in importlib.metadata.distributions():
            # Typed str, but None for broken metadata, such as a half-removed install.
            name = cast("str | None", dist.name)
            if name is not None and name not in packages:  # the first copy is the one imported
                packages[name] = dist.version
        return cls(
            orrery=importlib.metadata.version("orrery-lab"),
            python=platform.python_version(),
            platform=platform.platform(),
            packages=dict(sorted(packages.items())),
        )


class RunRecord(Contract):
    """The reproducibility record of one run, stored with its results.

    ``seed`` is the root seed of the run's ``Rng``. ``config`` is the full config the run
    was given, and the host profile the host it ran on. The resolved request is JSON until
    its contract exists (CROSS-7). A record holds mappings, so it is not hashable. The
    same inputs serialize to the same bytes; mappings keep the order they were given in.
    """

    # JSON payloads, stored as given.
    mutable_fields: ClassVar[frozenset[str]] = frozenset({"config", "resolved_request"})
    __hash__: ClassVar[None]  # for pyright: unhashable (T21-D3)

    run_id: RunId
    seed: int
    versions: SoftwareVersions
    config: JsonValue
    host_profile: HostProfile | None = None
    resolved_request: JsonValue = None

    @classmethod
    def capture(
        cls,
        run_id: RunId,
        seed: int,
        config: BaseModel | JsonValue,
        *,
        host_profile: HostProfile | None = None,
        resolved_request: BaseModel | JsonValue = None,
    ) -> Self:
        """A record of this run, with the software versions of the running interpreter.

        ``config`` and ``resolved_request`` may be contracts; they are
        stored as their JSON form.
        """
        return cls(
            run_id=run_id,
            seed=seed,
            versions=SoftwareVersions.capture(),
            config=_as_json(config),
            host_profile=host_profile,
            resolved_request=_as_json(resolved_request),
        )


def _as_json(value: BaseModel | JsonValue) -> JsonValue:
    return value.model_dump(mode="json") if isinstance(value, BaseModel) else value
