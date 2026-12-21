"""What every result records so it can be reproduced: seed, software, host and config (NFR-1)."""

import importlib.metadata
import platform
import re
from typing import Self, cast

from pydantic import BaseModel, JsonValue

from orrery.common.contracts.host import HostProfile
from orrery.common.contracts.request import ResolvedJob
from orrery.common.core import Contract, FrozenJson, FrozenMap, RunId


class SoftwareVersions(Contract):
    """The software a run used: Orrery, Python, the platform and every installed package.

    ``packages`` maps each package's name, as its metadata writes it, to its version,
    sorted by name.
    """

    orrery: str
    python: str
    platform: str
    packages: FrozenMap[str]

    @classmethod
    def capture(cls) -> Self:
        """The versions of the running interpreter and its installed packages."""
        packages: dict[str, str] = {}
        seen: set[str] = set()  # PEP 503 normalized names
        for dist in importlib.metadata.distributions():
            # None for broken metadata, such as a half-removed install. Not dist.name or
            # dist.version, which warn on a missing field and are to raise KeyError later.
            name, version = dist.metadata.get("Name"), dist.metadata.get("Version")
            if name is None or version is None:
                continue
            normalized = re.sub(r"[-_.]+", "-", name).lower()
            if normalized not in seen:  # the first copy is the one imported
                seen.add(normalized)
                packages[name] = version
        return cls(
            orrery=importlib.metadata.version("orrery-lab"),
            python=platform.python_version(),
            platform=platform.platform(),
            packages=FrozenMap(packages),
        )


class RunRecord(Contract):
    """The reproducibility record of one run, stored with its results.

    ``seed`` is the root seed of the run's ``Rng``. ``config`` is the full config the run
    was given, the host profile the host it ran on, and the resolved request the job it
    ran (T12-D9). A record cannot change and hashes. The config is frozen JSON with its
    keys sorted, so the same inputs serialize to the same bytes whatever order the config's
    keys were given in (T32-D1).
    """

    run_id: RunId
    seed: int
    versions: SoftwareVersions
    config: FrozenJson
    host_profile: HostProfile | None = None
    resolved_request: ResolvedJob | None = None

    @classmethod
    def capture(
        cls,
        run_id: RunId,
        seed: int,
        config: BaseModel | JsonValue | FrozenJson,
        *,
        host_profile: HostProfile | None = None,
        resolved_request: ResolvedJob | None = None,
    ) -> Self:
        """A record of this run, with the software versions of the running interpreter.

        ``config`` may be a contract; it is stored as its JSON form.
        """
        return cls(
            run_id=run_id,
            seed=seed,
            versions=SoftwareVersions.capture(),
            config=cast("FrozenJson", _as_json(config)),  # the field parses it
            host_profile=host_profile,
            resolved_request=resolved_request,
        )


def _as_json(value: BaseModel | JsonValue | FrozenJson) -> JsonValue | FrozenJson:
    return value.model_dump(mode="json") if isinstance(value, BaseModel) else value
