"""Typed IDs, minted in order so the same lab history gives the same IDs (NFR-1)."""

import re
from typing import Any, Self

from pydantic import Field, GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema

from orrery.common.core.contract import Contract


class JobId(int):
    """A job's ID: a positive integer, like Slurm's.

    ``JobId(3)``; anything but a positive ``int`` (``True``, ``3.0``, ``"3"``, 0) raises
    ``ValueError``, so a ``JobId`` is always well formed. In JSON it is a plain integer.
    """

    __slots__ = ()

    def __new__(cls, value: int) -> Self:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"not a job ID: {value!r}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls,
            core_schema.int_schema(strict=True),
            serialization=core_schema.plain_serializer_function_ser_schema(int, when_used="json"),
        )


_RUN_ID = re.compile(r"run-[1-9][0-9]*")


class RunId(str):
    """A run's ID, ``"run-<n>"`` with n >= 1: it names the run's directory (``LabDir``).

    ``RunId("run-12")``; anything else (``"run-0"``, ``"run-01"``, ``"../x"``) raises
    ``ValueError``, so a ``RunId`` is always well formed. In JSON it is a plain string.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        if not isinstance(value, str) or not _RUN_ID.fullmatch(value):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"not a run ID: {value!r}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls,
            core_schema.str_schema(strict=True),
            serialization=core_schema.plain_serializer_function_ser_schema(str, when_used="json"),
        )


class IdsIssued(Contract):
    """How many IDs of each kind a lab has issued: what a snapshot keeps to resume minting."""

    jobs: int = Field(default=0, ge=0)
    runs: int = Field(default=0, ge=0)


class IdMinter:
    """Mints a lab's IDs in order: the n-th job is ``JobId(n)``, the n-th run ``"run-<n>"``.

    IDs come from counters, never from the clock or a random source, so replaying the same
    lab history mints the same IDs. ``issued`` and ``IdMinter(issued)`` save and resume it.
    """

    def __init__(self, issued: IdsIssued | None = None) -> None:
        if issued is None:
            issued = IdsIssued()
        self._jobs = issued.jobs
        self._runs = issued.runs

    @property
    def issued(self) -> IdsIssued:
        return IdsIssued(jobs=self._jobs, runs=self._runs)

    def job(self) -> JobId:
        self._jobs += 1
        return JobId(self._jobs)

    def run(self) -> RunId:
        self._runs += 1
        return RunId(f"run-{self._runs}")
