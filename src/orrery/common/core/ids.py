"""Typed IDs, minted in order so the same lab history gives the same IDs (NFR-1)."""

from typing import NewType

from pydantic import Field

from orrery.common.core.contract import Contract

JobId = NewType("JobId", int)
"""A job's ID: a positive integer, like Slurm's."""

RunId = NewType("RunId", str)
"""A run's ID, ``"run-<n>"``: it names the run's directory in the lab (``LabDir``)."""


class IdsIssued(Contract):
    """How many IDs of each kind a lab has issued: what a snapshot keeps to resume minting."""

    # Strict: a snapshot saying `jobs: true` must not resume at 1 and reissue IDs.
    jobs: int = Field(default=0, ge=0, strict=True)
    runs: int = Field(default=0, ge=0, strict=True)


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
