"""The lab directory layout: where each run's record, checkpoints and artifacts live."""

import re
from pathlib import Path

from orrery.common.core.ids import RunId

_RUN_ID = re.compile(r"run-[1-9][0-9]*")


class RunDir:
    """One run's directory, ``<lab>/runs/<run_id>/``. Paths only: nothing is created."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @property
    def record(self) -> Path:
        """The run's ``RunRecord``, as JSON."""
        return self.path / "record.json"

    @property
    def checkpoints(self) -> Path:
        return self.path / "checkpoints"

    @property
    def artifacts(self) -> Path:
        return self.path / "artifacts"


class LabDir:
    """A lab's directory, in which every run is addressable by its ID (T1-D17).

    ``LabDir(path).run(run_id).checkpoints``. It computes paths and does no I/O: creating
    and writing them is up to the caller.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    @property
    def runs(self) -> Path:
        return self.root / "runs"

    def run(self, run_id: RunId) -> RunDir:
        """The directory of the run ``run_id``. Raises ``ValueError`` for a malformed ID."""
        if not _RUN_ID.fullmatch(run_id):
            raise ValueError(f"not a run ID: {run_id!r}")
        return RunDir(self.runs / run_id)
