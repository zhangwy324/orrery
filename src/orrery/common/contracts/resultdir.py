"""A scenario's result directory: its lab directory and what box 4 writes for box 5 (GAP-1).

A result directory is a ``LabDir`` (every run's record, checkpoints and artifacts) with
three files box 4 writes when a scenario ends (T13-D7):

- ``scenario.yaml``, the scenario's config as it was given;
- ``events.jsonl``, the lab's events, one JSON object per line, in order;
- ``accounting.json``, every job's ``JobAccounting``, by job ID.

``metrics/`` and ``tracking/`` hold box 5's metric store and tracker, in box 5's own
formats. ``render(result_dir)`` reads them all. The files are UTF-8 with ``\\n`` line ends,
written the same way on every platform, so the same lab history gives the same bytes
(NFR-1).
"""

from collections.abc import Iterable
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from orrery.common.contracts.events import EventLog, JobAccounting, LabEvent
from orrery.common.core import ConfigError, LabDir, escape_json_line_breaks

_EVENT: TypeAdapter[LabEvent] = TypeAdapter(LabEvent)
_ACCOUNTING: TypeAdapter[tuple[JobAccounting, ...]] = TypeAdapter(tuple[JobAccounting, ...])


class ResultDir(LabDir):
    """A scenario's result directory. Paths only, like ``LabDir``, with readers and writers."""

    @property
    def scenario(self) -> Path:
        return self.root / "scenario.yaml"

    @property
    def events(self) -> Path:
        return self.root / "events.jsonl"

    @property
    def accounting(self) -> Path:
        return self.root / "accounting.json"

    @property
    def metrics(self) -> Path:
        """Box 5's metric store."""
        return self.root / "metrics"

    @property
    def tracking(self) -> Path:
        """Box 5's tracker."""
        return self.root / "tracking"

    def write_events(self, log: EventLog) -> None:
        """Write ``log`` to ``events.jsonl``, replacing what was there."""
        lines = (_json(_EVENT.dump_json(event)) + "\n" for event in log.events)
        _write(self.events, "".join(lines))

    def read_events(self) -> EventLog:
        """Parse ``events.jsonl`` strictly; ``ConfigError`` names the line that fails."""
        text = _read(self.events)
        if "\r" in text:
            raise ConfigError(self.events, ["a line ends in \\r: lines end in \\n alone"])
        events: list[LabEvent] = []
        for number, line in enumerate(text.split("\n")[:-1] if text else (), start=1):
            try:
                events.append(_EVENT.validate_json(line))
            except ValidationError as error:
                raise ConfigError(self.events, [f"line {number}: {error}"]) from error
        if text and not text.endswith("\n"):
            raise ConfigError(self.events, ["the last line has no line end"])
        try:
            return EventLog(events=tuple(events))
        except ValidationError as error:
            raise ConfigError(self.events, [str(error)]) from error

    def write_accounting(self, records: Iterable[JobAccounting]) -> None:
        """Write ``records`` to ``accounting.json``, sorted by job ID, one per job."""
        ordered = _by_job(tuple(records))
        _write(self.accounting, _json(_ACCOUNTING.dump_json(ordered, indent=2)) + "\n")

    def read_accounting(self) -> tuple[JobAccounting, ...]:
        """Parse ``accounting.json`` strictly: records sorted by job ID, one per job."""
        text = _read(self.accounting)
        if "\r" in text:
            raise ConfigError(self.accounting, ["a line ends in \\r: lines end in \\n alone"])
        try:
            records = _ACCOUNTING.validate_json(text)
            if _by_job(records) != records:
                raise ValueError("records are not sorted by job ID")
        except (ValidationError, ValueError) as error:
            raise ConfigError(self.accounting, [str(error)]) from error
        return records


def _by_job(records: tuple[JobAccounting, ...]) -> tuple[JobAccounting, ...]:
    ids = [r.job_id for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError("a job has more than one accounting record")
    return tuple(sorted(records, key=lambda r: r.job_id))


def _json(data: bytes) -> str:
    """A ``TypeAdapter``'s JSON as text, written as ``Contract.model_dump_json()`` would."""
    return escape_json_line_breaks(data.decode())


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _read(path: Path) -> str:
    try:
        return path.read_bytes().decode("utf-8")  # no newline translation
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError(path, [str(error)]) from error
