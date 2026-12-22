"""A scenario's result directory: its lab directory and what box 4 writes for box 5.

A result directory is a ``LabDir`` (every run's record, checkpoints and artifacts) with
three files box 4 writes when a scenario ends:

- ``scenario.yaml``, the scenario's config as it was given;
- ``events.jsonl``, the lab's events, one JSON object per line, in order;
- ``accounting.json``, every job's ``JobAccounting``, by job ID.

``metrics/`` and ``tracking/`` hold box 5's metric store and tracker, in box 5's own
formats. ``render(result_dir, out)`` makes the report. The files are UTF-8 with ``\\n`` line ends,
written the same way on every platform, so the same lab history gives the same bytes.
"""

from collections.abc import Iterable, Sequence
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
        events: list[LabEvent] = []
        for number, line in enumerate(text.split("\n")[:-1] if text else (), start=1):
            try:
                events.append(_EVENT.validate_json(line))
            except ValidationError as error:
                raise ConfigError.invalid(self.events, error, number) from error
        if text and not text.endswith("\n"):
            number = len(events) + 1
            raise ConfigError(self.events, [f"line {number}: the last line has no line end"])
        try:
            return EventLog(events=tuple(events))
        except ValidationError as error:
            number, error = _first_refusal(events, error)
            raise ConfigError.invalid(self.events, error, number) from error

    def write_accounting(self, records: Iterable[JobAccounting]) -> None:
        """Write ``records`` to ``accounting.json``, sorted by job ID, one per job."""
        ordered = _by_job(tuple(records))
        _write(self.accounting, _json(_ACCOUNTING.dump_json(ordered, indent=2)) + "\n")

    def read_accounting(self) -> tuple[JobAccounting, ...]:
        """Parse ``accounting.json`` strictly: records sorted by job ID, one per job."""
        text = _read(self.accounting)
        try:
            records = _ACCOUNTING.validate_json(text)
            if _by_job(records) != records:
                raise ValueError("records are not sorted by job ID")
        except ValidationError as error:
            raise ConfigError.invalid(self.accounting, error) from error
        except ValueError as error:
            raise ConfigError(self.accounting, [str(error)]) from error
        return records


def _first_refusal(
    events: Sequence[LabEvent], refusal: ValidationError
) -> tuple[int, ValidationError]:
    """The line of the first event that cannot follow those before it, and what is wrong.

    ``refusal`` is ``EventLog``'s for all the ``events``. A log is refused for an event that
    cannot follow those before it, so every longer log is refused too, and halving finds it.
    """
    good, bad = 0, len(events)  # the first ``good`` events make a log, the first ``bad`` don't
    while bad - good > 1:
        middle = (good + bad) // 2
        try:
            EventLog(events=tuple(events[:middle]))
            good = middle
        except ValidationError as error:
            bad, refusal = middle, error
    return bad, refusal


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
        text = path.read_bytes().decode("utf-8")  # no newline translation
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError.unreadable(path, error) from error
    if "\r" in text:
        number = text.count("\n", 0, text.index("\r")) + 1
        raise ConfigError(path, [f"line {number}: has a \\r, but lines end in \\n alone"])
    return text
