"""Experiment tracking kept in files, and the reader that gets the runs back from them.

Each tracked run is one file, ``<run_id>.jsonl``: UTF-8, one JSON object per line, in the
order the calls were made. ``init`` writes the first line; each ``log`` and
``log_artifact`` adds one, and the first ``finish`` the last::

    {"kind":"init","project":"p","record":{...}}
    {"kind":"log","step":0,"t":0.0,"values":{"train/loss":{...}}}
    {"kind":"artifact","artifact":{"name":"loss-curve","path":"plots/loss.png"}}
    {"kind":"finish"}
"""

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, ValidationError, field_validator

from orrery.common import (
    ArtifactRef,
    ConfigError,
    Contract,
    FrozenMap,
    InMemoryTrackedRun,
    LoggedValue,
    NonBlank,
    RunRecord,
    TrackedRun,
    Value,
    VirtualTime,
)


class _Init(Contract):
    kind: Literal["init"] = "init"
    project: NonBlank
    record: RunRecord


class _Log(Contract):
    kind: Literal["log"] = "log"
    step: int = Field(ge=0)
    t: VirtualTime | None
    values: FrozenMap[Value]

    @field_validator("values")
    @classmethod
    def _named_values(cls, values: FrozenMap[Value]) -> FrozenMap[Value]:
        for name in values:
            if not name or name.isspace():
                raise ValueError(f"the name {name!r} is blank")
        return values


class _Artifact(Contract):
    kind: Literal["artifact"] = "artifact"
    artifact: ArtifactRef


class _Finish(Contract):
    kind: Literal["finish"] = "finish"


type _Line = _Init | _Log | _Artifact | _Finish
_LINE: TypeAdapter[_Line] = TypeAdapter(Annotated[_Line, Field(discriminator="kind")])


def _file_name(record: RunRecord) -> str:
    return f"{record.run_id}.jsonl"


class FileTracker:
    """A ``Tracker`` that writes each run to a file in ``folder``, as the calls are made.

    It creates ``folder`` if it is missing. Every call that records something has written
    it when it returns, so ``read_tracked_runs`` finds it even if the process then dies. A
    run whose file is already in the folder is refused, whichever tracker wrote it. A file
    that cannot be written raises ``OSError``; the run's file may then lack that call or
    end part way through it. It passes ``check_tracker``.
    """

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self._folder = folder

    def init(self, record: RunRecord, project: str) -> TrackedRun:
        return _FileTrackedRun(self._folder, _Init(record=record, project=project))


class _FileTrackedRun(InMemoryTrackedRun):
    """A run kept in memory, which decides what is refused, and in its file."""

    def __init__(self, folder: Path, init: _Init) -> None:
        super().__init__(init.record, init.project)
        self._path = folder / _file_name(init.record)
        try:
            self._write(init, "xb")  # refuses a file that exists
        except FileExistsError as error:
            raise ValueError(f"the run {init.record.run_id} is already tracked") from error

    def _write(self, line: _Line, mode: Literal["xb", "ab"] = "ab") -> None:
        data = (line.model_dump_json() + "\n").encode()  # may refuse, so before the file opens
        with self._path.open(mode) as file:
            file.write(data)

    def log(self, values: Mapping[str, Value], step: int, t: VirtualTime | None) -> None:
        super().log(values, step, t)
        self._write(_Log(step=step, t=t, values=FrozenMap(values)))

    def log_artifact(self, name: str, path: str) -> None:
        super().log_artifact(name, path)
        self._write(_Artifact(artifact=ArtifactRef(name=name, path=path)))

    def finish(self) -> None:
        if not self.finished:
            super().finish()
            self._write(_Finish())


class SavedRun(Contract):
    """A tracked run as its file holds it.

    ``history`` maps every key the run logged to its Values, in the order logged.
    ``finished`` is false if the run was still going, or its process died.
    """

    record: RunRecord
    project: NonBlank
    finished: bool
    history: FrozenMap[tuple[LoggedValue, ...]]
    artifacts: tuple[ArtifactRef, ...]


def read_tracked_runs(folder: Path) -> tuple[SavedRun, ...]:
    """Every run a ``FileTracker`` wrote in ``folder``, in the order of their run numbers.

    The files are parsed strictly, by the rules the tracker itself keeps. ``ConfigError``
    names the file, and the line where there is one, for a line that is malformed, cut
    short or breaks those rules, and for anything in the folder that is not a run's file.
    A missing folder is refused too; an empty one holds no runs.
    """
    try:
        paths = sorted(folder.iterdir())
    except OSError as error:
        raise ConfigError.unreadable(folder, error) from error
    runs = [_read_run(path) for path in paths]
    return tuple(sorted(runs, key=lambda run: int(run.record.run_id.removeprefix("run-"))))


def _read_run(path: Path) -> SavedRun:
    try:
        text = path.read_bytes().decode("utf-8")  # no newline translation
    except (OSError, UnicodeDecodeError) as error:
        raise ConfigError.unreadable(path, error) from error
    if "\r" in text:
        number = text.count("\n", 0, text.index("\r")) + 1
        raise ConfigError(path, [f"line {number}: has a \\r, but lines end in \\n alone"])
    *lines, rest = text.split("\n")
    if rest:
        raise ConfigError(path, [f"line {len(lines) + 1}: the last line has no line end"])
    run: InMemoryTrackedRun | None = None
    keys: set[str] = set()
    for number, text_line in enumerate(lines, start=1):
        try:
            line = _LINE.validate_json(text_line)
            if isinstance(line, _Init):
                if run is not None:
                    raise ValueError("the run has already started")
                if path.name != _file_name(line.record):
                    raise ValueError(f"the file of {line.record.run_id} has another name")
                run = InMemoryTrackedRun(line.record, line.project)
            elif run is None:
                raise ValueError("a run's file starts with its init line")
            elif run.finished:
                raise ValueError("the run is finished")
            elif isinstance(line, _Log):
                run.log(line.values, line.step, line.t)
                keys.update(line.values)
            elif isinstance(line, _Artifact):
                run.log_artifact(line.artifact.name, line.artifact.path)
            else:
                run.finish()
        except ValidationError as error:
            raise ConfigError.invalid(path, error, number) from error
        except ValueError as error:
            raise ConfigError(path, [f"line {number}: {error}"]) from error
    if run is None:
        raise ConfigError(path, ["the file is empty"])
    return SavedRun(
        record=run.record,
        project=run.project,
        finished=run.finished,
        history=FrozenMap({key: run.history(key) for key in keys}),
        artifacts=run.artifacts(),
    )
