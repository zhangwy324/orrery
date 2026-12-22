"""A scenario's report, made from the files in its result directory alone.

``render`` writes ``report.json``: UTF-8 with ``\\n`` line ends, the same bytes for the same
result directory on every platform. Its ``jobs`` hold each job's accounting, and what its
run tracked: per metric, how many Values it logged, and the first and last. The whole
history stays in ``tracking/``.
"""

import math
import os
from collections import Counter
from pathlib import Path

from pydantic import Field

from orrery.common import (
    ConfigError,
    Contract,
    Derivation,
    EventLog,
    FrozenMap,
    JobAccounting,
    JobCheckpointed,
    JobEnded,
    JobFailed,
    JobId,
    JobRestarted,
    JobStarted,
    JobState,
    JobSubmitted,
    LabEvent,
    LoggedValue,
    NodeDrained,
    NodeFailed,
    NodeResumed,
    NonBlank,
    Provenance,
    ResultDir,
    RunId,
    Unit,
    Value,
)
from orrery.results.tracker import SavedRun, read_tracked_runs


class _Metric(Contract):
    count: int = Field(ge=1)
    first: LoggedValue
    last: LoggedValue


class _Tracked(Contract):
    project: NonBlank
    finished: bool
    metrics: FrozenMap[_Metric]


class _Job(JobAccounting):
    """A job's accounting, its accelerator time in GPU-hours, and its tracked run if any."""

    tracked: _Tracked | None


class _Report(Contract):
    states: FrozenMap[int]  # how many jobs are in each state
    accelerator_time: Value  # the jobs' total
    jobs: tuple[_Job, ...]


def render(result_dir: ResultDir, out: Path) -> str:
    """Write ``report.json`` into ``out``, and return a short text summary to print.

    ``out`` is created if it is missing, and may be ``result_dir``'s own folder. Every
    ``Value`` is shown with its provenance, and a job's accelerator time and metrics with the
    source their derivations name, so a stand-in's numbers can be told from real ones. Times
    are the lab's virtual times.

    Raises ``ConfigError``, whose text says what is wrong with which file, for a result
    directory that is missing, incomplete or malformed; for a job whose accounting differs
    from its events in run, state, times, accelerators, failures or restarts; and for a
    tracked run that no job ran. A job without a tracked run, or a result directory without
    ``tracking/``, is refused only if the job's events hold a proxy's checkpoint, data
    record or eval result: otherwise the report says it has none. Raises
    ``OSError`` if the report cannot be written. Either way a ``report.json`` already in
    ``out`` is left as it was.
    """
    report = _read(result_dir)
    _replace(out / "report.json", (report.model_dump_json(indent=2) + "\n").encode())
    return _summary(report)


def _read(result: ResultDir) -> _Report:
    if not result.root.is_dir():
        raise ConfigError(result.root, ["there is no such directory"])
    for path in (result.accounting, result.events):
        if not path.exists():
            raise ConfigError(
                result.root,
                [f"it has no {path.name}, so it is not the result directory of a finished lab"],
            )
    records = result.read_accounting()
    log = result.read_events()
    _check_agreement(result, records, log)
    runs = _tracked_runs(result, records, log)
    return _Report(
        states=FrozenMap(Counter(record.state.value for record in records)),
        accelerator_time=_total(result, records),
        jobs=tuple(_job(record, runs.get(record.run_id)) for record in records),
    )


def _check_agreement(result: ResultDir, records: tuple[JobAccounting, ...], log: EventLog) -> None:
    """Refuse accounting that the events don't bear out, for any job in either file."""
    stories: dict[JobId, list[LabEvent]] = {}
    for event in log.events:
        if not isinstance(event, NodeFailed | NodeDrained | NodeResumed):
            stories.setdefault(event.job_id, []).append(event)
    told = {job_id: _told(story) for job_id, story in stories.items()}
    accounted = {
        r.job_id: (
            r.run_id,
            r.state,
            r.submit,
            r.start,
            r.end,
            r.accelerators,
            r.failures,
            r.restarts,
        )
        for r in records
    }
    wrong = [
        job_id
        for job_id in sorted(told.keys() | accounted.keys())
        if told.get(job_id) != accounted.get(job_id)
    ]
    if wrong:
        raise ConfigError(
            result.root,
            [f"accounting.json and events.jsonl disagree on job {job_id}" for job_id in wrong],
        )


def _told(story: list[LabEvent]) -> tuple[object, ...]:
    """What a job's events say of it, in the order ``_check_agreement`` compares."""
    run = state = submit = start = end = None
    accelerators = failures = restarts = 0
    for event in story:
        if isinstance(event, JobSubmitted):
            run, state, submit = event.run_id, JobState.PENDING, event.t
        elif isinstance(event, JobStarted):
            state, start = JobState.RUNNING, event.t
            accelerators = event.placement.accelerator_count
        elif isinstance(event, JobFailed):
            state = JobState.PENDING  # until it restarts
            failures += 1
        elif isinstance(event, JobRestarted):
            state = JobState.RUNNING
            restarts += 1
        elif isinstance(event, JobEnded):
            state, end = event.state, event.t
    return (run, state, submit, start, end, accelerators, failures, restarts)


def _tracked_runs(
    result: ResultDir, records: tuple[JobAccounting, ...], log: EventLog
) -> dict[RunId, SavedRun]:
    saved = read_tracked_runs(result.tracking) if result.tracking.exists() else ()
    runs = {run.record.run_id: run for run in saved}
    strays = [run_id for run_id in runs if run_id not in {r.run_id for r in records}]
    if strays:
        raise ConfigError(result.tracking, [f"no job ran {run_id}" for run_id in strays])
    # Only a training or eval proxy leaves one of these, and its run is tracked. A proxy that
    # crashed is no proof: it may be a serving job's, which has no tracked run.
    left_something = {
        e.run_id
        for e in log.events
        if (isinstance(e, JobCheckpointed | JobEnded) and e.checkpoint is not None)
        or (isinstance(e, JobEnded) and (e.data or e.eval_result is not None))
    }
    missing = [r for r in records if r.run_id in left_something and r.run_id not in runs]
    if missing:
        raise ConfigError(
            result.tracking,
            [f"job {r.job_id} ran a proxy, but its run {r.run_id} is missing" for r in missing],
        )
    return runs


def _total(result: ResultDir, records: tuple[JobAccounting, ...]) -> Value:
    """The jobs' accelerator time summed: Modeled, as each job's is by contract."""
    times = [record.accelerator_time.to(Unit.GPU_H) for record in records]
    bands = [(t.magnitude, t.magnitude) if t.band is None else t.band for t in times]
    try:
        magnitude = math.fsum(t.magnitude for t in times)
        band = (math.fsum(low for low, _ in bands), math.fsum(high for _, high in bands))
    except OverflowError as error:
        raise ConfigError(
            result.accounting, ["the jobs' accelerator times are too large to add up"]
        ) from error
    return Value(
        magnitude=magnitude,
        unit=Unit.GPU_H,
        provenance=Provenance.MODELED,
        band=band if any(t.band is not None for t in times) else None,
        derivation=Derivation(
            formula="the sum of every job's accelerator_time", source="accounting.json"
        ),
    )


def _job(record: JobAccounting, run: SavedRun | None) -> _Job:
    tracked = None
    if run is not None:
        metrics = {
            key: _Metric(count=len(values), first=values[0], last=values[-1])
            for key, values in run.history.items()
        }
        tracked = _Tracked(project=run.project, finished=run.finished, metrics=FrozenMap(metrics))
    hours = record.accelerator_time.to(Unit.GPU_H)
    return _Job.model_validate({**dict(record), "accelerator_time": hours, "tracked": tracked})


def _replace(path: Path, data: bytes) -> None:
    """Write ``path`` whole or not at all: a reader never sees part of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        partial.write_bytes(data)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)


# The text. It is ASCII but for names a run chose and sources, so any terminal can print it.


def _summary(report: _Report) -> str:
    if not report.jobs:
        return "No jobs were submitted."
    counts = ", ".join(f"{count} {state}" for state, count in report.states.items())
    lines = [
        f"Jobs: {len(report.jobs)} ({counts})",
        f"Accelerator time: {_value(report.accelerator_time)}",
    ]
    for job in report.jobs:
        lines += ["", *_job_lines(job)]
    return "\n".join(lines)


def _job_lines(job: _Job) -> list[str]:
    lines = [
        f"Job {job.job_id} ({job.run_id}): {job.state}",
        f"  Simulated time: {_timeline(job)}",
        f"  Accelerator time: {_value(job.accelerator_time)}",
        f"    from: {_source(job.accelerator_time)}",
    ]
    if job.accelerators:
        lines.append(f"  Accelerators: {job.accelerators:,}")
    if job.failures:
        lines.append(f"  Failures: {job.failures:,}, restarts: {job.restarts:,}")
    if job.tracked is None:
        lines.append("  Tracked metrics: none, the job has no tracked run")
    elif not job.tracked.metrics:
        lines.append("  Tracked metrics: none logged")
    else:
        lines.append("  Tracked metrics:")
        lines += [f"    {_name(key)}: {_metric(m)}" for key, m in job.tracked.metrics.items()]
        lines += _metric_sources(job.tracked.metrics)
    return lines


def _metric_sources(metrics: FrozenMap[_Metric]) -> list[str]:
    """Where the metrics' values shown came from: said once if they all share a source."""
    sources: dict[str, str] = {}
    for key, metric in metrics.items():
        first, last = _source(metric.first.value), _source(metric.last.value)
        sources[key] = first if first == last else f"{first} -> {last}"
    if len(set(sources.values())) == 1:
        return [f"  Metrics from: {next(iter(sources.values()))}"]
    return ["  Metrics from:", *(f"    {_name(key)}: {s}" for key, s in sources.items())]


def _source(value: Value) -> str:
    if value.derivation is None or value.derivation.source is None:
        return "not stated"
    return _name(value.derivation.source)


def _timeline(job: _Job) -> str:
    parts = [f"submitted at {_duration(job.submit)}"]
    if job.queue_wait is not None:
        parts.append(f"started {_duration(job.queue_wait)} later")
    if job.elapsed is not None:
        parts.append(f"ended {_duration(job.elapsed)} after that")
    elif job.end is not None:
        parts.append(f"ended {_duration(job.end - job.submit)} later without starting")
    elif job.start is None:
        parts.append("not started yet")
    else:
        parts.append("not ended yet")
    return ", ".join(parts)


def _duration(seconds: float) -> str:
    for size, unit in ((86400, "d"), (3600, "h"), (60, "min")):
        if seconds >= size:
            return f"{seconds / size:,.1f} {unit}"
    return f"{seconds:.4g} s"


def _metric(metric: _Metric) -> str:
    last = f"{_value(metric.last.value)} at step {metric.last.step:,}"
    if metric.count == 1:
        return last
    first = f"{_value(metric.first.value)} at step {metric.first.step:,}"
    return f"{first} -> {last}"


def _value(value: Value) -> str:
    """The Value to about four digits, with its unit, band and provenance."""
    unit = "" if value.unit is Unit.ONE else f" {value.unit}"
    band = ""
    if value.band is not None:
        low, high = value.band
        band = f", {_number(low)} to {_number(high)}"
    return f"{_number(value.magnitude)}{unit} ({value.provenance}{band})"


def _number(number: float) -> str:
    return f"{number:,.0f}" if 1000 <= abs(number) < 1e15 else f"{number:.4g}"


def _name(name: str) -> str:
    """``name``, quoted and escaped if it would break the line or drive the terminal."""
    return name if name.isprintable() else ascii(name)
