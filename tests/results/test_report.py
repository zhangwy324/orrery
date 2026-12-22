import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from orrery.common import (
    CheckpointRef,
    ConfigError,
    Derivation,
    EvalResult,
    EventLog,
    FakeLab,
    FakeRunner,
    Infeasible,
    JobAccounting,
    JobCheckpointed,
    JobEnded,
    JobFailed,
    JobFailure,
    JobId,
    JobRequest,
    JobRestarted,
    JobStarted,
    JobState,
    JobSubmitted,
    LabEvent,
    LabScript,
    Placement,
    Provenance,
    ResultDir,
    RunId,
    RunRecord,
    ScriptedFailure,
    Unit,
    Value,
    VirtualTime,
    fixtures,
)
from orrery.results import FileTracker, render

DAY = 86400.0
HOUR = 3600.0


class _Scenario:
    """A fake lab in a result directory, tracking its runs in files."""

    def __init__(
        self, root: Path, script: LabScript | None = None, *, tracked: bool = True
    ) -> None:
        self.result = ResultDir(root)
        self.lab = FakeLab(
            fixtures.multi_rack_cluster(),
            self.result,
            runner=FakeRunner(self.result) if tracked else None,
            tracker=FileTracker(self.result.tracking) if tracked else None,
            script=script,
        )

    def submit(self, request: JobRequest) -> JobId:
        resolved = self.lab.resolve(request)
        assert not isinstance(resolved, Infeasible)
        return self.lab.submit(
            self.lab.confirm(resolved, accept_defaults=True, accept_conflicts=True)
        )

    def write(self, at: float) -> ResultDir:
        self.lab.run_until(VirtualTime(at))
        self.result.root.mkdir(exist_ok=True)
        self.lab.write_results(self.result)
        return self.result


@pytest.fixture(scope="module")
def _finished(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The files of a lab whose one job, with a proxy, completed."""
    scenario = _Scenario(tmp_path_factory.mktemp("finished"))
    scenario.submit(fixtures.short_training_request())
    return scenario.write(400 * DAY).root


@pytest.fixture
def finished(_finished: Path, tmp_path: Path) -> ResultDir:
    root = tmp_path / "result"
    shutil.copytree(_finished, root)
    return ResultDir(root)


def _json(out: Path) -> Any:
    return json.loads((out / "report.json").read_bytes())


def _hours(magnitude: float, band: tuple[float, float] | None = None) -> Value:
    return Value(magnitude=magnitude, unit=Unit.GPU_H, provenance=Provenance.MODELED, band=band)


def _running(result: ResultDir, *times: Value, runs: tuple[int, ...] | None = None) -> None:
    """Write the files of a lab with one running job for each of ``times``."""
    events: list[LabEvent] = []
    records: list[JobAccounting] = []
    for n, (time, run) in enumerate(zip(times, runs or range(1, len(times) + 1), strict=True)):
        job, run_id, zero = JobId(n + 1), RunId(f"run-{run}"), VirtualTime(0)
        where = Placement(cluster="c", nodes=(n,), accelerators_per_node=8)
        events.append(JobSubmitted(seq=2 * n, t=zero, job_id=job, run_id=run_id))
        events.append(JobStarted(seq=2 * n + 1, t=zero, job_id=job, run_id=run_id, placement=where))
        records.append(
            JobAccounting(
                job_id=job,
                run_id=run_id,
                state=JobState.RUNNING,
                submit=zero,
                start=zero,
                accelerators=8,
                accelerator_time=time,
            )
        )
    result.write_events(EventLog(events=tuple(events)))
    result.write_accounting(records)


def _track(result: ResultDir, *logs: dict[str, Value]) -> None:
    """Track run 1 with one log a step, from step 1."""
    record = RunRecord.model_validate(
        {**dict(fixtures.tiny_dense_run_record()), "run_id": RunId("run-1")}
    )
    run = FileTracker(result.tracking).init(record, "p")
    for step, values in enumerate(logs, start=1):
        run.log(values, step, VirtualTime(step))


# What a report says.


def test_a_completed_jobs_report_has_its_accounting_and_metrics(finished: ResultDir) -> None:
    text = render(finished, finished.root)

    report = _json(finished.root)
    (record,) = finished.read_accounting()
    (job,) = report["jobs"]
    tracked = job.pop("tracked")
    assert job == json.loads(record.model_dump_json())
    assert report["states"] == {"COMPLETED": 1}
    lines = [
        json.loads(line) for line in (finished.tracking / "run-1.jsonl").read_text().splitlines()
    ]
    logs = [line for line in lines if line["kind"] == "log"]
    assert tracked["project"] == "lab"
    assert tracked["finished"] is True
    assert set(tracked["metrics"]) == set(logs[0]["values"])
    for key, metric in tracked["metrics"].items():
        assert metric["count"] == len(logs) > 100
        for name, log in (("first", logs[0]), ("last", logs[-1])):
            assert metric[name] == {
                "step": log["step"],
                "t": log["t"],
                "value": log["values"][key],
            }
    assert "Job 1 (run-1): COMPLETED" in text
    assert len(text.splitlines()) < 15  # a summary, however many steps


def test_the_summary_reads_as_expected(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    result.write_events(fixtures.training_job_events())
    result.write_accounting([fixtures.training_job_accounting()])
    loss = Value(magnitude=2.34567, unit=Unit.ONE, provenance=Provenance.MEASURED)
    speed = Value(
        magnitude=54321.6, unit=Unit.TOKENS_PER_S, provenance=Provenance.EXTRAPOLATED, band=(5, 6e4)
    )
    first = Value(magnitude=250, unit=Unit.PERCENT, provenance=Provenance.ASSUMED)
    _track(result, {"loss": first}, *[{"loss": loss}] * 1233, {"loss": loss, "speed": speed})

    assert render(result, tmp_path) == (
        "Jobs: 1 (1 COMPLETED)\n"
        "Accelerator time: 20 GPU-h (modeled)\n"
        "\n"
        "Job 1 (run-1): COMPLETED\n"
        "  Simulated time: submitted at 0 s, started 0 s later, ended 3.0 h after that\n"
        "  Accelerator time: 20 GPU-h (modeled)\n"
        "    from: fixture\n"
        "  Accelerators: 8\n"
        "  Failures: 1, restarts: 1\n"
        "  Tracked metrics:\n"
        "    loss: 250 % (assumed) at step 1 -> 2.346 (measured) at step 1,235\n"
        "    speed: 54,322 tokens/s (extrapolated, 5 to 60,000) at step 1,235\n"
        "  Metrics from: not stated"
    )


def test_jobs_are_counted_by_the_state_they_are_in(tmp_path: Path) -> None:
    scenario = _Scenario(tmp_path)
    done = scenario.submit(fixtures.short_training_request())
    scenario.lab.run_until(VirtualTime(400 * DAY))
    cancelled = scenario.submit(fixtures.modeled_training_request())
    running = scenario.submit(fixtures.modeled_training_request())
    never_ran = scenario.submit(fixtures.modeled_training_request())
    waiting = scenario.submit(fixtures.modeled_training_request())
    scenario.lab.run_until(VirtualTime(401 * DAY))
    scenario.lab.cancel(cancelled)
    scenario.lab.cancel(never_ran)
    result = scenario.write(403 * DAY)

    text = render(result, tmp_path)

    report = _json(tmp_path)
    states = {job["job_id"]: job["state"] for job in report["jobs"]}
    assert states == {
        done: "COMPLETED",
        cancelled: "CANCELLED",
        running: "RUNNING",
        never_ran: "CANCELLED",
        waiting: "PENDING",
    }
    assert report["states"] == {"CANCELLED": 2, "COMPLETED": 1, "PENDING": 1, "RUNNING": 1}
    assert [job["tracked"] is None for job in report["jobs"]] == [False, True, True, True, True]
    assert text.startswith("Jobs: 5 (2 CANCELLED, 1 COMPLETED, 1 PENDING, 1 RUNNING)\n")
    blocks = text.split("\n\n")
    assert "submitted at 400.0 d, started 0 s later, ended 1.0 d after that" in blocks[2]
    assert "submitted at 400.0 d, started 1.0 d later, not ended yet" in blocks[3]
    assert "submitted at 400.0 d, ended 1.0 d later without starting" in blocks[4]
    assert "submitted at 400.0 d, not started yet" in blocks[5]
    assert "Accelerators: 128" in blocks[3]
    assert "Accelerators:" not in blocks[5]
    assert "Failures" not in blocks[3]
    assert "Tracked metrics: none, the job has no tracked run" in blocks[3]


def _ended(
    root: Path, state: JobState, left: dict[str, object] | None = None, *, failed: bool = False
) -> ResultDir:
    """Write the files of a lab whose one job, on 8 GPUs, ended after an hour in ``state``.

    If ``failed``, its proxy crashed twice on the way and it restarted once in between.
    """
    result = ResultDir(root)
    _running(result, _hours(8))
    job, run, when = JobId(1), RunId("run-1"), VirtualTime(60)
    events = list(result.read_events().events)
    if failed:
        crash = JobFailed(
            seq=2, t=when, job_id=job, run_id=run, cause=JobFailure.CRASH, lost_work=_hours(1)
        )
        where = Placement(cluster="c", nodes=(1,), accelerators_per_node=8)
        events.append(crash)
        events.append(JobRestarted(seq=3, t=when, job_id=job, run_id=run, placement=where))
        events.append(JobFailed.model_validate({**dict(crash), "seq": 4}))
    end = {"seq": len(events), "t": VirtualTime(HOUR), "job_id": job, "run_id": run}
    events.append(JobEnded.model_validate({**end, "state": state, **(left or {})}))
    result.write_events(EventLog(events=tuple(events)))
    (record,) = result.read_accounting()
    ended = {**dict(record), "state": state, "end": VirtualTime(HOUR)}
    ended |= {"failures": 2, "restarts": 1} if failed else {}
    result.write_accounting([JobAccounting.model_validate(ended)])
    return result


@pytest.mark.parametrize("state", [state for state in JobState if state.ended])
def test_a_job_is_reported_in_whichever_state_it_ended(tmp_path: Path, state: JobState) -> None:
    text = render(_ended(tmp_path, state), tmp_path)

    assert text.startswith(f"Jobs: 1 (1 {state.value})\n")
    assert f"Job 1 (run-1): {state.value}\n" in text
    assert "started 0 s later, ended 1.0 h after that" in text
    assert _json(tmp_path)["states"] == {state.value: 1}


def test_a_job_waiting_to_restart_is_reported_as_started(tmp_path: Path) -> None:
    script = LabScript(
        failures=(ScriptedFailure(t=VirtualTime(DAY), node=0),), repair_time=10 * DAY
    )
    scenario = _Scenario(tmp_path, script)
    scenario.submit(fixtures.short_training_request())

    text = render(scenario.write(2 * DAY), tmp_path)

    assert "Job 1 (run-1): PENDING" in text
    assert "started 0 s later, not ended yet" in text
    assert "Failures: 1, restarts: 0" in text
    assert _json(tmp_path)["jobs"][0]["tracked"]["finished"] is False


def test_a_job_running_again_after_its_restarts_is_reported(tmp_path: Path) -> None:
    script = LabScript(
        failures=tuple(ScriptedFailure(t=VirtualTime(day * DAY), node=0) for day in (1, 2))
    )
    scenario = _Scenario(tmp_path, script)
    scenario.submit(fixtures.short_training_request())

    text = render(scenario.write(3 * DAY), tmp_path)

    assert "Job 1 (run-1): RUNNING" in text
    assert "Failures: 2, restarts: 2" in text


def test_an_empty_lab_has_a_report(tmp_path: Path) -> None:
    result = _Scenario(tmp_path / "lab", tracked=False).write(0)

    assert render(result, tmp_path) == "No jobs were submitted."

    report = _json(tmp_path)
    assert report["jobs"] == []
    assert report["states"] == {}
    assert report["accelerator_time"]["magnitude"] == 0


# Where the numbers come from.

_FAKE_RUNNER = "fake runner (orrery.common.FakeRunner), which trains nothing"
_FAKE_HOURS = (
    "fake lab (orrery.common.FakeLab), with run times from "
    "fake performance model (orrery.common.FakePerformanceModel)"
)


def _loss(source: str | None) -> Value:
    return Value(
        magnitude=2,
        unit=Unit.ONE,
        provenance=Provenance.MEASURED,
        derivation=Derivation(formula="mean", source=source),
    )


def _sources(text: str) -> list[str]:
    """The text's lines from the one that introduces the metrics' sources."""
    lines = text.splitlines()
    return lines[next(n for n, line in enumerate(lines) if line.startswith("  Metrics from:")) :]


def test_a_report_says_that_a_stand_ins_numbers_are_one(finished: ResultDir) -> None:
    text = render(finished, finished.root)

    assert _sources(text) == [f"  Metrics from: {_FAKE_RUNNER}"]
    lines = text.splitlines()
    hours = next(n for n, line in enumerate(lines) if line.startswith("  Accelerator time:"))
    assert lines[hours + 1] == f"    from: {_FAKE_HOURS}"
    (job,) = _json(finished.root)["jobs"]
    assert job["accelerator_time"]["derivation"]["source"] == _FAKE_HOURS
    for metric in job["tracked"]["metrics"].values():
        for end in ("first", "last"):
            assert metric[end]["value"]["derivation"]["source"] == _FAKE_RUNNER


def test_a_report_of_real_numbers_mentions_no_stand_in(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    hours = Value(
        magnitude=8,
        unit=Unit.GPU_H,
        provenance=Provenance.MODELED,
        derivation=Derivation(formula="f", source="the lab"),
    )
    _running(result, hours)
    _track(result, {"loss": _loss("trainer on the host"), "eval": _loss("trainer on the host")})

    text = render(result, tmp_path)

    assert "  Accelerator time: 8 GPU-h (modeled)\n    from: the lab\n" in text
    assert _sources(text) == ["  Metrics from: trainer on the host"]
    assert "fake" not in text
    assert "fake" not in (tmp_path / "report.json").read_text(encoding="utf-8")


def test_a_report_says_which_metric_came_from_which_source(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(1))
    first = {"a\n": _loss("trainer"), "b": _loss(_FAKE_RUNNER), "c": _loss(None)}
    _track(result, first, {"b": _loss("trainer")}, {"a\n": _loss("trainer")})

    assert _sources(render(result, tmp_path)) == [
        "  Metrics from:",
        "    'a\\n': trainer",
        f"    b: {_FAKE_RUNNER} -> trainer",
        "    c: not stated",
    ]


def test_a_source_cannot_break_the_text(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(1))
    _track(result, {"loss": _loss("a\n\x1b[31m")})
    assert _sources(render(result, tmp_path)) == ["  Metrics from: 'a\\n\\x1b[31m'"]


# GPU-hours.


def test_the_total_is_the_sum_of_the_jobs_and_says_so(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    seconds = Value(magnitude=7200, unit=Unit.GPU_S, provenance=Provenance.MODELED)
    _running(result, _hours(10, band=(8, 13)), seconds)

    text = render(result, tmp_path)

    report = _json(tmp_path)
    assert report["accelerator_time"] == {
        "magnitude": 12,
        "unit": "GPU-h",
        "provenance": "modeled",
        "band": [10, 15],
        "derivation": {
            "formula": "the sum of every job's accelerator_time",
            "inputs": {},
            "source": "accounting.json",
        },
    }
    second = report["jobs"][1]["accelerator_time"]
    assert (second["magnitude"], second["unit"]) == (2, "GPU-h")
    assert "\nAccelerator time: 12 GPU-h (modeled, 10 to 15)\n" in text


def test_a_total_of_values_without_bands_has_none(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(10), _hours(2))
    render(result, tmp_path)
    assert _json(tmp_path)["accelerator_time"]["band"] is None


def test_accelerator_times_too_large_to_add_are_refused(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(1.5e308), _hours(1.5e308))
    with pytest.raises(ConfigError, match=r"accounting\.json: .*too large to add up"):
        render(result, tmp_path)


# The text's details.


@pytest.mark.parametrize(
    ("seconds", "shown"),
    [
        (59, "59 s"),
        (60, "1.0 min"),
        (3599, "60.0 min"),
        (HOUR, "1.0 h"),
        (DAY - HOUR, "23.0 h"),
        (DAY, "1.0 d"),
        (2000 * DAY, "2,000.0 d"),
    ],
)
def test_times_are_shown_in_a_unit_that_suits_them(
    tmp_path: Path, seconds: float, shown: str
) -> None:
    result = ResultDir(tmp_path)
    job, run = JobId(1), RunId("run-1")
    at = VirtualTime(seconds)
    result.write_events(EventLog(events=(JobSubmitted(seq=0, t=at, job_id=job, run_id=run),)))
    result.write_accounting(
        [
            JobAccounting(
                job_id=job,
                run_id=run,
                state=JobState.PENDING,
                submit=at,
                accelerator_time=_hours(0),
            )
        ]
    )
    assert f"submitted at {shown}, not started yet" in render(result, tmp_path)


@pytest.mark.parametrize(
    ("magnitude", "shown"),
    [
        (0.000123456, "0.0001235"),
        (999.4, "999.4"),
        (1000, "1,000"),
        (-1234.5, "-1,234"),
        (1e14, "100,000,000,000,000"),
        (1e15, "1e+15"),
    ],
)
def test_numbers_are_shown_to_a_readable_precision(
    tmp_path: Path, magnitude: float, shown: str
) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(1))
    _track(result, {"x": Value(magnitude=magnitude, unit=Unit.ONE, provenance=Provenance.ASSUMED)})
    assert f"    x: {shown} (assumed) at step 1" in render(result, tmp_path).splitlines()


def test_a_metrics_name_cannot_break_the_text(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(1))
    _track(result, {"a\n\x1b[31m\u2028": _hours(1), "perte/é": _hours(1)})

    text = render(result, tmp_path)

    assert "    'a\\n\\x1b[31m\\u2028': 1 GPU-h (modeled) at step 1" in text.splitlines()
    assert "    perte/é: 1 GPU-h (modeled) at step 1" in text.splitlines()


def test_a_tracked_run_that_logged_nothing_is_told_from_no_tracked_run(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(1), _hours(1))
    _track(result)
    blocks = render(result, tmp_path).split("\n\n")
    assert blocks[1].endswith("  Tracked metrics: none logged")
    assert blocks[2].endswith("  Tracked metrics: none, the job has no tracked run")


# The file.


def test_rendering_twice_gives_the_same_bytes_and_leaves_no_other_file(
    finished: ResultDir, tmp_path: Path
) -> None:
    before = {path.name for path in finished.root.iterdir()}
    text = render(finished, finished.root)
    data = (finished.root / "report.json").read_bytes()

    assert render(finished, finished.root) == text
    assert render(finished, tmp_path / "new" / "folder") == text

    assert (finished.root / "report.json").read_bytes() == data
    assert (tmp_path / "new" / "folder" / "report.json").read_bytes() == data
    assert b"\r" not in data
    assert data.endswith(b"}\n")
    assert data.startswith(b'{\n  "states"')
    assert {path.name for path in finished.root.iterdir()} == before | {"report.json"}


def test_a_report_that_cannot_be_put_in_place_leaves_the_old_one(
    finished: ResultDir, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "report.json").write_text("old")

    def refuse(*_: object) -> None:
        raise PermissionError("the file is in use")

    monkeypatch.setattr(os, "replace", refuse)
    with pytest.raises(PermissionError):
        render(finished, out)
    assert [path.name for path in out.iterdir()] == ["report.json"]
    assert (out / "report.json").read_text() == "old"


# Result directories that are refused.


type _Damage = Callable[[ResultDir], None]


def _without(name: str) -> _Damage:
    def damage(result: ResultDir) -> None:
        path = result.root / name
        shutil.rmtree(path) if path.is_dir() else path.unlink()

    return damage


def _cut(name: str, end: int) -> _Damage:
    def damage(result: ResultDir) -> None:
        path = result.root / name
        path.write_bytes(path.read_bytes()[:end])

    return damage


def _replaced(name: str, old: bytes, new: bytes, into: str | None = None) -> _Damage:
    def damage(result: ResultDir) -> None:
        data = (result.root / name).read_bytes()
        assert old in data
        (result.root / (into or name)).write_bytes(data.replace(old, new))

    return damage


_RUN = "tracking/run-1.jsonl"
_DISAGREE = "accounting.json and events.jsonl disagree on job 1"
_NO_RUN = "job 1 ran a proxy, but its run run-1 is missing"


@pytest.mark.parametrize(
    ("damage", "file", "problem"),
    [
        (_without(""), "", "there is no such directory"),
        (_without("accounting.json"), "", "it has no accounting.json, so it is not"),
        (_without("events.jsonl"), "", "it has no events.jsonl, so it is not"),
        (_cut("accounting.json", -20), "accounting.json", "Invalid JSON"),
        (_cut("events.jsonl", -1), "events.jsonl", "the last line has no line end"),
        (_cut(_RUN, -5), _RUN, "the last line has no line end"),
        (_replaced("accounting.json", b"COMPLETED", b"CANCELLED"), "", _DISAGREE),
        (_replaced("accounting.json", b"run-1", b"run-2"), "", _DISAGREE),
        (_cut("events.jsonl", 0), "", _DISAGREE),
        (
            _replaced(_RUN, b"run-1", b"run-5", "tracking/run-5.jsonl"),
            "tracking",
            "no job ran run-5",
        ),
        (_without("tracking"), "tracking", _NO_RUN),
        (_without(_RUN), "tracking", _NO_RUN),
    ],
)
def test_a_broken_result_directory_is_refused_and_nothing_is_written(
    finished: ResultDir,
    tmp_path: Path,
    damage: _Damage,
    file: str,
    problem: str,
) -> None:
    damage(finished)
    out = tmp_path / "out"
    with pytest.raises(ConfigError) as error:
        render(finished, out)
    assert error.value.path == finished.root / file
    assert problem in str(error.value)
    assert not out.exists()


def test_every_job_that_disagrees_is_named_in_order(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(1), _hours(1), _hours(1))
    records = result.read_accounting()
    _running(result, _hours(1), _hours(1), _hours(1), runs=(5, 2, 6))
    result.write_accounting(records)
    with pytest.raises(ConfigError) as error:
        render(result, tmp_path)
    assert error.value.problems == [
        "accounting.json and events.jsonl disagree on job 1",
        "accounting.json and events.jsonl disagree on job 3",
    ]


@pytest.mark.parametrize(
    "change",
    [
        {"start": VirtualTime(3)},
        {"end": VirtualTime(9)},
        {"accelerators": 9},
        {"failures": 1},
        {"restarts": 0},
    ],
    ids=lambda change: next(iter(change)),
)
def test_accounting_that_differs_from_the_events_is_refused(
    tmp_path: Path, change: dict[str, object]
) -> None:
    """The unchanged files render, so only the change can be what is refused."""
    result = _ended(tmp_path, JobState.TIMEOUT, failed=True)
    (record,) = result.read_accounting()
    render(result, tmp_path)
    result.write_accounting([JobAccounting.model_validate({**dict(record), **change})])
    with pytest.raises(ConfigError, match=_DISAGREE):
        render(result, tmp_path)


def test_a_waiting_jobs_accounting_is_held_to_its_events(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(0))
    result.write_events(EventLog(events=result.read_events().events[:1]))
    with pytest.raises(ConfigError, match=_DISAGREE):  # the events never start it
        render(result, tmp_path)

    def waiting(submit: float) -> JobAccounting:
        return JobAccounting(
            job_id=JobId(1),
            run_id=RunId("run-1"),
            state=JobState.PENDING,
            submit=VirtualTime(submit),
            accelerator_time=_hours(0),
        )

    result.write_accounting([waiting(1)])
    with pytest.raises(ConfigError, match=_DISAGREE):
        render(result, tmp_path)
    result.write_accounting([waiting(0)])
    assert "PENDING" in render(result, tmp_path)


def test_a_job_whose_proxy_crashed_before_leaving_anything_is_reported_without_a_run(
    tmp_path: Path,
) -> None:
    """Its events don't say whether the proxy was a serving job's, which is never tracked."""
    result = _ended(tmp_path, JobState.FAILED, failed=True)
    assert "Tracked metrics: none, the job has no tracked run" in render(result, tmp_path)


def test_a_job_in_the_events_alone_is_refused(finished: ResultDir) -> None:
    finished.write_accounting([])
    with pytest.raises(ConfigError, match=_DISAGREE):
        render(finished, finished.root)


_CHECKPOINT = CheckpointRef(run_id=RunId("run-1"), step=1)


@pytest.mark.parametrize(
    "left",
    [
        {"checkpoint": _CHECKPOINT},
        {"data": (fixtures.fineweb_edu_data_record(),)},
        {
            "eval_result": EvalResult.model_validate(
                {**dict(fixtures.tiny_dense_eval_result()), "run_id": RunId("run-1")}
            )
        },
    ],
    ids=lambda left: next(iter(left)),
)
def test_whatever_a_proxy_left_at_its_end_shows_that_its_run_is_missing(
    tmp_path: Path, left: dict[str, object]
) -> None:
    result = _ended(tmp_path, JobState.COMPLETED, left)
    with pytest.raises(ConfigError, match=_NO_RUN):
        render(result, tmp_path)


def test_a_running_jobs_checkpoint_shows_that_its_run_is_missing(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    _running(result, _hours(1))
    saved = JobCheckpointed(
        seq=2, t=VirtualTime(1), job_id=JobId(1), run_id=RunId("run-1"), checkpoint=_CHECKPOINT
    )
    result.write_events(EventLog(events=(*result.read_events().events, saved)))
    with pytest.raises(ConfigError, match=_NO_RUN):
        render(result, tmp_path)


def test_a_lab_that_ran_no_proxy_needs_no_tracking_folder(tmp_path: Path) -> None:
    scenario = _Scenario(tmp_path, tracked=False)
    scenario.submit(fixtures.modeled_training_request())
    result = scenario.write(4000 * DAY)
    assert not result.tracking.exists()
    text = render(result, tmp_path)
    assert "Job 1 (run-1): COMPLETED" in text
    assert "Tracked metrics: none, the job has no tracked run" in text
