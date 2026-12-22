from pathlib import Path

import pytest
from pydantic import ValidationError

from orrery.common import (
    CheckpointRef,
    Component,
    ConfigError,
    Derivation,
    EvalResult,
    EventLog,
    FailureCause,
    FrozenMap,
    JobAccounting,
    JobEnded,
    JobFailed,
    JobFailure,
    JobId,
    JobState,
    JobSubmitted,
    LabDir,
    LabEvent,
    NodeDrained,
    NodeFailed,
    Provenance,
    ResultDir,
    RunId,
    Unit,
    Value,
    VirtualTime,
    check_round_trip,
    fixtures,
)

_RUN = RunId("run-1")
_JOB_ID = JobId(1)


def _events() -> list[LabEvent]:
    return list(fixtures.training_job_events().events)


def _with(event: LabEvent, **fields: object) -> LabEvent:
    return event.model_validate({**dict(event), **fields})


def _log(events: list[LabEvent]) -> EventLog:
    return EventLog(events=tuple(events))


def _renumbered(events: list[LabEvent]) -> list[LabEvent]:
    return [_with(event, seq=seq) for seq, event in enumerate(events)]


def test_the_event_and_accounting_fixtures_round_trip() -> None:
    check_round_trip(fixtures.training_job_events())
    check_round_trip(fixtures.training_job_accounting())
    for event in fixtures.training_job_events().events:
        check_round_trip(event)


def test_an_event_log_tells_each_jobs_story_in_order() -> None:
    log = fixtures.training_job_events()
    kinds = [e.kind for e in log.of_job(JobId(1))]
    assert kinds == [
        "job_submitted",
        "job_started",
        "job_checkpointed",
        "job_failed",
        "job_restarted",
        "job_ended",
    ]
    (ended,) = log.ended()
    assert ended.state is JobState.COMPLETED
    assert ended.data == (fixtures.fineweb_edu_data_record(),)
    assert log.of_job(JobId(2)) == ()


def test_events_are_numbered_from_zero_without_gaps() -> None:
    events = _events()
    with pytest.raises(ValidationError, match="event 1 has seq 2"):
        _log([events[0], *events[2:]])
    shifted = [_with(e, seq=e.seq + 1) for e in events]
    with pytest.raises(ValidationError, match="event 0 has seq 1"):
        _log(shifted)


def test_events_never_go_back_in_time() -> None:
    events = _events()
    events[3] = _with(events[3], t=VirtualTime(1000))
    with pytest.raises(ValidationError, match="event 3 is earlier than event 2"):
        _log(events)


def test_a_job_is_submitted_first_and_once() -> None:
    events = _events()
    with pytest.raises(ValidationError, match="first event is job_started"):
        _log(_renumbered(events[1:]))
    with pytest.raises(ValidationError, match="submitted twice"):
        _log(_renumbered([events[0], *events]))


def test_a_job_runs_only_once_started() -> None:
    events = _events()
    with pytest.raises(ValidationError, match="job_checkpointed event before it started"):
        _log(_renumbered([events[0], events[2]]))
    with pytest.raises(ValidationError, match="starts twice"):
        _log(_renumbered([events[0], events[1], events[1]]))


def test_a_job_restarts_only_after_a_failure() -> None:
    events = _events()
    with pytest.raises(ValidationError, match="restarts without failing"):
        _log(_renumbered([events[0], events[1], events[7]]))
    with pytest.raises(ValidationError, match="restarts without failing"):
        _log(_renumbered([*events[:8], events[7]]))


def test_a_failed_job_only_restarts_or_ends() -> None:
    events = _events()
    failed = [events[0], events[1], events[4]]
    later = VirtualTime(6000)
    with pytest.raises(ValidationError, match="job_checkpointed event before it restarts"):
        _log(_renumbered([*failed, _with(events[2], t=later)]))
    with pytest.raises(ValidationError, match="job_failed event before it restarts"):
        _log(_renumbered([*failed, _with(events[4], t=later)]))
    completed = _with(events[8], t=later)
    with pytest.raises(ValidationError, match="completes without restarting"):
        _log(_renumbered([*failed, completed]))
    ended = _with(events[8], t=later, state=JobState.NODE_FAIL, checkpoint=None, data=())
    assert _log(_renumbered([*failed, ended])).ended()[0].state is JobState.NODE_FAIL


@pytest.mark.parametrize("state", [JobState.COMPLETED, JobState.FAILED, JobState.TIMEOUT])
def test_a_job_that_never_started_ends_only_cancelled(state: JobState) -> None:
    events = _events()
    never = _with(events[8], state=state, checkpoint=None, data=())
    with pytest.raises(ValidationError, match=f"ends {state} without starting"):
        _log(_renumbered([events[0], never]))
    cancelled = _with(never, state=JobState.CANCELLED)
    assert _log(_renumbered([events[0], cancelled])).ended()[0].state is JobState.CANCELLED


@pytest.mark.parametrize("left", ["checkpoint", "data", "eval_result"])
def test_a_job_that_never_started_leaves_nothing_at_its_end(left: str) -> None:
    events = _events()
    ended = events[8]
    assert isinstance(ended, JobEnded)
    eval_result = EvalResult(
        run_id=ended.run_id,
        checkpoint=CheckpointRef(run_id=ended.run_id, step=1),
        suite="heldout",
        scores=FrozenMap(
            {"loss": Value(magnitude=3.0, unit=Unit.ONE, provenance=Provenance.MEASURED)}
        ),
    )
    kept = {"checkpoint": ended.checkpoint, "data": ended.data, "eval_result": eval_result}
    nothing = {"checkpoint": None, "data": (), "eval_result": None}
    never = _with(ended, state=JobState.CANCELLED, **{**nothing, left: kept[left]})
    with pytest.raises(ValidationError, match="never started, so leaves nothing"):
        _log(_renumbered([events[0], never]))


def test_nothing_follows_a_jobs_end() -> None:
    events = _events()
    with pytest.raises(ValidationError, match="job_checkpointed event after it ended"):
        _log(_renumbered([*events, _with(events[2], t=VirtualTime(20000))]))


def test_a_jobs_events_name_one_run() -> None:
    events = _events()
    other = CheckpointRef(run_id=RunId("run-2"), step=5)
    moved = _with(events[2], run_id=RunId("run-2"), checkpoint=other)
    with pytest.raises(ValidationError, match="several runs"):
        _log(_renumbered([events[0], events[1], moved]))


def test_a_job_pending_or_running_has_not_ended() -> None:
    events = _events()
    assert _log(_renumbered(events[:2])).ended() == ()
    assert _log(_renumbered(events[:1])).of_job(JobId(1))[0].kind == "job_submitted"


@pytest.mark.parametrize("state", [JobState.PENDING, JobState.RUNNING])
def test_a_job_does_not_end_pending_or_running(state: JobState) -> None:
    with pytest.raises(ValidationError, match="does not end"):
        JobEnded(seq=0, t=VirtualTime(0), state=state, job_id=_JOB_ID, run_id=_RUN)


@pytest.mark.parametrize("index", [2, 7, 8])  # checkpointed, restarted, ended
def test_an_events_checkpoint_is_its_own_runs(index: int) -> None:
    other = CheckpointRef(run_id=RunId("run-2"), step=5)
    with pytest.raises(ValidationError, match="run-2's, not run-1's"):
        _with(_events()[index], checkpoint=other)


def test_an_eval_jobs_end_carries_its_own_result() -> None:
    result = fixtures.tiny_dense_eval_result()  # of run 3
    with pytest.raises(ValidationError, match="run-3's, not run-1's"):
        JobEnded(
            seq=0,
            t=VirtualTime(0),
            state=JobState.COMPLETED,
            eval_result=result,
            job_id=_JOB_ID,
            run_id=_RUN,
        )
    ended = JobEnded(
        seq=0,
        t=VirtualTime(0),
        state=JobState.COMPLETED,
        eval_result=result,
        job_id=JobId(3),
        run_id=RunId("run-3"),
    )
    assert ended.eval_result == result


@pytest.mark.parametrize(
    "lost",
    [
        Value(magnitude=1.0, unit=Unit.S, provenance=Provenance.MODELED),
        Value(magnitude=-1.0, unit=Unit.GPU_H, provenance=Provenance.MODELED),
        Value(magnitude=1.0, unit=Unit.GPU_H, provenance=Provenance.MEASURED),
    ],
)
def test_a_failures_lost_work_is_accelerator_time(lost: Value) -> None:
    failed = fixtures.training_job_events().events[4]
    assert isinstance(failed, JobFailed)
    with pytest.raises(ValidationError, match="lost work"):
        JobFailed.model_validate({**dict(failed), "lost_work": lost})


def _failed_on_its_own(reason: JobFailure, **fields: object) -> LabEvent:
    return _with(_events()[4], **{"cause": reason, "component": None, "node": None, **fields})


@pytest.mark.parametrize("reason", list(JobFailure))
def test_a_real_job_failing_on_its_own_is_recorded_with_its_reason(
    tmp_path: Path, reason: JobFailure
) -> None:
    events = _events()
    failed = _failed_on_its_own(reason)
    check_round_trip(failed)
    gave_up = _with(events[8], t=VirtualTime(6000), state=JobState.FAILED)
    log = _log(_renumbered([events[0], events[1], failed, gave_up]))
    result = ResultDir(tmp_path)
    result.write_events(log)
    assert f'"cause":"{reason.value}"'.encode() in result.events.read_bytes()
    back = result.read_events()
    assert back == log
    (read_failed,) = [e for e in back.events if isinstance(e, JobFailed)]
    assert read_failed.cause is reason
    assert (read_failed.component, read_failed.node) == (None, None)
    assert back.ended()[0].state is JobState.FAILED


@pytest.mark.parametrize("named", [{"component": Component.ACCELERATOR}, {"node": 0}])
@pytest.mark.parametrize("reason", list(JobFailure))
def test_a_real_job_failing_on_its_own_names_no_component_or_node(
    reason: JobFailure, named: dict[str, object]
) -> None:
    with pytest.raises(ValidationError, match=f"on its own \\({reason}\\) names no component"):
        _failed_on_its_own(reason, **named)


def test_a_failures_cause_parses_strictly() -> None:
    failed = _failed_on_its_own(JobFailure.OOM)
    with pytest.raises(ValidationError, match="cause"):
        _with(failed, cause="oom")
    raw = failed.model_dump_json()
    with pytest.raises(ValidationError, match="cause"):
        JobFailed.model_validate_json(raw.replace('"cause":"oom"', '"cause":"hang"'))


@pytest.mark.parametrize("cause", list(FailureCause))
def test_a_fleet_failure_may_name_its_component_and_node(cause: FailureCause) -> None:
    failed = _with(_events()[4], cause=cause)
    assert isinstance(failed, JobFailed)
    assert (failed.cause, failed.component, failed.node) == (cause, Component.ACCELERATOR, 0)


@pytest.mark.parametrize("reason", list(JobFailure))
def test_a_node_does_not_fail_with_a_real_jobs_reason(reason: JobFailure) -> None:
    node_failed = _events()[3]
    with pytest.raises(ValidationError, match="cause"):
        _with(node_failed, cause=reason)
    raw = node_failed.model_dump_json().replace('"cause":"mtbf"', f'"cause":"{reason.value}"')
    with pytest.raises(ValidationError, match="cause"):
        NodeFailed.model_validate_json(raw)


def test_an_event_of_an_unknown_kind_is_refused() -> None:
    with pytest.raises(ValidationError):
        EventLog.model_validate_json('{"events": [{"kind": "job_teleported", "seq": 0, "t": 0}]}')


def test_a_job_state_is_slurms_name_and_an_event_its_kind() -> None:
    submitted = JobSubmitted(seq=0, t=VirtualTime(0), job_id=_JOB_ID, run_id=_RUN)
    assert '"kind":"job_submitted"' in submitted.model_dump_json()
    assert JobState("NODE_FAIL") is JobState.NODE_FAIL
    assert [s.ended for s in (JobState.PENDING, JobState.RUNNING, JobState.TIMEOUT)] == [
        False,
        False,
        True,
    ]


def _accounting(**fields: object) -> JobAccounting:
    return JobAccounting.model_validate({**dict(fixtures.training_job_accounting()), **fields})


def test_accounting_gives_queue_wait_and_elapsed_from_its_times() -> None:
    record = _accounting(submit=VirtualTime(10), start=VirtualTime(60))
    assert record.queue_wait == 50
    assert record.elapsed == 10740
    pending = _accounting(state=JobState.PENDING, start=None, end=None, accelerators=0)
    assert (pending.queue_wait, pending.elapsed) == (None, None)


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"state": JobState.PENDING}, "pending job has not started"),
        ({"state": JobState.RUNNING, "start": None, "accelerators": 0}, "running job has started"),
        ({"state": JobState.RUNNING}, "RUNNING job has no end"),
        ({"end": None}, "COMPLETED job has end"),
        ({"submit": VirtualTime(10)}, "starts after it is submitted"),
        ({"end": VirtualTime(0), "start": VirtualTime(5)}, "ends after it starts"),
        ({"accelerators": 0}, "has accelerators"),
        (
            {"accelerator_time": Value(magnitude=1, unit=Unit.S, provenance=Provenance.MODELED)},
            "accelerator time",
        ),
        (
            {
                "accelerator_time": Value(
                    magnitude=1, unit=Unit.GPU_H, provenance=Provenance.MEASURED
                )
            },
            "Modeled",
        ),
    ],
)
def test_accounting_refuses_times_and_states_that_disagree(
    fields: dict[str, object], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        _accounting(**fields)


def test_a_job_waiting_to_restart_is_pending_and_has_started() -> None:
    waiting = _accounting(state=JobState.PENDING, end=None, failures=2, restarts=1)
    assert waiting.start == 0
    with pytest.raises(ValidationError, match="pending job has not started"):
        _accounting(state=JobState.PENDING, end=None, failures=1, restarts=1)


def test_a_job_cancelled_while_pending_has_an_end_but_no_start() -> None:
    record = _accounting(state=JobState.CANCELLED, start=None, accelerators=0)
    assert record.elapsed is None


def test_a_result_directory_is_a_lab_directory_with_box_4s_files(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    assert isinstance(result, LabDir)
    assert result.run(_RUN).checkpoints == tmp_path / "runs" / "run-1" / "checkpoints"
    names = [p.name for p in (result.scenario, result.events, result.accounting)]
    assert names == ["scenario.yaml", "events.jsonl", "accounting.json"]
    assert (result.metrics.name, result.tracking.name) == ("metrics", "tracking")


def test_events_written_read_back_equal_one_per_line(tmp_path: Path) -> None:
    result = ResultDir(tmp_path / "result")
    log = fixtures.training_job_events()
    result.write_events(log)
    raw = result.events.read_bytes()
    assert raw.count(b"\n") == len(log.events) and b"\r" not in raw
    assert result.read_events() == log
    result.write_events(log)
    assert result.events.read_bytes() == raw


def _resumed(seq: int) -> str:
    return f'{{"kind": "node_resumed", "seq": {seq}, "t": 0, "node": 0}}\n'


def test_an_empty_event_log_is_an_empty_file(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    result.write_events(EventLog())
    assert result.events.read_bytes() == b""
    assert result.read_events() == EventLog()


@pytest.mark.parametrize(
    ("text", "problems"),
    [
        (
            '{"kind": "job_submitted", "seq": 0, "t": 0, "job_id": "1", "run_id": "run-1"}\n',
            ["line 1: job_submitted.job_id: Input should be a valid integer"],
        ),
        (
            _resumed(0) + '{"kind": "node_resumed", "seq": 1, "t": 0, "nod": 0}\n',
            [
                "line 2: node_resumed.node: Field required",
                "line 2: node_resumed.nod: Extra inputs are not permitted",
            ],
        ),
        (
            '{"kind": "node_failed", "seq": 0, "t": 0, "node": 0, '
            '"cause": "gremlins", "component": "node"}\n',
            ["line 1: node_failed.cause: Input should be 'mtbf' or 'injected'"],
        ),
        (
            '{"kind": "job_failed", "seq": 0, "t": 0, "job_id": 1, "run_id": "run-1", '
            '"cause": "gremlins", "lost_work": 1}\n',
            [
                "line 1: job_failed.cause: Input should be "
                "'mtbf' or 'injected' or 'oom' or 'crash'",
                "line 1: job_failed.lost_work: Input should be an object",
            ],
        ),
        (
            _resumed(0).replace("}", ', "a\\nb\\u2028": 1}'),
            ["line 1: node_resumed.'a\\nb\\u2028': Extra inputs are not permitted"],
        ),
        (_resumed(0) + "not json\n", ["line 2: Invalid JSON: expected ident at column 2"]),
        (_resumed(0) + "1\n", ["line 2: Input should be an object"]),
        (_resumed(0) + "{}\n", ["line 2: kind: Field required"]),
        (
            _resumed(0) + _resumed(1).removesuffix("\n"),
            ["line 2: the last line has no line end"],
        ),
        (
            _resumed(0) + _resumed(1).replace("\n", "\r\n"),
            ["line 2: has a \\r, but lines end in \\n alone"],
        ),
    ],
)
def test_events_that_do_not_parse_strictly_are_refused(
    tmp_path: Path, text: str, problems: list[str]
) -> None:
    result = ResultDir(tmp_path)
    result.events.write_bytes(text.encode())
    with pytest.raises(ConfigError) as caught:
        result.read_events()
    assert (caught.value.path, caught.value.problems) == (result.events, problems)


@pytest.mark.parametrize("bad", range(1, 9))
def test_an_event_out_of_order_is_refused_at_its_line(tmp_path: Path, bad: int) -> None:
    result = ResultDir(tmp_path)
    lines = [_resumed(seq) for seq in range(9)]
    del lines[bad - 1]
    result.events.write_text("".join(lines), encoding="utf-8", newline="\n")
    with pytest.raises(ConfigError) as caught:
        result.read_events()
    assert caught.value.path == result.events
    assert caught.value.problems == [f"line {bad}: event {bad - 1} has seq {bad}"]


def test_the_first_event_that_cannot_follow_the_others_is_the_one_named(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    unsubmitted = (
        '{"kind": "job_checkpointed", "seq": 1, "t": 0, "job_id": 1, "run_id": "run-1", '
        '"checkpoint": null}\n'
    )
    lines = [_resumed(0), unsubmitted, _resumed(2), _resumed(9)]
    result.events.write_text("".join(lines), encoding="utf-8", newline="\n")
    with pytest.raises(ConfigError) as caught:
        result.read_events()
    assert caught.value.problems == [
        "line 2: job 1's first event is job_checkpointed, not its submission"
    ]


def test_reading_result_files_that_are_not_there_is_a_config_error(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    for path, read in (
        (result.events, result.read_events),
        (result.accounting, result.read_accounting),
    ):
        with pytest.raises(ConfigError) as caught:
            read()
        assert str(caught.value) == f"{path}: cannot read: No such file or directory"


def test_a_result_file_that_is_not_utf_8_is_refused(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    result.events.write_bytes(b'{"kind": "\xe9"}\n')
    with pytest.raises(ConfigError) as caught:
        result.read_events()
    assert caught.value.path == result.events
    assert caught.value.problems == ["not UTF-8 text: invalid continuation byte at byte 10"]


@pytest.mark.parametrize(
    ("old", "new", "problems"),
    [
        ('"failures": 1', '"failures": "1"', ["0.failures: Input should be a valid integer"]),
        ('"job_id": 1,', "", ["0.job_id: Field required"]),
        ('"job_id": 1', '"job_id": 0', ["0.job_id: not a job ID: 0"]),
    ],
)
def test_accounting_that_does_not_parse_strictly_is_refused(
    tmp_path: Path, old: str, new: str, problems: list[str]
) -> None:
    result = ResultDir(tmp_path)
    result.write_accounting([fixtures.training_job_accounting()])
    text = result.accounting.read_text(encoding="utf-8")
    assert old in text
    result.accounting.write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    with pytest.raises(ConfigError) as caught:
        result.read_accounting()
    assert (caught.value.path, caught.value.problems) == (result.accounting, problems)


def test_accounting_that_is_not_json_is_refused_where_it_breaks(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    result.accounting.write_text("[\n  {]\n", encoding="utf-8", newline="\n")
    with pytest.raises(ConfigError) as caught:
        result.read_accounting()
    assert caught.value.problems == ["Invalid JSON: key must be a string at line 2 column 4"]


def test_accounting_is_written_by_job_and_read_back_equal(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    first = fixtures.training_job_accounting()
    second = _accounting(job_id=JobId(2), run_id=RunId("run-2"))
    result.write_accounting([second, first])
    assert result.read_accounting() == (first, second)
    assert result.accounting.read_bytes().endswith(b"]\n")


def test_accounting_with_a_job_twice_is_refused(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    record = fixtures.training_job_accounting()
    with pytest.raises(ValueError, match="more than one"):
        result.write_accounting([record, record])
    text = f"[{record.model_dump_json()}, {record.model_dump_json()}]"
    result.accounting.write_text(text)
    with pytest.raises(ConfigError, match="more than one"):
        result.read_accounting()


def test_accounting_with_carriage_returns_is_refused(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    result.write_accounting([fixtures.training_job_accounting()])
    result.accounting.write_bytes(result.accounting.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ConfigError, match=r"line 1: has a \\r"):
        result.read_accounting()


def test_accounting_out_of_job_order_is_refused(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    second = _accounting(job_id=JobId(2), run_id=RunId("run-2"))
    first = fixtures.training_job_accounting()
    result.accounting.write_text(f"[{second.model_dump_json()}, {first.model_dump_json()}]")
    with pytest.raises(ConfigError, match="not sorted"):
        result.read_accounting()


_BREAKS = "a\x85b\u2028c\u2029d"


def _without_raw_breaks(raw: bytes) -> bool:
    text = raw.decode("utf-8")
    return not any(char in text for char in "\x85\u2028\u2029")


def test_events_holding_yaml_1_1_line_breaks_are_written_escaped(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    events = _events()
    drained = next(i for i, event in enumerate(events) if isinstance(event, NodeDrained))
    events[drained] = _with(events[drained], reason=_BREAKS)
    log = _log(events)
    result.write_events(log)
    raw = result.events.read_bytes()
    assert _without_raw_breaks(raw) and b"a\\u0085b\\u2028c\\u2029d" in raw
    assert raw.count(b"\n") == len(log.events)
    assert result.read_events() == log


def test_accounting_holding_yaml_1_1_line_breaks_is_written_escaped(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    time = fixtures.training_job_accounting().accelerator_time
    derivation = Derivation(formula=_BREAKS, source=_BREAKS)
    time = Value(
        magnitude=time.magnitude, unit=time.unit, provenance=time.provenance, derivation=derivation
    )
    record = _accounting(accelerator_time=time)
    result.write_accounting([record])
    raw = result.accounting.read_bytes()
    assert _without_raw_breaks(raw) and raw.count(b"a\\u0085b\\u2028c\\u2029d") == 2
    assert result.read_accounting() == (record,)
