import json
import subprocess
import sys
from collections.abc import Callable
from itertools import count
from pathlib import Path
from typing import cast

import pytest

from orrery.common import (
    ArtifactRef,
    ConfigError,
    FakeLab,
    FakeRunner,
    FrozenMap,
    Infeasible,
    LoggedValue,
    Provenance,
    ResultDir,
    RunId,
    RunRecord,
    TrackedRun,
    Unit,
    Value,
    VirtualTime,
    check_round_trip,
    check_tracker,
    fixtures,
)
from orrery.results import FileTracker, SavedRun, read_tracked_runs


def _record(n: int = 1) -> RunRecord:
    return RunRecord.model_validate(
        {**dict(fixtures.tiny_dense_run_record()), "run_id": RunId(f"run-{n}")}
    )


def _loss(magnitude: float) -> Value:
    return Value(
        magnitude=magnitude,
        unit=Unit.ONE,
        provenance=Provenance.MEASURED,
        band=(magnitude - 0.1, magnitude + 0.1),
    )


def _files(folder: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in folder.iterdir()}


def test_the_file_tracker_passes_conformance(tmp_path: Path) -> None:
    folders = count()
    check_tracker(lambda: FileTracker(tmp_path / str(next(folders))))


def test_a_run_reads_back_from_its_file_alone(tmp_path: Path) -> None:
    folder = tmp_path / "result" / "tracking"
    run = FileTracker(folder).init(_record(), "attention variants")
    run.log({"train/loss": _loss(4.0), "perf/mfu": _loss(0.4)}, 0, VirtualTime(0))
    run.log({"train/loss": _loss(3.0)}, 5, VirtualTime(90))
    run.log_artifact("loss-curve", "plots/loss.png")
    run.log_artifact("config", "config.yaml")
    run.finish()

    (saved,) = read_tracked_runs(folder)

    assert saved.record == _record()
    assert saved.project == "attention variants"
    assert saved.finished
    assert saved.history == {
        "train/loss": (
            LoggedValue(step=0, t=VirtualTime(0), value=_loss(4.0)),
            LoggedValue(step=5, t=VirtualTime(90), value=_loss(3.0)),
        ),
        "perf/mfu": (LoggedValue(step=0, t=VirtualTime(0), value=_loss(0.4)),),
    }
    assert saved.artifacts == (
        ArtifactRef(name="loss-curve", path="plots/loss.png"),
        ArtifactRef(name="config", path="config.yaml"),
    )
    check_round_trip(saved)


def test_every_call_is_on_disk_when_it_returns(tmp_path: Path) -> None:
    def saved() -> SavedRun:
        (only,) = read_tracked_runs(tmp_path)
        return only

    run = FileTracker(tmp_path).init(_record(), "p")
    assert (saved().history, saved().artifacts, saved().finished) == ({}, (), False)
    run.log({"train/loss": _loss(4.0)}, 0, None)
    assert saved().history == {"train/loss": run.history("train/loss")}
    run.log_artifact("a", "a.txt")
    assert saved().artifacts == run.artifacts()
    assert not saved().finished
    run.finish()
    assert saved().finished


def test_a_run_outlives_a_process_that_dies_without_finishing_it(tmp_path: Path) -> None:
    script = (
        "import os, sys\n"
        "from pathlib import Path\n"
        "from orrery.common import Provenance, Unit, Value, fixtures\n"
        "from orrery.results import FileTracker\n"
        "run = FileTracker(Path(sys.argv[1])).init(fixtures.tiny_dense_run_record(), 'p')\n"
        "loss = Value(magnitude=4.0, unit=Unit.ONE, provenance=Provenance.MEASURED)\n"
        "run.log({'train/loss': loss}, 0, None)\n"
        "os._exit(3)\n"
    )
    died = subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=False)
    assert died.returncode == 3
    (saved,) = read_tracked_runs(tmp_path)
    assert not saved.finished
    assert [e.value.magnitude for e in saved.history["train/loss"]] == [4.0]


def test_runs_read_back_in_the_order_of_their_numbers(tmp_path: Path) -> None:
    tracker = FileTracker(tmp_path)
    for n in (10, 2, 1):
        tracker.init(_record(n), f"project {n}").log({"n": _loss(n)}, n, None)
    runs = read_tracked_runs(tmp_path)
    assert [(r.record.run_id, r.project) for r in runs] == [
        ("run-1", "project 1"),
        ("run-2", "project 2"),
        ("run-10", "project 10"),
    ]
    assert [r.history["n"][0].step for r in runs] == [1, 2, 10]


def test_a_run_already_in_the_folder_is_refused_by_a_new_tracker(tmp_path: Path) -> None:
    FileTracker(tmp_path).init(_record(), "p").log({"x": _loss(1)}, 0, None)
    before = _files(tmp_path)
    later = FileTracker(tmp_path)
    with pytest.raises(ValueError, match="run-1 is already tracked"):
        later.init(_record(), "p")
    assert _files(tmp_path) == before
    later.init(_record(2), "p")
    assert len(read_tracked_runs(tmp_path)) == 2


_REFUSED: list[Callable[[TrackedRun], object]] = [
    lambda run: run.log({}, 6, None),
    lambda run: run.log({"y": _loss(1), " ": _loss(1)}, 6, None),
    lambda run: run.log({"y": _loss(1), cast(str, 1): _loss(1)}, 6, None),
    lambda run: run.log({"y": _loss(1)}, 4, None),
    lambda run: run.log({"y": _loss(1)}, True, None),
    lambda run: run.log({"y": _loss(1), "x": _loss(1)}, 5, None),
    lambda run: run.log({"y": _loss(1)}, 6, VirtualTime(1)),
    lambda run: run.log_artifact("new", "../up"),
    lambda run: run.log_artifact("a", "other.txt"),
]


@pytest.mark.parametrize("call", _REFUSED)
def test_a_refused_call_leaves_the_files_unchanged(
    tmp_path: Path, call: Callable[[TrackedRun], object]
) -> None:
    run = FileTracker(tmp_path).init(_record(), "p")
    run.log({"x": _loss(1)}, 5, None)
    run.log_artifact("a", "a.txt")
    before = _files(tmp_path)
    with pytest.raises(ValueError):
        call(run)
    assert _files(tmp_path) == before


def test_a_blank_project_leaves_no_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        FileTracker(tmp_path).init(_record(), " ")
    assert _files(tmp_path) == {}


def test_a_record_that_has_no_json_form_leaves_no_file(tmp_path: Path) -> None:
    record = _record()
    unwritable = RunRecord.model_validate({**dict(record), "config": "x\udcff"})
    tracker = FileTracker(tmp_path)
    with pytest.raises(ValueError):
        tracker.init(unwritable, "p")
    assert _files(tmp_path) == {}
    tracker.init(record, "p")


def test_a_saved_run_refuses_a_blank_project() -> None:
    with pytest.raises(ValueError, match="only whitespace"):
        SavedRun(record=_record(), project=" ", finished=True, history=FrozenMap({}), artifacts=())


def test_a_finished_run_writes_nothing_more(tmp_path: Path) -> None:
    run = FileTracker(tmp_path).init(_record(), "p")
    run.finish()
    before = _files(tmp_path)
    run.finish()
    with pytest.raises(ValueError, match="finished"):
        run.log({"x": _loss(1)}, 0, None)
    with pytest.raises(ValueError, match="finished"):
        run.log_artifact("a", "a.txt")
    assert _files(tmp_path) == before


def test_the_file_is_portable_json_lines(tmp_path: Path) -> None:
    breaks = "é\n\r\x85\u2028\u2029"
    run = FileTracker(tmp_path).init(_record(), breaks)
    run.log({breaks: _loss(1)}, 0, None)
    run.finish()
    raw = _files(tmp_path)["run-1.jsonl"]
    assert "é".encode() in raw
    assert not any(c.encode() in raw for c in "\r\x85\u2028\u2029")
    lines = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    assert [line["kind"] for line in lines] == ["init", "log", "finish"]
    (saved,) = read_tracked_runs(tmp_path)
    assert saved.project == breaks
    assert set(saved.history) == {breaks}


def test_the_fake_lab_tracks_its_runs_in_files(tmp_path: Path) -> None:
    result = ResultDir(tmp_path)
    lab = FakeLab(
        fixtures.multi_rack_cluster(),
        result,
        runner=FakeRunner(result),
        tracker=FileTracker(result.tracking),
    )
    resolved = lab.resolve(fixtures.proxied_training_request())
    assert not isinstance(resolved, Infeasible)
    lab.submit(lab.confirm(resolved, accept_defaults=True, accept_conflicts=True))
    lab.run_until(VirtualTime(130 * 24 * 3600))

    (saved,) = read_tracked_runs(result.tracking)
    stored = result.run(saved.record.run_id).record.read_text(encoding="utf-8")
    assert saved.record == RunRecord.model_validate_json(stored)
    assert saved.finished
    assert len(saved.history["train/loss"]) > 1


def test_an_empty_folder_holds_no_runs(tmp_path: Path) -> None:
    FileTracker(tmp_path / "tracking")
    assert read_tracked_runs(tmp_path / "tracking") == ()


def test_a_missing_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        read_tracked_runs(tmp_path / "gone")
    assert caught.value.path == tmp_path / "gone"
    assert caught.value.problems[0].startswith("cannot read: ")


_INIT = f'{{"kind":"init","project":"p","record":{_record().model_dump_json()}}}\n'
_VALUE = '{"magnitude":1,"unit":"1","provenance":"measured"}'
_LOG = f'{{"kind":"log","step":3,"t":5,"values":{{"x":{_VALUE}}}}}\n'
_ARTIFACT = '{"kind":"artifact","artifact":{"name":"a","path":"a.txt"}}\n'
_FINISH = '{"kind":"finish"}\n'


def test_the_lines_the_malformed_files_are_made_of_are_accepted(tmp_path: Path) -> None:
    (tmp_path / "run-1.jsonl").write_bytes((_INIT + _LOG + _ARTIFACT + _FINISH).encode())
    (saved,) = read_tracked_runs(tmp_path)
    assert saved.finished


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "the file is empty"),
        (_LOG, "line 1: a run's file starts with its init line"),
        (_INIT + _INIT, "line 2: the run has already started"),
        (_INIT + _LOG[:-1], "line 2: the last line has no line end"),
        (_INIT + _LOG[:20], "line 2: the last line has no line end"),
        (_INIT + "\n", "line 2: Invalid JSON: EOF while parsing a value at column 0"),
        (_INIT + "[]\n", "line 2: Input should be an object"),
        ("\ufeff" + _INIT, "line 1: Invalid JSON: expected value at column 1"),
        (_INIT.replace("\n", "\r\n"), "line 1: has a \\r, but lines end in \\n alone"),
        (
            (_INIT + _LOG + _FINISH).replace("}\n", "}\r\n").replace("\r", "", 1),
            "line 2: has a \\r",
        ),
        (_INIT.replace('"p"', '" "'), "line 1: init.project: must not be only whitespace"),
        (_INIT.replace('"kind":"init",', ""), "line 1: kind: Field required"),
        (
            _INIT + '{"kind":"note"}\n',
            "line 2: kind: Input should be one of 'init', 'log', 'artifact', 'finish'",
        ),
        (
            _INIT + '{"kind":"finish","x":1}\n',
            "line 2: finish.x: Extra inputs are not permitted",
        ),
        (_INIT + _LOG.replace("3", '"3"'), "line 2: log.step: Input should be a valid integer"),
        (
            _INIT + _LOG.replace("3", "-3"),
            "line 2: log.step: Input should be greater than or equal to 0",
        ),
        (_INIT + _LOG.replace('"t":5,', ""), "line 2: log.t: Field required"),
        (_INIT + _LOG.replace('"x"', '" "'), "line 2: log.values: the name ' ' is blank"),
        (_INIT + _LOG.replace('"x"', '""'), "line 2: log.values: the name '' is blank"),
        (_INIT + _LOG.replace(_VALUE, "1"), "line 2: log.values.x: Input should be an object"),
        (_INIT + '{"kind":"log","step":3,"t":5,"values":{}}\n', "line 2: nothing to log"),
        (_INIT + _LOG + _LOG, "line 3: 'x' is already logged"),
        (_INIT + _LOG + _LOG.replace("3", "2"), "line 3: step 2 is before"),
        (_INIT + _LOG + _LOG.replace("3", "4").replace("5", "4"), "line 3: time 4.0 s is before"),
        (_INIT + _ARTIFACT.replace("a.txt", "../a"), "line 2: artifact.artifact: "),
        (_INIT + _ARTIFACT + _ARTIFACT, "line 3: the run already has an artifact"),
        (_INIT + _FINISH + _LOG, "line 3: the run is finished"),
        (_INIT + _FINISH + _FINISH, "line 3: the run is finished"),
    ],
)
def test_a_malformed_file_is_refused(tmp_path: Path, text: str, problem: str) -> None:
    path = tmp_path / "run-1.jsonl"
    path.write_bytes(text.encode())
    with pytest.raises(ConfigError) as caught:
        read_tracked_runs(tmp_path)
    assert caught.value.path == path
    (found,) = caught.value.problems
    assert found.startswith(problem)
    assert "\n" not in found and "Value error" not in found


@pytest.mark.parametrize("name", ["run-2.jsonl", "run-1.jsonl.bak"])
def test_a_run_in_a_file_with_another_name_is_refused(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_bytes(_INIT.encode())
    with pytest.raises(ConfigError, match="line 1: the file of run-1 has another name"):
        read_tracked_runs(tmp_path)


def test_a_file_that_is_not_utf_8_is_refused(tmp_path: Path) -> None:
    (tmp_path / "run-1.jsonl").write_bytes(_INIT.replace('"p"', '"é"').encode("latin-1"))
    with pytest.raises(ConfigError, match=r"not UTF-8 text: .* at byte "):
        read_tracked_runs(tmp_path)


def test_a_folder_in_a_run_files_place_is_refused(tmp_path: Path) -> None:
    (tmp_path / "run-1.jsonl").mkdir()
    with pytest.raises(ConfigError) as caught:
        read_tracked_runs(tmp_path)
    assert caught.value.path == tmp_path / "run-1.jsonl"
    assert caught.value.problems[0].startswith("cannot read: ")
