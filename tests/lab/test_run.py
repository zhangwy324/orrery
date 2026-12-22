"""Running one job in a lab of its own: how it ends, what it leaves, and what is refused."""

import os
import sys
from pathlib import Path

import pytest

from orrery.common import (
    CheckpointRef,
    ConfirmedJob,
    FakeTrainingHandle,
    Fidelity,
    Infeasible,
    JobRequest,
    JobState,
    ResolvedJob,
    ResolvedTrainingJob,
    ResultDir,
    RunId,
    RunRecord,
    TrainingJobRequest,
    TrainingTargetRequest,
    Unit,
    Value,
    fixtures,
)
from orrery.common import Provenance as P
from orrery.lab import FIRST_RUN_ID, PresetResolver, check_lab_directory, run_job
from orrery.results import read_tracked_runs, render

DAY = 86400.0


def _preset(
    *, days: float | None = None, fidelity: Fidelity | None = None, nodes: int | None = None
) -> TrainingJobRequest:
    limit = None if days is None else Value(magnitude=days * 24, unit=Unit.H, provenance=P.ASSUMED)
    return TrainingJobRequest(
        target=TrainingTargetRequest(
            preset="large-dense-multi-rack", time_limit=limit, nodes=nodes
        ),
        fidelity=fidelity,
    )


def _accept(resolved: ResolvedJob | Infeasible) -> ConfirmedJob:
    assert not isinstance(resolved, Infeasible)
    return ConfirmedJob(resolved=resolved, accept_defaults=True, accept_conflicts=True)


def _previewed(request: JobRequest) -> ConfirmedJob:
    """``request`` as a command previews and accepts it, before there is a lab."""
    return _accept(PresetResolver().resolve(request, FIRST_RUN_ID))


def _files(folder: Path) -> dict[str, bytes]:
    return {
        path.relative_to(folder).as_posix(): path.read_bytes()
        for path in folder.rglob("*")
        if path.is_file()
    }


# How it ends, and what it leaves


@pytest.mark.parametrize(
    ("days", "state"),
    [(None, JobState.COMPLETED), (1400, JobState.COMPLETED), (1, JobState.TIMEOUT)],
)
def test_the_preset_runs_to_its_end_and_its_directory_reads_back(
    tmp_path: Path, days: float | None, state: JobState
) -> None:
    job = _previewed(_preset(days=days))
    assert isinstance(job.resolved, ResolvedTrainingJob)

    accounting = run_job(job, tmp_path)

    assert (accounting.job_id, accounting.run_id, accounting.state) == (1, FIRST_RUN_ID, state)
    assert (accounting.submit, accounting.start) == (0, 0)
    assert accounting.end is not None
    if state is JobState.TIMEOUT:
        assert accounting.end == DAY  # exactly: the clock was not stepped past the limit
    else:
        assert accounting.end / DAY == pytest.approx(1342.5, abs=0.1)
    result = ResultDir(tmp_path)
    assert result.read_accounting() == (accounting,)
    last = result.read_events().events[-1]
    assert (last.kind, last.t) == ("job_ended", accounting.end)
    (run,) = read_tracked_runs(result.tracking)
    assert run.finished
    assert run.record.run_id == FIRST_RUN_ID
    proxy = job.resolved.proxy
    assert proxy is not None
    last_steps = {values[-1].step for values in run.history.values()}
    assert (max(last_steps) == proxy.steps) == (state is JobState.COMPLETED)


@pytest.mark.parametrize(
    "request_", [_preset(), _preset(days=1, nodes=16), _preset(fidelity=Fidelity.MODELED)]
)
def test_the_job_run_is_the_one_previewed(tmp_path: Path, request_: TrainingJobRequest) -> None:
    job = _previewed(request_)

    run_job(job, tmp_path)

    saved = ResultDir(tmp_path).run(FIRST_RUN_ID).record.read_text(encoding="utf-8")
    assert RunRecord.model_validate_json(saved).resolved_request == job.resolved


def test_the_job_runs_on_its_targets_cluster(tmp_path: Path) -> None:
    run_job(_previewed(_preset()), tmp_path)

    (started,) = [e for e in ResultDir(tmp_path).read_events().events if e.kind == "job_started"]
    assert started.placement.cluster == fixtures.large_dense_preset().cluster.name
    assert started.placement.nodes == tuple(range(16))


def test_a_modeled_job_leaves_an_empty_tracking_folder(tmp_path: Path) -> None:
    accounting = run_job(_previewed(_preset(fidelity=Fidelity.MODELED)), tmp_path)

    assert accounting.state is JobState.COMPLETED
    assert read_tracked_runs(ResultDir(tmp_path).tracking) == ()


def test_the_same_job_leaves_the_same_events_accounting_and_tracking(tmp_path: Path) -> None:
    job = _previewed(_preset())

    run_job(job, tmp_path / "a")
    run_job(job, tmp_path / "b")

    a, b = _files(tmp_path / "a"), _files(tmp_path / "b")
    assert a.keys() == b.keys()
    for name in ("events.jsonl", "accounting.json"):
        assert a[name] == b[name]
    runs = [read_tracked_runs(ResultDir(tmp_path / lab).tracking)[0] for lab in "ab"]
    assert runs[0].history == runs[1].history


def test_previewing_a_job_touches_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _previewed(_preset())
    assert list(tmp_path.iterdir()) == []


# The directory


def test_the_directory_can_be_reported_on(tmp_path: Path) -> None:
    run_job(_previewed(_preset(days=1)), tmp_path / "lab")
    assert "TIMEOUT" in render(ResultDir(tmp_path / "lab"), tmp_path / "report")


def test_a_missing_directory_is_created_with_its_parents(tmp_path: Path) -> None:
    directory = tmp_path / "labs" / "one"
    accounting = run_job(_previewed(_preset()), directory)
    assert ResultDir(directory).read_accounting() == (accounting,)


def test_a_second_run_in_the_same_directory_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    job = _previewed(_preset(days=1))
    run_job(job, tmp_path)
    before = _files(tmp_path)

    with pytest.raises(ValueError, match="it is not empty"):
        run_job(job, tmp_path)

    assert _files(tmp_path) == before


def test_a_used_directory_named_through_a_missing_one_is_refused(tmp_path: Path) -> None:
    used = tmp_path / "used"
    used.mkdir()
    (used / "notes.txt").write_text("mine", encoding="utf-8")

    with pytest.raises(ValueError, match="it is not empty"):
        run_job(_previewed(_preset()), tmp_path / "new" / ".." / "used")

    assert [path.name for path in used.iterdir()] == ["notes.txt"]


@pytest.mark.parametrize("name", [".hidden", "notes.txt"])
def test_a_directory_holding_anything_is_refused_before_writing(tmp_path: Path, name: str) -> None:
    (tmp_path / name).write_text("mine", encoding="utf-8")

    with pytest.raises(ValueError, match="it is not empty"):
        run_job(_previewed(_preset()), tmp_path)

    assert [path.name for path in tmp_path.iterdir()] == [name]


@pytest.mark.parametrize("below", ["", "lab", "deep/lab"])
def test_a_path_at_or_under_a_file_is_refused(tmp_path: Path, below: str) -> None:
    file = tmp_path / "file"
    file.write_text("mine", encoding="utf-8")

    with pytest.raises(ValueError, match="is not a directory"):
        run_job(_previewed(_preset()), file / below)

    assert file.read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("name", [".", "empty", "new", "deep/new"])
def test_checking_a_usable_directory_passes_and_creates_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    here = tmp_path / "here"
    (here / "empty").mkdir(parents=True)
    if name == ".":
        (here / "empty").rmdir()
    monkeypatch.chdir(here)
    before = list(here.rglob("*"))
    check_lab_directory(Path(name))
    check_lab_directory(here / name)
    assert list(here.rglob("*")) == before


@pytest.mark.parametrize(
    ("name", "problem"),
    [
        ("used", "it is not empty"),
        ("used/file", "is not a directory"),
        ("used/file/lab", "is not a directory"),
    ],
)
def test_checking_an_unusable_directory_says_what_is_wrong(
    tmp_path: Path, name: str, problem: str
) -> None:
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "file").touch()
    with pytest.raises(ValueError, match=problem) as caught:
        check_lab_directory(tmp_path / name)
    assert str(caught.value).startswith(f"cannot make a lab in {tmp_path / name}: ")


@pytest.mark.skipif(sys.platform == "win32", reason="Windows needs a privilege to make a link")
@pytest.mark.parametrize("below", ["", "lab"])
def test_a_link_to_nowhere_is_refused(tmp_path: Path, below: str) -> None:
    (tmp_path / "link").symlink_to(tmp_path / "nowhere")
    with pytest.raises(ValueError, match="is not a directory"):
        check_lab_directory(tmp_path / "link" / below)


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs permissions that hold for this user"
)
@pytest.mark.parametrize("mode", [0o500, 0o600])
@pytest.mark.parametrize("name", ["", "lab", "deep/lab"])
def test_a_directory_without_permission_to_write_is_refused(
    tmp_path: Path, mode: int, name: str
) -> None:
    locked = tmp_path / "locked"
    locked.mkdir(mode=mode)
    with pytest.raises(ValueError, match="no permission to write in "):
        check_lab_directory(locked / name)


# The job


@pytest.mark.parametrize("request_", [fixtures.eval_request(), fixtures.serving_job_request()])
def test_only_a_training_job_is_run(tmp_path: Path, request_: JobRequest) -> None:
    with pytest.raises(ValueError, match="only a training job"):
        run_job(_previewed(request_), tmp_path / "lab")
    assert not (tmp_path / "lab").exists()


def test_a_job_resolved_under_another_run_id_is_refused(tmp_path: Path) -> None:
    job = _accept(PresetResolver().resolve(_preset(), RunId("run-2")))

    with pytest.raises(ValueError, match="resolve it again, as run-1"):
        run_job(job, tmp_path / "lab")

    assert not (tmp_path / "lab").exists()


def test_a_job_that_differs_from_what_the_lab_resolves_is_refused(tmp_path: Path) -> None:
    accepted = _previewed(_preset()).resolved
    assert isinstance(accepted, ResolvedTrainingJob)
    estimate = accepted.target_estimate
    parameters = estimate.parameters.model_validate(
        {**dict(estimate.parameters), "magnitude": estimate.parameters.magnitude + 1}
    )
    changed = estimate.model_validate({**dict(estimate), "parameters": parameters})
    other = accepted.model_validate({**dict(accepted), "target_estimate": changed})

    with pytest.raises(ValueError, match="would not resolve the job as it was accepted"):
        run_job(_accept(other), tmp_path / "lab")

    assert not (tmp_path / "lab").exists()


# A run stopped part way


def test_a_run_stopped_part_way_leaves_no_results_and_a_used_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(self: FakeTrainingHandle) -> CheckpointRef:
        raise KeyboardInterrupt

    job = _previewed(_preset())
    with monkeypatch.context() as patch:
        patch.setattr(FakeTrainingHandle, "save", interrupted)
        with pytest.raises(KeyboardInterrupt):
            run_job(job, tmp_path)

    result = ResultDir(tmp_path)
    assert result.run(FIRST_RUN_ID).record.exists()
    (run,) = read_tracked_runs(result.tracking)
    assert run.history
    assert not run.finished
    assert not result.events.exists()
    assert not result.accounting.exists()
    with pytest.raises(ValueError, match="it is not empty"):
        run_job(job, tmp_path)
