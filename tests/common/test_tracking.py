from collections.abc import Callable, Mapping
from typing import Any

import pytest
from pydantic import ValidationError

from orrery.common import (
    ArtifactRef,
    InMemoryTrackedRun,
    InMemoryTracker,
    LabDir,
    LoggedValue,
    Provenance,
    RunRecord,
    TrackedRun,
    Tracker,
    Unit,
    Value,
    VirtualTime,
    check_round_trip,
    check_tracker,
    fixtures,
)


def test_the_in_memory_tracker_passes_conformance() -> None:
    check_tracker(InMemoryTracker)


def test_the_in_memory_tracker_satisfies_the_protocols() -> None:
    tracker: Tracker = InMemoryTracker()
    run: TrackedRun = tracker.init(fixtures.tiny_dense_run_record(), "p")
    assert run.record.run_id == "run-1"


def _loss(magnitude: float) -> Value:
    return Value(magnitude=magnitude, unit=Unit.ONE, provenance=Provenance.MEASURED)


def test_box_4_logs_its_own_values_at_the_clock_beside_measured_ones_stamped_ahead() -> None:
    run = InMemoryTracker().init(fixtures.tiny_dense_run_record(), "p")
    run.log({"train/loss": _loss(4.2)}, 100, VirtualTime(4000))  # mapped from proxy progress
    mfu = Value(magnitude=0.41, unit=Unit.ONE, provenance=Provenance.MODELED)
    run.log({"perf/mfu": mfu}, 100, VirtualTime(3900))  # the clock is behind the real job
    assert [e.t for e in run.history("perf/mfu")] == [3900.0]
    with pytest.raises(ValueError, match="before 'train/loss'"):
        run.log({"train/loss": _loss(4.1)}, 101, VirtualTime(3950))


def test_a_key_may_be_logged_at_its_latest_time_at_a_later_step() -> None:
    run = InMemoryTracker().init(fixtures.tiny_dense_run_record(), "p")
    run.log({"train/loss": _loss(4.2)}, 100, VirtualTime(4000))
    run.log({"train/loss": _loss(4.1)}, 101, VirtualTime(4000))
    assert [(e.step, e.t) for e in run.history("train/loss")] == [(100, 4000.0), (101, 4000.0)]


def test_a_tracked_run_keeps_its_record_and_the_record_cannot_be_changed() -> None:
    record = fixtures.tiny_dense_run_record()
    run = InMemoryTracker().init(record, "p")
    config: Any = record.config
    with pytest.raises(TypeError):
        config["tokens"] = 1
    assert run.record == fixtures.tiny_dense_run_record()


def test_a_tracked_run_built_directly_still_parses_its_project() -> None:
    with pytest.raises(ValueError, match="not a project"):
        InMemoryTrackedRun(fixtures.tiny_dense_run_record(), " ")


def test_box_4_logs_a_proxy_loss_curve_at_the_virtual_times_it_maps_progress_to() -> None:
    run = InMemoryTracker().init(fixtures.tiny_dense_run_record(), "attention-variants")
    # Box 3 reports (step, loss); box 4 stamps each with the target's virtual time.
    target_seconds_per_step = 30.0
    for step, loss in ((0, 10.1), (100, 4.2), (200, 3.6)):
        run.log(
            {"train/loss": _loss(loss)}, step=step, t=VirtualTime(step * target_seconds_per_step)
        )
    curve = run.history("train/loss")
    assert [(e.step, e.t, e.value.magnitude) for e in curve] == [
        (0, 0.0, 10.1),
        (100, 3000.0, 4.2),
        (200, 6000.0, 3.6),
    ]
    assert all(e.value.provenance is Provenance.MEASURED for e in curve)


def test_an_artifact_names_a_file_in_the_runs_artifacts_folder() -> None:
    record = fixtures.tiny_dense_run_record()
    run = InMemoryTracker().init(record, "p")
    run.log_artifact("loss-curve", "plots/loss.png")
    (ref,) = run.artifacts()
    file = LabDir("lab").run(record.run_id).artifacts / ref.path
    assert file.as_posix() == "lab/runs/run-1/artifacts/plots/loss.png"


@pytest.mark.parametrize(
    "path", ["a", "a/b/c.txt", "plots/loss curve.png", "a..b", "run_1-final.tar.gz", "console"]
)
def test_an_artifact_path_may_be_a_portable_relative_path_inside_the_folder(path: str) -> None:
    check_round_trip(ArtifactRef(name="x", path=path))


@pytest.mark.parametrize(
    "path",
    ["/abs", "../up", "a/../../up", "a\\b", "C:/x", "c:x", "a//b", "./a", "a/.", "a/", " "],
)
def test_an_artifact_path_outside_the_folder_is_refused(path: str) -> None:
    with pytest.raises(ValidationError):
        ArtifactRef(name="x", path=path)


@pytest.mark.parametrize(
    "path",
    [
        ".hidden",
        "...",
        ".. ",
        "a/b.",
        "a/b ",
        "NUL",
        "x/com1.txt",
        "aux.log",
        "Lpt9",
        "NUL .txt",
        "COM0",
        "loss:v2.png",
    ],
)
def test_an_artifact_path_windows_would_read_otherwise_is_refused(path: str) -> None:
    with pytest.raises(ValidationError):
        ArtifactRef(name="x", path=path)


@pytest.mark.parametrize(
    "path", ["données.png", "a\tb", "a\nb", "a/b?", "a*b", "<x>", 'a"b', "a|b"]
)
def test_an_artifact_path_outside_portable_ascii_is_refused(path: str) -> None:
    with pytest.raises(ValidationError):
        ArtifactRef(name="x", path=path)


@pytest.mark.parametrize(
    "text",
    [
        '{"step": -1, "t": 0, "value": {"magnitude": 1, "unit": "1", "provenance": "measured"}}',
        '{"step": true, "t": 0, "value": {"magnitude": 1, "unit": "1", "provenance": "measured"}}',
        '{"step": 1.0, "t": 0, "value": {"magnitude": 1, "unit": "1", "provenance": "measured"}}',
        '{"step": 1, "t": -2, "value": {"magnitude": 1, "unit": "1", "provenance": "measured"}}',
        '{"step": 1, "value": {"magnitude": 1, "unit": "1", "provenance": "measured"}}',
    ],
)
def test_a_logged_value_needs_a_step_and_a_time_or_null(text: str) -> None:
    with pytest.raises(ValidationError):
        LoggedValue.model_validate_json(text)


def test_a_detached_logged_value_round_trips_with_a_null_time() -> None:
    entry = LoggedValue(step=3, t=None, value=_loss(2.0))
    check_round_trip(entry)
    assert '"t":null' in entry.model_dump_json()


class _Wrapped:
    """A tracked run that changes one thing about the fake's, to show conformance catches it."""

    def __init__(self, inner: InMemoryTrackedRun) -> None:
        self.inner = inner

    @property
    def record(self) -> RunRecord:
        return self.inner.record

    @property
    def project(self) -> str:
        return self.inner.project

    @property
    def finished(self) -> bool:
        return self.inner.finished

    def log(self, values: Mapping[str, Value], step: int, t: VirtualTime | None) -> None:
        self.inner.log(values, step, t)

    def log_artifact(self, name: str, path: str) -> None:
        self.inner.log_artifact(name, path)

    def history(self, key: str) -> tuple[LoggedValue, ...]:
        return self.inner.history(key)

    def artifacts(self) -> tuple[ArtifactRef, ...]:
        return self.inner.artifacts()

    def finish(self) -> None:
        self.inner.finish()


class _DropsBands(_Wrapped):
    def log(self, values: Mapping[str, Value], step: int, t: VirtualTime | None) -> None:
        bare = {
            k: Value(magnitude=v.magnitude, unit=v.unit, provenance=v.provenance)
            for k, v in values.items()
        }
        self.inner.log(bare, step, t)


class _LogsKeyByKey(_Wrapped):
    """Records each key in turn, so a refusal part way leaves the earlier keys recorded."""

    def log(self, values: Mapping[str, Value], step: int, t: VirtualTime | None) -> None:
        for key, value in values.items():
            self.inner.log({key: value}, step, t)
        if not values:
            self.inner.log(values, step, t)


class _CoercesWholeFloatSteps(_Wrapped):
    def log(self, values: Mapping[str, Value], step: int, t: VirtualTime | None) -> None:
        whole: object = step
        if isinstance(whole, float) and whole.is_integer():
            step = int(whole)
        self.inner.log(values, step, t)


class _IgnoresFinish(_Wrapped):
    def finish(self) -> None:
        pass


class _ReversesHistory(_Wrapped):
    def history(self, key: str) -> tuple[LoggedValue, ...]:
        return tuple(reversed(self.inner.history(key)))


class _ForgetsItsProject(_Wrapped):
    @property
    def project(self) -> str:
        return "default"


class _KeepsAnotherRecord(_Wrapped):
    @property
    def record(self) -> RunRecord:
        return self.inner.record.model_copy(update={"seed": self.inner.record.seed + 1})


class _StartsWithAnArtifact(_Wrapped):
    def artifacts(self) -> tuple[ArtifactRef, ...]:
        return self.inner.artifacts() or (ArtifactRef(name="config", path="config.yaml"),)


class _FinishedUntilItLogs(_Wrapped):
    def __init__(self, inner: InMemoryTrackedRun) -> None:
        super().__init__(inner)
        self.logged = False

    @property
    def finished(self) -> bool:
        return self.inner.finished or not self.logged

    def log(self, values: Mapping[str, Value], step: int, t: VirtualTime | None) -> None:
        self.logged = True
        self.inner.log(values, step, t)


def _tracker_of(wrap: Callable[[InMemoryTrackedRun], TrackedRun]) -> Callable[[], Tracker]:
    class _Tracker:
        def __init__(self) -> None:
            self.inner = InMemoryTracker()

        def init(self, record: RunRecord, project: str) -> TrackedRun:
            return wrap(self.inner.init(record, project))

    return _Tracker


class _ReturnsTheTrackedRun:
    """Answers a second init of the same run with the run already tracked."""

    def __init__(self) -> None:
        self.inner = InMemoryTracker()
        self.runs: dict[str, InMemoryTrackedRun] = {}

    def init(self, record: RunRecord, project: str) -> TrackedRun:
        if record.run_id in self.runs:
            return self.runs[record.run_id]
        run = self.inner.init(record, project)
        self.runs[record.run_id] = run
        return run


@pytest.mark.parametrize(
    ("make_tracker", "match"),
    [
        (_tracker_of(_DropsBands), "give back what it logged"),
        (_tracker_of(_ForgetsItsProject), "does not keep its record and project"),
        (_tracker_of(_KeepsAnotherRecord), "does not keep its record and project"),
        (_tracker_of(_StartsWithAnArtifact), "a new run has history"),
        (_tracker_of(_FinishedUntilItLogs), "does not keep its record and project"),
        (_tracker_of(_IgnoresFinish), "does not say it is finished"),
        (_tracker_of(_ReversesHistory), "give back what it logged"),
        (_ReturnsTheTrackedRun, "second run with the same ID"),
        (_tracker_of(_LogsKeyByKey), "records a blank key among others"),
        (_tracker_of(_CoercesWholeFloatSteps), "takes a float step"),
    ],
)
def test_conformance_catches_a_tracker_that_breaks_the_contract(
    make_tracker: Callable[[], Tracker], match: str
) -> None:
    with pytest.raises(AssertionError, match=match):
        check_tracker(make_tracker)


def test_the_wrapped_tracker_itself_passes_conformance() -> None:
    check_tracker(_tracker_of(_Wrapped))
