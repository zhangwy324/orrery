"""In-memory stand-ins for box 5's metric store and tracker, for every box's tests (T10-D8)."""

from collections.abc import Iterable, Mapping

from pydantic import TypeAdapter, ValidationError

from orrery.common.contracts.metrics import MetricName, MetricSample, MetricSpec, parse_labels
from orrery.common.contracts.runrecord import RunRecord
from orrery.common.contracts.tracking import ArtifactRef, LoggedValue
from orrery.common.core import NonBlank, Value, VirtualTime


class InMemoryMetricSink:
    """A ``MetricSink`` that keeps every sample in memory, for tests to query.

    ``InMemoryMetricSink(standard_metrics.ALL)`` takes the standard metrics; a test may
    declare its own. Two metrics may not share a name. It passes ``check_metric_sink``.
    """

    def __init__(self, specs: Iterable[MetricSpec]) -> None:
        self._specs: dict[str, MetricSpec] = {}
        for spec in specs:
            if spec.name in self._specs:
                raise ValueError(f"the metric {spec.name} is declared twice")
            self._specs[spec.name] = spec
        self._samples: dict[str, list[MetricSample]] = {name: [] for name in self._specs}
        self._latest: dict[tuple[str, frozenset[tuple[str, str]]], VirtualTime] = {}

    def _spec(self, name: str) -> MetricSpec:
        spec = self._specs.get(name)
        if spec is None:
            raise ValueError(f"the metric {name} is not declared")
        return spec

    def emit(self, sample: MetricSample) -> None:
        self._spec(sample.name).check(sample)
        series = (sample.name, frozenset(sample.labels.items()))
        latest = self._latest.get(series)
        if latest is not None and sample.t < latest:
            raise ValueError(
                f"a sample of {sample.name} at {float(sample.t)} s is earlier than its "
                f"series' latest, at {float(latest)} s"
            )
        self._latest[series] = sample.t
        self._samples[sample.name].append(sample)

    def query(
        self,
        name: MetricName,
        labels: Mapping[str, str] | None = None,
        start: VirtualTime | None = None,
        end: VirtualTime | None = None,
    ) -> tuple[MetricSample, ...]:
        spec = self._spec(name)
        wanted = parse_labels(labels or {})
        unknown = set(wanted) - set(spec.labels)
        if unknown:
            raise ValueError(f"{name} has no label {sorted(unknown)}")
        found = [
            sample
            for sample in self._samples[name]
            if all(sample.labels[label] == value for label, value in wanted.items())
            and (start is None or sample.t >= start)
            and (end is None or sample.t < end)
        ]
        # Emitted in order; a stable sort keeps that order at equal times.
        return tuple(sorted(found, key=lambda sample: sample.t))


_NON_BLANK: TypeAdapter[str] = TypeAdapter(NonBlank)


class InMemoryTrackedRun:
    """A ``TrackedRun`` kept in memory, as ``InMemoryTracker.init`` returns it.

    It keeps its own copy of ``record``, so a caller changing the record's config payload
    afterwards changes nothing here; ``project`` must be ``NonBlank``.
    """

    def __init__(self, record: RunRecord, project: str) -> None:
        try:
            self._project = _NON_BLANK.validate_python(project)
        except ValidationError as error:
            raise ValueError(f"not a project: {project!r}") from error
        self._record = RunRecord.model_validate_json(record.model_dump_json())
        self._finished = False
        self._history: dict[str, list[LoggedValue]] = {}
        self._artifacts: list[ArtifactRef] = []
        self._step: int | None = None  # the latest step logged
        self._on_clock: bool | None = None  # decided by the first log

    @property
    def record(self) -> RunRecord:
        return self._record

    @property
    def project(self) -> str:
        return self._project

    @property
    def finished(self) -> bool:
        return self._finished

    def _check_open(self) -> None:
        if self._finished:
            raise ValueError(f"the run {self._record.run_id} is finished")

    def log(self, values: Mapping[str, Value], step: int, t: VirtualTime | None) -> None:
        self._check_open()
        if not values:
            raise ValueError("nothing to log")
        try:
            entries = {
                _NON_BLANK.validate_python(key): LoggedValue(step=step, t=t, value=value)
                for key, value in values.items()
            }
        except ValidationError as error:
            raise ValueError(f"not a log entry: {error}") from error
        if self._step is not None and step < self._step:
            raise ValueError(f"step {step} is before the run's latest, {self._step}")
        if self._on_clock is not None and (t is not None) != self._on_clock:
            clock = "on the clock: give t" if self._on_clock else "detached: give no t"
            raise ValueError(f"the run {self._record.run_id} is {clock}")
        for key in entries:
            past = self._history.get(key)
            if not past:
                continue
            latest = past[-1]
            if latest.step == step:
                raise ValueError(f"{key!r} is already logged at step {step}")
            if t is not None and latest.t is not None and t < latest.t:
                raise ValueError(
                    f"time {float(t)} s is before {key!r}'s latest, {float(latest.t)} s"
                )
        for key, entry in entries.items():
            self._history.setdefault(key, []).append(entry)
        self._step = step
        self._on_clock = t is not None

    def log_artifact(self, name: str, path: str) -> None:
        self._check_open()
        try:
            ref = ArtifactRef(name=name, path=path)
        except ValidationError as error:
            raise ValueError(f"not an artifact: {error}") from error
        if any(a.name == ref.name for a in self._artifacts):
            raise ValueError(f"the run already has an artifact named {name!r}")
        self._artifacts.append(ref)

    def history(self, key: str) -> tuple[LoggedValue, ...]:
        return tuple(self._history.get(key, ()))

    def artifacts(self) -> tuple[ArtifactRef, ...]:
        return tuple(self._artifacts)

    def finish(self) -> None:
        self._finished = True


class InMemoryTracker:
    """A ``Tracker`` whose runs live in memory; it remembers each run ID to refuse a second
    ``init``. It passes ``check_tracker``."""

    def __init__(self) -> None:
        self._run_ids: set[str] = set()

    def init(self, record: RunRecord, project: str) -> InMemoryTrackedRun:
        if record.run_id in self._run_ids:
            raise ValueError(f"the run {record.run_id} is already tracked")
        run = InMemoryTrackedRun(record, project)
        self._run_ids.add(record.run_id)
        return run
