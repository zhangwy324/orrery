"""In-memory stand-ins for box 5's metric store, for every box's tests (T10-D8)."""

from collections.abc import Iterable, Mapping

from orrery.common.contracts.metrics import MetricName, MetricSample, MetricSpec, parse_labels
from orrery.common.core import VirtualTime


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
