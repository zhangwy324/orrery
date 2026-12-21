"""In-memory stand-ins for box 5's metric store, for every box's tests (T10-D8)."""

from collections.abc import Iterable, Mapping

from orrery.common.contracts.metrics import MetricName, MetricSample, MetricSpec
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
        # Per metric, per series (its labels): the samples, each with its emit order.
        self._series: dict[str, dict[frozenset[tuple[str, str]], list[tuple[int, MetricSample]]]]
        self._series = {name: {} for name in self._specs}
        self._emitted = 0

    def _spec(self, name: str) -> MetricSpec:
        spec = self._specs.get(name)
        if spec is None:
            raise ValueError(f"the metric {name} is not declared")
        return spec

    def emit(self, sample: MetricSample) -> None:
        self._spec(sample.name).check(sample)
        series = self._series[sample.name].setdefault(frozenset(sample.labels.items()), [])
        if series and sample.t < series[-1][1].t:
            raise ValueError(
                f"a sample of {sample.name} at {float(sample.t)} s is earlier than its "
                f"series' latest, at {float(series[-1][1].t)} s"
            )
        series.append((self._emitted, sample))
        self._emitted += 1

    def query(
        self,
        name: MetricName,
        labels: Mapping[str, str] | None = None,
        start: VirtualTime | None = None,
        end: VirtualTime | None = None,
    ) -> tuple[MetricSample, ...]:
        spec = self._spec(name)
        wanted = dict(labels or {})
        unknown = set(wanted) - set(spec.labels)
        if unknown:
            raise ValueError(f"{name} has no label {sorted(unknown)}")
        found = [
            (sample.t, order, sample)
            for key, series in self._series[name].items()
            if all((label, value) in key for label, value in wanted.items())
            for order, sample in series
            if (start is None or sample.t >= start) and (end is None or sample.t < end)
        ]
        found.sort(key=lambda item: (item[0], item[1]))
        return tuple(sample for _, _, sample in found)
