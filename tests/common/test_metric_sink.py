from collections.abc import Callable, Mapping, Sequence

import pytest

from orrery.common import (
    FrozenMap,
    InMemoryMetricSink,
    MetricName,
    MetricSample,
    MetricSink,
    MetricSpec,
    Provenance,
    Unit,
    Value,
    VirtualTime,
    check_metric_sink,
    fixtures,
    standard_metrics,
)


def test_the_in_memory_sink_passes_conformance() -> None:
    check_metric_sink(InMemoryMetricSink)


def test_the_in_memory_sink_satisfies_the_protocol() -> None:
    sink: MetricSink = InMemoryMetricSink(standard_metrics.ALL)
    assert sink.query(standard_metrics.JOB_PROGRESS.name) == ()


def test_a_sink_cannot_declare_a_metric_twice() -> None:
    with pytest.raises(ValueError, match="declared twice"):
        InMemoryMetricSink((standard_metrics.JOB_PROGRESS, standard_metrics.JOB_PROGRESS))


def _waiting(t: float, count: float, deployment: str) -> MetricSample:
    return MetricSample(
        name=standard_metrics.REQUESTS_WAITING.name,
        labels=FrozenMap({"deployment": deployment, "model_name": "chat-model:v4"}),
        value=Value(magnitude=count, unit=Unit.ONE, provenance=Provenance.MODELED),
        t=VirtualTime(t),
    )


def test_a_reader_sees_the_queue_depth_one_deployment_reported_in_a_window() -> None:
    sink = InMemoryMetricSink(standard_metrics.ALL)
    for t, count in ((0, 3), (60, 9), (120, 14)):
        sink.emit(_waiting(t, count, "chat-deploy"))
        sink.emit(_waiting(t, 1, "batch-deploy"))
    window = sink.query(
        standard_metrics.REQUESTS_WAITING.name,
        {"deployment": "chat-deploy"},
        start=VirtualTime(60),
        end=VirtualTime(180),
    )
    assert [s.value.magnitude for s in window] == [9, 14]


def test_modeled_and_measured_samples_of_one_series_keep_their_provenance() -> None:
    sink = InMemoryMetricSink(standard_metrics.ALL)
    modeled = fixtures.time_to_first_token_sample()
    measured = fixtures.measured_time_to_first_token_sample()
    sink.emit(modeled)
    sink.emit(measured)
    assert sink.query(modeled.name) == (modeled, measured)


class _Wrapped:
    """A sink that changes one thing about the fake, to show conformance catches it."""

    def __init__(self, specs: Sequence[MetricSpec]) -> None:
        self.inner = InMemoryMetricSink(specs)

    def emit(self, sample: MetricSample) -> None:
        self.inner.emit(sample)

    def query(
        self,
        name: MetricName,
        labels: Mapping[str, str] | None = None,
        start: VirtualTime | None = None,
        end: VirtualTime | None = None,
    ) -> tuple[MetricSample, ...]:
        return self.inner.query(name, labels, start, end)


class _InEmitOrder(_Wrapped):
    def query(
        self,
        name: MetricName,
        labels: Mapping[str, str] | None = None,
        start: VirtualTime | None = None,
        end: VirtualTime | None = None,
    ) -> tuple[MetricSample, ...]:
        found = self.inner.query(name, labels, start, end)
        return tuple(sorted(found, key=lambda s: s.labels.get("a", "")))


class _InclusiveEnd(_Wrapped):
    def query(
        self,
        name: MetricName,
        labels: Mapping[str, str] | None = None,
        start: VirtualTime | None = None,
        end: VirtualTime | None = None,
    ) -> tuple[MetricSample, ...]:
        found = self.inner.query(name, labels, start)
        return tuple(s for s in found if end is None or s.t <= end)


class _IgnoresLabels(_Wrapped):
    def query(
        self,
        name: MetricName,
        labels: Mapping[str, str] | None = None,
        start: VirtualTime | None = None,
        end: VirtualTime | None = None,
    ) -> tuple[MetricSample, ...]:
        return self.inner.query(name, None, start, end)


class _AnyUnit(_Wrapped):
    def emit(self, sample: MetricSample) -> None:
        if sample.value.unit is Unit.PERCENT and sample.name != "DCGM_FI_DEV_GPU_UTIL":
            sample = sample.model_validate({**dict(sample), "value": sample.value.to(Unit.ONE)})
        self.inner.emit(sample)


class _AnyOrder(_Wrapped):
    """Takes a sample earlier than its series' latest by dropping that series' history."""

    def __init__(self, specs: Sequence[MetricSpec]) -> None:
        super().__init__(specs)
        self.specs = specs

    def emit(self, sample: MetricSample) -> None:
        try:
            self.inner.emit(sample)
        except ValueError as error:
            if "earlier" not in str(error):
                raise
            self.inner = InMemoryMetricSink(self.specs)
            self.inner.emit(sample)


class _StoresThenRefuses(_Wrapped):
    def emit(self, sample: MetricSample) -> None:
        if sample.value.magnitude < 0:
            fixed = sample.value.model_validate({**dict(sample.value), "magnitude": 0.0})
            self.inner.emit(sample.model_validate({**dict(sample), "value": fixed}))
        self.inner.emit(sample)


class _AnswersUnknownLabels(_Wrapped):
    def query(
        self,
        name: MetricName,
        labels: Mapping[str, str] | None = None,
        start: VirtualTime | None = None,
        end: VirtualTime | None = None,
    ) -> tuple[MetricSample, ...]:
        if labels and "c" in labels:
            return ()
        return self.inner.query(name, labels, start, end)


@pytest.mark.parametrize(
    ("make_sink", "match"),
    [
        (_InEmitOrder, "time order"),
        (_InclusiveEnd, "bound times"),
        (_IgnoresLabels, "labels"),
        (_AnyUnit, "another unit"),
        (_AnyOrder, "earlier than its series"),
        (_StoresThenRefuses, "stores a negative counter"),
        (_AnswersUnknownLabels, "label the metric lacks"),
    ],
)
def test_conformance_catches_a_sink_that_breaks_the_contract(
    make_sink: Callable[[Sequence[MetricSpec]], MetricSink], match: str
) -> None:
    with pytest.raises(AssertionError, match=match):
        check_metric_sink(make_sink)


def test_the_wrapped_sink_itself_passes_conformance() -> None:
    check_metric_sink(_Wrapped)
