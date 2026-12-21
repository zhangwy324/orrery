"""The metrics stream: declared metrics, their samples on the virtual clock, and the sink.

Metrics follow Prometheus: a metric has a name, a kind and a fixed set of label names; a
series is one metric with one set of label values; a sample is one reading of a series at
a virtual time. Unlike Prometheus, a sample's reading is a ``Value``, so its provenance,
band and derivation travel with it (T10-D1). Every metric is declared by a ``MetricSpec``
(T10-D2); a sink takes only the metrics it was built with.
"""

import re
from collections.abc import Mapping
from enum import StrEnum
from typing import Any, Protocol, Self

from pydantic import Field, GetCoreSchemaHandler, model_validator
from pydantic_core import CoreSchema, core_schema

from orrery.common.core import Contract, FrozenMap, NonBlank, Unit, Value, VirtualTime

_METRIC_NAME = re.compile(r"[a-zA-Z_:][a-zA-Z0-9_:]*")
_LABEL_NAME = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")


def _str_schema(cls: type[str]) -> CoreSchema:
    return core_schema.no_info_after_validator_function(
        cls,
        core_schema.str_schema(strict=True),
        serialization=core_schema.plain_serializer_function_ser_schema(str, when_used="json"),
    )


class MetricName(str):
    """A metric's name, by Prometheus's rules: ``[a-zA-Z_:][a-zA-Z0-9_:]*``.

    ``MetricName("vllm:num_requests_waiting")``. Names starting ``__`` are Prometheus's own
    and are refused, as is anything else outside the grammar, so a ``MetricName`` is always
    well formed. In JSON it is a plain string.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        if (
            not isinstance(value, str)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not _METRIC_NAME.fullmatch(value)
            or value.startswith("__")
        ):
            raise ValueError(f"not a metric name: {value!r}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return _str_schema(cls)


class LabelName(str):
    """A label's name, by Prometheus's rules: ``[a-zA-Z_][a-zA-Z0-9_]*``, not starting ``__``.

    ``LabelName("gpu")``; anything else raises ``ValueError``. In JSON it is a plain string.
    """

    __slots__ = ()

    def __new__(cls, value: str) -> Self:
        if (
            not isinstance(value, str)  # pyright: ignore[reportUnnecessaryIsInstance]
            or not _LABEL_NAME.fullmatch(value)
            or value.startswith("__")
        ):
            raise ValueError(f"not a label name: {value!r}")
        return super().__new__(cls, value)

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return _str_schema(cls)


class MetricKind(StrEnum):
    """How a metric's samples combine, as Prometheus's metric types say."""

    GAUGE = "gauge"
    """A reading that goes up and down: utilization, memory used, queue depth."""
    COUNTER = "counter"
    """A running total, never negative: tokens served, requests finished."""
    HISTOGRAM = "histogram"
    """One observation per sample, such as one request's latency, for box 5 to bucket."""


class MetricSample(Contract):
    """One reading of one series: a metric's ``name``, its ``labels``, a ``Value`` at ``t``.

    Each label name follows Prometheus's rules (``LabelName``) and each label value is
    ``NonBlank`` (Prometheus treats an empty value as an absent label). Whether the sample
    fits its metric is the ``MetricSpec``'s to say (``MetricSpec.check``).
    """

    name: MetricName
    labels: FrozenMap[NonBlank] = Field(
        default_factory=FrozenMap, json_schema_extra={"default": {}}
    )
    value: Value
    t: VirtualTime

    @model_validator(mode="after")
    def _label_names(self) -> Self:
        for name in self.labels:
            LabelName(name)
        return self


class MetricSpec(Contract):
    """A declared metric: its ``name``, ``kind``, ``unit``, label names and ``help`` text.

    ``labels`` names every label each of its samples carries, each once. The unit is exact:
    a sample in another unit, even of the same dimension, is refused, so every reader gets
    one unit per metric (T10-D10).
    """

    name: MetricName
    kind: MetricKind
    unit: Unit
    labels: tuple[LabelName, ...] = ()
    help: NonBlank

    @model_validator(mode="after")
    def _distinct_labels(self) -> Self:
        if len(set(self.labels)) != len(self.labels):
            raise ValueError(f"metric {self.name} names a label twice")
        return self

    def check(self, sample: MetricSample) -> None:
        """Raise ``ValueError`` unless ``sample`` is a sample of this metric.

        It must have this metric's name, exactly its labels, a Value in its unit and, for a
        counter, a magnitude that is not negative.
        """
        if sample.name != self.name:
            raise ValueError(f"a sample of {sample.name} is not a sample of {self.name}")
        if set(sample.labels) != set(self.labels):
            raise ValueError(
                f"{self.name} takes the labels {sorted(self.labels)}, not {sorted(sample.labels)}"
            )
        if sample.value.unit is not self.unit:
            raise ValueError(
                f"{self.name} is in {self.unit.value!r}, not {sample.value.unit.value!r}"
            )
        if self.kind is MetricKind.COUNTER and sample.value.magnitude < 0:
            raise ValueError(f"the counter {self.name} cannot be negative")


class MetricSink(Protocol):
    """Where every box sends metric samples, and where box 4's readers read them (T10-D6).

    Box 5 provides it, built from the ``MetricSpec``s it accepts; ``InMemoryMetricSink`` is
    the fake. Checked by ``check_metric_sink``.
    """

    def emit(self, sample: MetricSample) -> None:
        """Store ``sample``.

        Raises ``ValueError``, storing nothing, if its metric is not declared, if it does
        not fit its ``MetricSpec``, or if it is earlier than the latest sample of its series
        (samples at the same time are kept in the order emitted) (T10-D11).
        """
        ...

    def query(
        self,
        name: MetricName,
        labels: Mapping[str, str] | None = None,
        start: VirtualTime | None = None,
        end: VirtualTime | None = None,
    ) -> tuple[MetricSample, ...]:
        """The samples of the metric ``name`` with every label in ``labels``, ``start <= t < end``.

        ``labels`` matches by equality and may name only some of the metric's labels;
        ``start`` and ``end`` default to no bound. Samples come in time order, and in the
        order emitted at equal times. Raises ``ValueError`` if ``name`` is not declared or
        ``labels`` names a label the metric does not have (a misspelt label would otherwise
        match nothing, silently).
        """
        ...
