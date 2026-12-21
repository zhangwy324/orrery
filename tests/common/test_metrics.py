from typing import Any

import pytest
from pydantic import ValidationError

from orrery.common import (
    FrozenMap,
    LabelName,
    MetricKind,
    MetricName,
    MetricSample,
    MetricSpec,
    Provenance,
    Unit,
    Value,
    VirtualTime,
    check_round_trip,
    fixtures,
    parse_labels,
    standard_metrics,
)


@pytest.mark.parametrize(
    "name", ["DCGM_FI_DEV_GPU_UTIL", "vllm:num_requests_waiting", "_x", ":y", "a1"]
)
def test_a_metric_name_follows_prometheus_rules(name: str) -> None:
    assert MetricName(name) == name


@pytest.mark.parametrize("bad", ["", "1abc", "a-b", "a b", "a.b", "__reserved", "é", 3, None])
def test_a_metric_name_outside_prometheus_rules_is_refused(bad: Any) -> None:
    with pytest.raises(ValueError):
        MetricName(bad)


@pytest.mark.parametrize("bad", ["", "1gpu", "a:b", "a-b", "__name__", 1])
def test_a_label_name_outside_prometheus_rules_is_refused(bad: Any) -> None:
    with pytest.raises(ValueError):
        LabelName(bad)


def test_parsed_labels_are_label_names_to_non_blank_values() -> None:
    assert parse_labels({"gpu": "3", "node": "12"}) == {"gpu": "3", "node": "12"}
    assert isinstance(parse_labels({}), FrozenMap)


@pytest.mark.parametrize("bad", [{"gpu": 3}, {"gpu": ""}, {"gpu": " "}, {"a-b": "x"}, {"__x": "y"}])
def test_labels_that_would_match_nothing_do_not_parse(bad: Any) -> None:
    with pytest.raises(ValueError, match="not a label"):
        parse_labels(bad)


def _spec(name: str = "orrery_test_seconds", kind: MetricKind = MetricKind.GAUGE) -> MetricSpec:
    return MetricSpec(
        name=MetricName(name),
        kind=kind,
        unit=Unit.S,
        labels=(LabelName("job_id"),),
        help="A test metric.",
    )


def _sample(magnitude: float = 1.0, unit: Unit = Unit.S, **labels: str) -> MetricSample:
    return MetricSample(
        name=MetricName("orrery_test_seconds"),
        labels=FrozenMap(labels),
        value=Value(magnitude=magnitude, unit=unit, provenance=Provenance.MODELED),
        t=VirtualTime(1),
    )


def test_a_spec_and_a_sample_round_trip() -> None:
    check_round_trip(_spec())
    check_round_trip(_sample(job_id="3"))


@pytest.mark.parametrize(
    "text",
    [
        '{"name": "1bad", "kind": "gauge", "unit": "s", "help": "x"}',
        '{"name": "ok", "kind": "summary", "unit": "s", "help": "x"}',
        '{"name": "ok", "kind": "gauge", "unit": "parsecs", "help": "x"}',
        '{"name": "ok", "kind": "gauge", "unit": "s", "help": " "}',
        '{"name": "ok", "kind": "gauge", "unit": "s", "labels": ["a-b"], "help": "x"}',
        '{"name": "ok", "kind": "gauge", "unit": "s", "labels": ["a", "a"], "help": "x"}',
    ],
)
def test_a_spec_with_a_bad_name_kind_unit_help_or_labels_is_refused(text: str) -> None:
    with pytest.raises(ValidationError):
        MetricSpec.model_validate_json(text)


@pytest.mark.parametrize(
    "labels",
    ['{"a-b": "x"}', '{"__name__": "x"}', '{"gpu": ""}', '{"gpu": " "}', '{"gpu": 3}'],
)
def test_a_sample_with_a_bad_label_is_refused(labels: str) -> None:
    text = (
        '{"name": "x", "labels": ' + labels + ', "t": 0,'
        ' "value": {"magnitude": 1, "unit": "1", "provenance": "modeled"}}'
    )
    with pytest.raises(ValidationError):
        MetricSample.model_validate_json(text)


@pytest.mark.parametrize("t", ["-1", '"5"', "null"])
def test_a_sample_needs_a_virtual_time(t: str) -> None:
    text = (
        '{"name": "x", "t": '
        + t
        + ', "value": {"magnitude": 1, "unit": "1", "provenance": "modeled"}}'
    )
    with pytest.raises(ValidationError):
        MetricSample.model_validate_json(text)


def test_a_spec_takes_a_sample_of_its_metric_with_its_labels_and_unit() -> None:
    _spec().check(_sample(job_id="3"))


@pytest.mark.parametrize(
    ("sample", "match"),
    [
        (_sample(), "labels"),
        (_sample(job_id="3", node="1"), "labels"),
        (_sample(1000.0, Unit.MS, job_id="3"), "is in 's'"),
        (_sample(1.0, Unit.ONE, job_id="3"), "is in 's'"),
    ],
)
def test_a_spec_refuses_a_sample_with_other_labels_or_another_unit(
    sample: MetricSample, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _spec().check(sample)


def test_a_spec_refuses_a_sample_of_another_metric() -> None:
    with pytest.raises(ValueError, match="is not a sample of"):
        _spec("orrery_other_seconds").check(_sample(job_id="3"))


def test_a_counter_refuses_a_negative_sample_and_a_gauge_takes_one() -> None:
    _spec().check(_sample(-1.0, job_id="3"))
    with pytest.raises(ValueError, match="cannot be negative"):
        _spec(kind=MetricKind.COUNTER).check(_sample(-1.0, job_id="3"))
    _spec(kind=MetricKind.COUNTER).check(_sample(0.0, job_id="3"))
    _spec(kind=MetricKind.HISTOGRAM).check(_sample(-1.0, job_id="3"))


def test_the_standard_metrics_have_distinct_names_and_round_trip() -> None:
    names = [spec.name for spec in standard_metrics.ALL]
    assert len(set(names)) == len(names) == 6
    for spec in standard_metrics.ALL:
        check_round_trip(spec)


def test_the_standard_metrics_keep_dcgm_and_vllm_names() -> None:
    assert standard_metrics.GPU_UTILIZATION.name == "DCGM_FI_DEV_GPU_UTIL"
    assert standard_metrics.GPU_UTILIZATION.unit is Unit.PERCENT
    assert standard_metrics.GPU_MEMORY_USED.name == "DCGM_FI_DEV_FB_USED"
    assert standard_metrics.GPU_MEMORY_USED.unit is Unit.MIB
    assert standard_metrics.TIME_TO_FIRST_TOKEN.name == "vllm:time_to_first_token_seconds"
    assert standard_metrics.TIME_TO_FIRST_TOKEN.kind is MetricKind.HISTOGRAM
    assert standard_metrics.REQUESTS_WAITING.name == "vllm:num_requests_waiting"
    # vLLM's per-request TPOT, not its per-token gap (vllm:time_per_output_token_seconds).
    tpot = standard_metrics.TIME_PER_OUTPUT_TOKEN
    assert tpot.name == "vllm:request_time_per_output_token_seconds"
    assert standard_metrics.JOB_PROGRESS.name == "orrery_job_progress_ratio"
    assert standard_metrics.JOB_PROGRESS.labels == ("job_id",)


def test_the_fixture_samples_fit_their_standard_metrics() -> None:
    specs = {spec.name: spec for spec in standard_metrics.ALL}
    samples = (
        fixtures.gpu_utilization_sample(),
        fixtures.time_to_first_token_sample(),
        fixtures.measured_time_to_first_token_sample(),
    )
    for sample in samples:
        specs[sample.name].check(sample)
    provenances = {s.value.provenance for s in samples[1:]}
    assert provenances == {Provenance.MODELED, Provenance.MEASURED}
