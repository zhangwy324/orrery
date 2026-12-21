"""The metrics every box shares: emitters and readers name them from here (T10-D2, T10-D3).

Metrics a real tool exports keep that tool's name: GPU metrics are the DCGM exporter's,
serving metrics vLLM's. Orrery's own start ``orrery_`` and end in their unit, as
Prometheus names do. Labels are Orrery's (T10-D9): ``cluster`` (a ``ClusterSpec``'s name),
``node`` and ``gpu`` (numbers, as a ``Placement`` counts them), ``job_id``, ``deployment``
and ``model_name``. Adding a metric is a change to this module (ROADMAP R3).
"""

from orrery.common.contracts.metrics import LabelName, MetricKind, MetricName, MetricSpec
from orrery.common.core import Unit

_GPU = (LabelName("cluster"), LabelName("node"), LabelName("gpu"))
_SERVING = (LabelName("deployment"), LabelName("model_name"))

GPU_UTILIZATION = MetricSpec(
    name=MetricName("DCGM_FI_DEV_GPU_UTIL"),
    kind=MetricKind.GAUGE,
    unit=Unit.PERCENT,
    labels=_GPU,
    help="GPU utilization: the share of time a kernel was running.",
)
GPU_MEMORY_USED = MetricSpec(
    name=MetricName("DCGM_FI_DEV_FB_USED"),
    kind=MetricKind.GAUGE,
    unit=Unit.MIB,
    labels=_GPU,
    help="GPU framebuffer memory in use.",
)
JOB_PROGRESS = MetricSpec(
    name=MetricName("orrery_job_progress_ratio"),
    kind=MetricKind.GAUGE,
    unit=Unit.ONE,
    labels=(LabelName("job_id"),),
    help="How much of a job's work is done, from 0 to 1.",
)
TIME_TO_FIRST_TOKEN = MetricSpec(
    name=MetricName("vllm:time_to_first_token_seconds"),
    kind=MetricKind.HISTOGRAM,
    unit=Unit.S,
    labels=_SERVING,
    help="One request's time from arrival to its first output token.",
)
TIME_PER_OUTPUT_TOKEN = MetricSpec(
    name=MetricName("vllm:request_time_per_output_token_seconds"),
    kind=MetricKind.HISTOGRAM,
    unit=Unit.S,
    labels=_SERVING,
    help="One request's mean time between output tokens after the first (TPOT).",
)
REQUESTS_WAITING = MetricSpec(
    name=MetricName("vllm:num_requests_waiting"),
    kind=MetricKind.GAUGE,
    unit=Unit.ONE,
    labels=_SERVING,
    help="Requests queued and not yet scheduled.",
)

ALL: tuple[MetricSpec, ...] = (
    GPU_UTILIZATION,
    GPU_MEMORY_USED,
    JOB_PROGRESS,
    TIME_TO_FIRST_TOKEN,
    TIME_PER_OUTPUT_TOKEN,
    REQUESTS_WAITING,
)
"""Every standard metric: what a lab's sink is built with."""
