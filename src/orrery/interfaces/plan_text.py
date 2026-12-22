"""The text that shows a user a completed request, or why it cannot be completed.

``orrery plan`` prints it. It is separate from the command so that anything that asks a user
to accept a job can show the same text first. It is ASCII but for names the request or the
catalogue chose.
"""

import json
import textwrap
from collections.abc import Callable, Iterable, Mapping, Sequence

import yaml

from orrery.common import (
    ClusterSpec,
    Conflict,
    Contract,
    DatasetSource,
    Dimension,
    Estimate,
    FrozenJson,
    FrozenMap,
    HuggingFaceModel,
    Infeasible,
    LinkSpec,
    ModelSpec,
    ParallelPlan,
    ProxyRule,
    ResolvedTrainingJob,
    RuleApplication,
    TrainingJobRequest,
    Unit,
    Value,
    convert,
    short_form,
    thaw_json,
)


def plan_text(job: ResolvedTrainingJob) -> str:
    """``job`` for a reader: each value with its origin, the estimates, the rules, the conflicts.

    Values are named as a request file names them where it can set them. Every ``Value``
    shows its provenance; nothing else has one to show. Resolved values are exact; estimates,
    and the numbers beside the rules, are rounded to four digits. Where several ``Value``s
    share a line, their bands are left out.
    """
    lines = ["Training job" + _from_preset(job.request.target.preset)]
    lines += _wrap(
        "After each name is where its value came from: user (your request), preset, derived "
        "(computed from the rest) or default. In brackets is what kind of number it is, measured, "
        "modeled, extrapolated or assumed, and the range it may be in."
    )
    lines += ["", *_row("fidelity", job.fidelity, job.origin("fidelity"))]
    lines += ["", "Target: the job at full scale, which is computed, not run"]
    target, resources = job.target, job.resources
    limit = "none" if resources.time_limit is None else _given(resources.time_limit)
    for name, shown in (
        ("model", _model(target.model)),
        ("cluster", _cluster(target.cluster)),
        ("plan", _plan(target.plan)),
        ("training_tokens", _given(target.training_tokens)),
    ):
        lines += _row(name, shown, job.origin("target", name))
    for name, shown in (
        ("nodes", f"{resources.nodes:,}"),
        ("accelerators_per_node", f"{resources.accelerators_per_node:,}"),
        ("time_limit", limit),
    ):
        lines += _row(name, shown, job.origin("resources", name))
    lines += ["", "Target estimate, without failures or queueing", *_estimate(job.target_estimate)]
    if job.proxy is None or job.proxy_estimate is None or job.time_budget is None:
        lines += ["", "Proxy: none, a modeled job runs nothing on this machine"]
    else:
        proxy = job.proxy
        lines += ["", "Proxy: the small job that stands in for it, run on this machine"]
        for name, shown in (
            ("model", _model(proxy.model)),
            ("plan", _plan(proxy.plan)),
            ("dataset", _dataset(proxy.dataset)),
            ("tokenizer", proxy.tokenizer),
            ("hyperparameters", _fields(proxy.hyperparameters)),
            ("steps", f"{proxy.steps:,}"),
            ("seed", str(proxy.seed)),
        ):
            lines += _row(name, shown, job.origin("proxy", name))
        lines += _row("time_budget", _given(job.time_budget), job.origin("time_budget"))
        lines += ["", "Proxy estimate, on this machine", *_estimate(job.proxy_estimate)]
    lines += ["", "Rules applied, to derive values"]
    lines += [line for rule in job.proxy_plan for line in _rule(rule)] or ["  none"]
    lines += ["", "Conflicts, where a rule had to give way"]
    lines += [line for conflict in job.conflicts for line in _conflict(conflict)] or ["  none"]
    return "\n".join(lines)


def infeasible_text(answer: Infeasible) -> str:
    """Why a request cannot be met, then the nearest one that can, as a request file."""
    # What is left out reads back as the default. A default ``kind`` is kept: it tells models apart.
    fields = answer.nearest.model_dump(mode="json", exclude_none=True)
    nearest = {name: value for name, value in fields.items() if value != {}}
    if isinstance(answer.nearest, TrainingJobRequest):
        for side in ("target", "proxy"):
            for name, value in getattr(answer.nearest, side):
                if isinstance(value, Value) and (short := short_form(value)) is not None:
                    nearest[side][name] = short
    return "\n".join(
        [
            *_wrap(f"This request cannot be met: {answer.reason}"),
            "",
            "The nearest request that can be met, as a request file:",
            "",
            yaml.dump(nearest, Dumper=_RequestDumper, sort_keys=False).rstrip("\n"),
        ]
    )


class _RequestDumper(yaml.SafeDumper):
    """Quotes every string that starts as a number may, unless it holds a space, as no number does.

    PyYAML leaves unquoted what YAML 1.1 reads as a string, but ``load_config`` reads YAML 1.2,
    where ``1e5`` and ``0o17`` are numbers.
    """


def _represent_str(dumper: yaml.SafeDumper, text: str) -> yaml.ScalarNode:
    numeric = text.startswith(tuple("+-.0123456789")) and " " not in text
    style = "'" if numeric else None
    return dumper.represent_scalar(  # pyright: ignore[reportUnknownMemberType]
        "tag:yaml.org,2002:str", text, style
    )


_RequestDumper.add_representer(str, _represent_str)


# Layout: a name, where its value came from, and the value, wrapped under itself.

_WIDTH = 100
_LONGEST_KEPT = 50
_KEEP = "\xa0"
"""A space that no line is broken at, printed as a plain one."""
_NAME = 23
_ORIGIN = 9


def _row(name: str, shown: str | Sequence[str], origin: str = "") -> list[str]:
    """One value's lines; each string of ``shown`` starts a line of its own."""
    head = f"  {name:<{_NAME}}{origin:<{_ORIGIN}}" if origin else f"  {name:<{_NAME}}"
    lines: list[str] = []
    for text in [shown] if isinstance(shown, str) else shown:
        lines += _wrap(text, first=head if not lines else " " * len(head), rest=" " * len(head))
    return lines


def _wrap(text: str, first: str = "", rest: str = "") -> list[str]:
    wrapped = textwrap.wrap(
        _KEEP.join(_printable(part) for part in text.split(_KEEP)),
        _WIDTH,
        initial_indent=first,
        subsequent_indent=rest,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return [line.replace(_KEEP, " ") for line in wrapped]


def _list(items: Iterable[str]) -> str:
    """The items on one line, which is wrapped between them, or inside one too long to keep."""
    return ", ".join(i.replace(" ", _KEEP) if len(i) <= _LONGEST_KEPT else i for i in items)


def _printable(text: str) -> str:
    """``text`` with any character that could drive a terminal or break a line escaped."""
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in text)


def _from_preset(preset: str | None) -> str:
    return "" if preset is None else f" from preset {_printable(preset)}"


# What was resolved, exactly as it is.


def _model(model: ModelSpec) -> list[str]:
    if isinstance(model, HuggingFaceModel):
        if model.model_id is not None:
            return [f"{model.model_id}, from Hugging Face"]
        return ["Hugging Face config:", _json_fields(model.config)]
    knobs = _list(f"{knob.role} by {knob.key}" for knob in model.scaling_knobs)
    return [
        f"{model.factory}, with config:",
        _json_fields(model.config),
        f"resized through: {knobs or 'nothing'}",
    ]


def _json_fields(config: FrozenJson) -> str:
    assert isinstance(config, FrozenMap)  # as every model's config is
    return _list(f"{key} {_json(value)}" for key, value in config.items()) or "empty"


def _json(value: FrozenJson) -> str:
    return value if isinstance(value, str) else json.dumps(thaw_json(value))


def _fields(contract: Contract) -> str:
    return _list(f"{name} {value}" for name, value in contract)


def _dataset(source: DatasetSource) -> str:
    parts = [source.dataset, f"split {source.split}"]
    if source.subset is not None:
        parts.insert(1, f"subset {source.subset}")
    parts.append("latest revision" if source.revision is None else f"revision {source.revision}")
    return _list(parts)


def _plan(plan: ParallelPlan) -> list[str]:
    recompute = plan.recompute_granularity
    return [
        f"{_count(plan.world_size, 'accelerator')} = tensor {plan.tensor_model_parallel_size} x "
        f"pipeline {plan.pipeline_model_parallel_size} x context {plan.context_parallel_size} x "
        f"data {plan.data_parallel_size}",
        _list(
            [
                f"expert parallel {plan.expert_model_parallel_size}",
                f"virtual pipeline {plan.virtual_pipeline_model_parallel_size}",
                f"sequence parallel {'on' if plan.sequence_parallel else 'off'}",
                f"ZeRO stage {plan.zero_stage}",
            ]
        ),
        _list(
            [
                f"global batch {plan.global_batch_size:,} x {plan.seq_length:,} tokens",
                f"micro-batch {plan.micro_batch_size:,}",
                f"gradient accumulation {plan.gradient_accumulation_steps:,}",
            ]
        ),
        f"precision {plan.precision}, recompute {'none' if recompute is None else recompute}",
    ]


def _cluster(cluster: ClusterSpec) -> list[str]:
    node, accelerator, storage = cluster.node, cluster.node.accelerator, cluster.storage
    lines = [
        f"{cluster.name}: {_count(cluster.node_count, 'node')} of {node.name}, each with "
        f"{node.accelerators_per_node} x {accelerator.name}",
        "accelerator: "
        + _values({"memory": accelerator.memory, "bandwidth": accelerator.memory_bandwidth}),
        "peak compute: " + _values({str(p.precision): p.rate for p in accelerator.peak_compute}),
        f"host memory: {_given(node.host_memory)}",
    ]
    if node.intra_node_link is not None:
        lines.append(f"in a node: {_link(node.intra_node_link)}")
    below = "nodes"
    for tier in cluster.tiers:
        lines.append(
            f"{tier.name}: {tier.group_size} {below} each, {_link(tier.link)}, "
            f"oversubscription{_KEEP}{tier.oversubscription}"
        )
        below = f"{tier.name} groups"
    lines.append(
        f"storage: {storage.name}, "
        + _values(
            {
                "capacity": storage.capacity,
                "read": storage.read_bandwidth,
                "write": storage.write_bandwidth,
            }
        )
    )
    failures = {str(c.component): c.mtbf for c in cluster.failures.components}
    lines.append(f"mean time between failures: {_values(failures) if failures else 'none set'}")
    return lines


def _link(link: LinkSpec) -> str:
    return f"{link.name}, {_values({'bandwidth': link.bandwidth, 'latency': link.latency})}"


def _count(number: int, noun: str) -> str:
    return f"{number:,} {noun}{'' if number == 1 else 's'}"


# What was estimated or computed on the way, rounded.


def _estimate(estimate: Estimate) -> list[str]:
    run, step, memory = estimate.run, estimate.run.step, estimate.memory
    peak = memory.peak
    step_time, needs = _readable(step.total, _STEP_UNITS), _readable(peak.total)
    stages = len(memory.stages)
    shown = [estimate.parameters, run.time, memory.capacity]
    sources = {v.derivation.source for v in shown if v.derivation and v.derivation.source}
    return [
        *_row("run time", _rounded(run.time)),
        *_row("accelerator time", _rounded(run.accelerator_time)),
        *_row("parameters", _rounded(estimate.parameters)),
        *_row("steps", f"{run.steps:,}"),
        *_row(
            "time per step",
            [
                _labelled(step_time, _four_digits),
                _rounded_parts(
                    {
                        "compute": step.compute,
                        "communication": step.communication,
                        "bubble": step.bubble,
                        "optimizer": step.optimizer,
                    },
                    step_time.unit,
                ),
            ],
        ),
        *_row("throughput", _rounded(run.throughput)),
        *_row("training compute", _rounded(run.flop)),
        *_row("MFU", _rounded(step.mfu.to(Unit.PERCENT))),
        *_row(
            "accelerator memory",
            [
                _values({"needs": needs, "has": _readable(memory.capacity)}, _four_digits)
                + ("" if stages == 1 else f", at the fullest of {stages} pipeline stages"),
                _rounded_parts(
                    {
                        "parameters": peak.parameters,
                        "gradients": peak.gradients,
                        "optimizer": peak.optimizer_state,
                        "activations": peak.activations,
                        "workspace": peak.workspace,
                    },
                    needs.unit,
                ),
            ],
        ),
        *_row("estimated by", sorted(sources) or "not stated"),
    ]


_UNITLESS = {
    ProxyRule.FIT_HOST: " parameters",
    ProxyRule.TOKENS_PER_PARAMETER: " tokens per parameter",
}
"""What a rule's values count when their unit is 1."""


def _rule(rule: RuleApplication) -> list[str]:
    lines = _wrap(f"{rule.rule}: sets {', '.join(rule.fields)}", first="  ", rest="    ")
    lines += _wrap(rule.note, first="    ", rest="    ")
    sides = {"target": rule.target, "proxy": rule.proxy}
    for side, value in sides.items():
        if value is not None:
            lines += _wrap(f"{side}: {_ruled(rule.rule, value)}", first="    ", rest="    ")
    return lines


def _conflict(conflict: Conflict) -> list[str]:
    rule = conflict.rule
    return [
        line
        for text, first in (
            (f"{rule}: relaxed", "  "),
            (f"why: {conflict.reason}", "    "),
            (f"the rule gives: {_ruled(rule, conflict.default)}", "    "),
            (f"used instead: {_ruled(rule, conflict.used)}", "    "),
        )
        for line in _wrap(text, first=first, rest="    ")
    ]


def _ruled(rule: ProxyRule, value: Value) -> str:
    return _rounded(value, _UNITLESS.get(rule, ""))


# Numbers.


def _exact(number: float) -> str:
    if number.is_integer() and abs(number) < 1e16:  # past it, str() is shorter
        return _scaled(number) or f"{number:,.0f}"
    return str(number)


def _given(value: Value) -> str:
    """``value`` exactly, in its own unit."""
    return _labelled(value, _exact)


def _values(values: Mapping[str, Value], number: Callable[[float], str] = _exact) -> str:
    """Several Values on one line, with one label at the end if it is the same for all."""
    amounts = {name: f"{name} {_amount(value, number)}" for name, value in values.items()}
    labels = {value.provenance for value in values.values()}
    if len(labels) == 1:
        return f"{_list(amounts.values())}{_KEEP}({labels.pop()})"
    return _list(f"{amounts[name]} ({value.provenance})" for name, value in values.items())


def _rounded(value: Value, unitless: str = "") -> str:
    """``value`` to four digits, in the unit that suits its size; ``unitless`` names what it
    counts if its unit is 1."""
    return _labelled(_readable(value), _four_digits, unitless)


def _rounded_parts(values: Mapping[str, Value], unit: Unit) -> str:
    """The parts of a total shown in ``unit``, in the same unit so that they compare."""
    return _values({name: value.to(unit) for name, value in values.items()}, _four_digits)


def _labelled(value: Value, number: Callable[[float], str], unitless: str = "") -> str:
    band = ""
    if value.band is not None:
        band = f", {number(value.band[0])} to {number(value.band[1])}"
    return f"{_amount(value, number, unitless)} ({value.provenance}{band})"


def _amount(value: Value, number: Callable[[float], str], unitless: str = "") -> str:
    unit = unitless if value.unit is Unit.ONE else f" {value.unit}"
    return number(value.magnitude) + unit


_TIME_UNITS = (Unit.D, Unit.H, Unit.MIN, Unit.S, Unit.MS, Unit.US)
_STEP_UNITS = (Unit.S, Unit.MS, Unit.US)
"""A step's: training logs give it in seconds, however long it is."""
_UNITS = {
    Dimension.TIME: _TIME_UNITS,
    Dimension.DATA: (Unit.TIB, Unit.GIB, Unit.MIB, Unit.KIB, Unit.B),
    Dimension.ACCELERATOR_TIME: (Unit.GPU_H, Unit.GPU_S),
}
"""The units to choose from, largest first. A Value of another dimension keeps its own."""


def _readable(value: Value, units: Sequence[Unit] = ()) -> Value:
    """``value`` in the largest of ``units`` that makes it at least 1."""
    for unit in units or _UNITS.get(value.unit.dimension, ()):
        if convert(value.magnitude, value.unit, unit) >= 1:
            return value.to(unit)
    return value


def _four_digits(number: float) -> str:
    """``number`` to four digits, or as it is if it is a whole number below a million."""
    if number.is_integer() and abs(number) < 1e6:
        return f"{number:,.0f}"
    number = float(f"{number:.4g}")
    return _scaled(number) or (f"{number:,.0f}" if 1e3 <= abs(number) < 1e6 else f"{number:g}")


def _scaled(number: float) -> str | None:
    """``number`` in millions, billions or trillions, or None if that would round it."""
    for exponent, name in ((12, "trillion"), (9, "billion"), (6, "million")):
        if 10**exponent <= abs(number) < 1e15:
            text = f"{number / 10**exponent:g}"
            return f"{text} {name}" if float(f"{text}e{exponent}") == number else None
    return None
