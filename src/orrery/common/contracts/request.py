"""Requests: what a user asks for, and the complete job box 4's resolver makes of it.

A ``JobRequest`` may set any subset of a job's target and proxy values, dimension by
dimension (PRD §4.7, T12-D2). Box 4's resolver completes it into a ``ResolvedJob`` in which
both sides are whole: the target as box 2 prices it, and the proxy as the ``RealJob`` box 3
runs (T12-D3). Each value is marked with where it came from: the user, the named preset,
a proxy-map rule or a documented default (T12-D4). The ``ProxyPlan`` lists the rules that
set the derived values, and the conflicts list each rule the resolver had to relax, and
why (T12-D5). A request that cannot be completed resolves to an ``Infeasible``, with the
reason and the nearest request that can (T12-D6). Confirming a resolved job is the lab's
business, not these types' (T12-D10).

A resolved job carries what its derived values rest on (T12-D7): each side's parameter
count, run estimate and memory report, as box 2 predicts them on that side's hardware.
A proxy's predicted host time never passes its time budget, which is a limit, not a
duration to fill (PRD §4.7).
"""

import math
from enum import StrEnum
from typing import Annotated, ClassVar, Literal, Protocol, Self

from pydantic import Field, model_validator

from orrery.common.contracts.cost import MemoryReport, RunEstimate
from orrery.common.contracts.execution import (
    CheckpointRef,
    DatasetSource,
    EvalJob,
    Hyperparameters,
    ServingJob,
    TrainingJob,
)
from orrery.common.contracts.hardware import ClusterSpec, check_measure
from orrery.common.contracts.workload import HfModelId, ModelSpec, ParallelPlan, ServingLayout
from orrery.common.core import (
    Contract,
    Dimension,
    FrozenMap,
    NonBlank,
    Provenance,
    RunId,
    Unit,
    Value,
    convert,
)

DEFAULT_TOKENS_PER_PARAMETER = 20.0
"""Training tokens per parameter when a request sets none and names no preset (PRD §4.7)."""

RATIO_TOLERANCE = 0.01
"""How far a resolved tokens-per-parameter ratio may be from the one it keeps, relatively:
the proxy trains whole steps, so its tokens round up to a step's."""


class Origin(StrEnum):
    """Where a resolved value came from (PRD §4.7), in the order they are applied."""

    USER = "user"
    """Set in the request; never changed."""
    PRESET = "preset"
    """Taken from the preset the request names."""
    DERIVED = "derived"
    """Computed: by a proxy-map rule, or by box 2 (a parallelism layout it searched for)."""
    DEFAULT = "default"
    """A documented default (20 tokens per parameter, the default host time budget)."""


class Fidelity(StrEnum):
    """How a job runs (PRD §4.3)."""

    REAL = "real"
    """Its proxy runs for real on the host."""
    SAMPLED = "sampled"
    """Part of it runs for real; the rest is modeled."""
    MODELED = "modeled"
    """Only box 2 and the simulator compute it: there is no proxy."""


class ProxyRule(StrEnum):
    """A proxy-map rule the resolver applies to derive a value (PRD §5)."""

    SAME_AS_TARGET = "same_as_target"
    """A dimension set on one side only is the same on the other: with no target, the
    target is the proxy's value (PRD §4.7); a dimension the host can hold keeps the
    target's value on the proxy (the tokenizer, the dataset)."""
    FIT_HOST = "fit_host"
    """The proxy model is shrunk by its scaling knobs to fit the host's memory (PRD §5.1)."""
    TOKENS_PER_PARAMETER = "tokens_per_parameter"
    """The proxy trains on as many tokens per parameter as the target (PRD §5.1)."""
    TIME_BUDGET = "time_budget"
    """The proxy's tokens are capped so its predicted host time is within its budget."""
    SCALE_BATCH = "scale_batch"
    """The proxy's batch, context and schedule are scaled to its size and the host, keeping
    the schedule's shape (PRD §5.1)."""
    FROM_CHECKPOINT = "from_checkpoint"
    """An eval or serving job runs the model and tokenizer its checkpoint was trained with,
    up to that model's context."""


def _path(*parts: str) -> str:
    return ".".join(parts)


class TrainingTargetRequest(Contract):
    """The target values a training request sets; any may be left out.

    ``preset`` names a catalogue preset, whose model, cluster, plan and tokens fill what
    the request leaves out. Training tokens are given as a count or as tokens per
    parameter, not both. ``nodes`` and ``accelerators_per_node`` are what the job asks the
    scheduler for (``#SBATCH --nodes``, ``--gpus-per-node``), and ``time_limit`` its
    virtual time limit (``--time``).
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    preset: NonBlank | None = None
    model: ModelSpec | None = None
    cluster: ClusterSpec | None = None
    plan: ParallelPlan | None = None
    training_tokens: Value | None = None
    tokens_per_parameter: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    nodes: int | None = Field(default=None, ge=1)
    accelerators_per_node: int | None = Field(default=None, ge=1)
    time_limit: Value | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _check_tokens(self.training_tokens, self.tokens_per_parameter)
        if self.time_limit is not None:
            check_measure(self.time_limit, Dimension.TIME, "time limit")
        if self.cluster is not None:
            if self.nodes is not None and self.nodes > self.cluster.node_count:
                raise ValueError(
                    f"{self.nodes} nodes asked of a cluster of {self.cluster.node_count}"
                )
            per_node = self.cluster.node.accelerators_per_node
            if self.accelerators_per_node is not None and self.accelerators_per_node > per_node:
                raise ValueError(
                    f"{self.accelerators_per_node} accelerators per node asked of nodes of "
                    f"{per_node}"
                )
        return self


class TrainingProxyRequest(Contract):
    """The proxy values a training request sets; any may be left out.

    The proxy runs on the host's one device, so a plan given here has a world size of 1.
    ``time_budget`` is the most host time the proxy may take: a limit, not a duration to
    fill (PRD §4.7). Training tokens are given as a count or per parameter, not both.
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    model: ModelSpec | None = None
    plan: ParallelPlan | None = None
    training_tokens: Value | None = None
    tokens_per_parameter: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    time_budget: Value | None = None
    dataset: DatasetSource | None = None
    tokenizer: HfModelId | None = None
    hyperparameters: Hyperparameters | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _check_tokens(self.training_tokens, self.tokens_per_parameter)
        _check_one_device(self.plan)
        if self.time_budget is not None:
            check_measure(self.time_budget, Dimension.TIME, "time budget")
        return self

    @property
    def is_empty(self) -> bool:
        """Whether the request sets nothing on the proxy."""
        return all(getattr(self, name) is None for name in type(self).model_fields)


def _check_tokens(tokens: Value | None, per_parameter: float | None) -> None:
    if tokens is not None and per_parameter is not None:
        raise ValueError("give training tokens or tokens per parameter, not both")
    if tokens is not None:
        check_measure(tokens, Dimension.TOKENS, "training tokens")


class TrainingJobRequest(Contract):
    """A request to train a model: target and proxy values, any subset (T12-D1, T12-D2).

    ``fidelity`` and ``seed``, when set, are the job's; a request for a Modeled job, which
    has no proxy, sets nothing on the proxy.
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    kind: Literal["training"] = "training"
    target: TrainingTargetRequest = Field(default_factory=TrainingTargetRequest)
    proxy: TrainingProxyRequest = Field(default_factory=TrainingProxyRequest)
    fidelity: Fidelity | None = None
    seed: int | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.fidelity is Fidelity.MODELED and (not self.proxy.is_empty or self.seed is not None):
            raise ValueError("a Modeled job has no proxy, so a request for one sets none")
        return self


class EvalJobRequest(Contract):
    """A request to evaluate a saved checkpoint (T12-D1): the checkpoint, and any of the rest.

    Its fields are an ``EvalJob``'s, named the same, but its run ID, model and tokenizer,
    which are always the checkpoint's run's (T12-D23): what the request leaves out the
    resolver fills in. An eval runs for real, on the host's one device, so it has no
    fidelity to choose.
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    kind: Literal["eval"] = "eval"
    checkpoint: CheckpointRef
    plan: ParallelPlan | None = None
    suite: NonBlank | None = None
    tasks: tuple[NonBlank, ...] | None = Field(default=None, min_length=1)
    datasets: tuple[DatasetSource, ...] | None = None
    steps: int | None = Field(default=None, ge=1)
    seed: int | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _check_one_device(self.plan)
        if self.tasks is not None and len(set(self.tasks)) != len(self.tasks):
            raise ValueError(f"the request names a task twice: {self.tasks}")
        if self.datasets is not None and len(set(self.datasets)) != len(self.datasets):
            raise ValueError("the request names a dataset twice")
        return self


class ServingJobRequest(Contract):
    """A request to serve a saved checkpoint on the host's engine (T12-D1).

    Its fields are a ``ServingJob``'s, named the same, but its run ID, model and tokenizer,
    which are always the checkpoint's run's (T12-D23): what the request leaves out the
    resolver fills in. A layout given here is for one device. A ``max_model_len`` past the
    checkpoint's model's context resolves to no ``ServingJob``, so the resolver gives it
    ``Infeasible`` (T12-D23). Serving fleets and their traffic are box 4's.
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    kind: Literal["serving"] = "serving"
    checkpoint: CheckpointRef
    layout: ServingLayout | None = None
    max_model_len: int | None = Field(default=None, ge=1)
    max_num_seqs: int | None = Field(default=None, ge=1)
    seed: int | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.layout is not None and self.layout.accelerators != 1:
            raise ValueError(f"a real job runs on one device, not {self.layout.accelerators}")
        return self


def _check_one_device(plan: ParallelPlan | None) -> None:
    if plan is not None and plan.world_size != 1:
        raise ValueError(f"a real job runs on one device, not {plan.world_size}")


JobRequest = Annotated[
    TrainingJobRequest | EvalJobRequest | ServingJobRequest, Field(discriminator="kind")
]
"""Any request for a job, told apart by ``kind`` (T12-D1)."""


class Resources(Contract):
    """What a job asks the scheduler for: whole nodes of accelerators, and a time limit.

    The target's plan uses every accelerator asked for: ``nodes`` times
    ``accelerators_per_node`` is its world size. ``time_limit`` is virtual time, or None
    for the partition's limit.
    """

    nodes: int = Field(ge=1)
    accelerators_per_node: int = Field(ge=1)
    time_limit: Value | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.time_limit is not None:
            check_measure(self.time_limit, Dimension.TIME, "time limit")
        return self

    @property
    def accelerators(self) -> int:
        """How many accelerators the job holds."""
        return self.nodes * self.accelerators_per_node


class TrainingTarget(Contract):
    """The target of a resolved training job: what box 2 prices at full scale (T12-D3)."""

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    model: ModelSpec
    cluster: ClusterSpec
    plan: ParallelPlan
    training_tokens: Value

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        check_measure(self.training_tokens, Dimension.TOKENS, "training tokens")
        if self.plan.world_size > self.cluster.accelerator_count:
            raise ValueError(
                f"the plan needs {self.plan.world_size} accelerators, but the cluster has "
                f"{self.cluster.accelerator_count}"
            )
        return self


class Estimate(Contract):
    """What box 2 predicts for one side of a job on that side's hardware (T12-D7).

    ``parameters`` is the model's parameter count, a Modeled Value in ``Unit.ONE``, traced
    by box 2. ``run`` is the whole run, failure-free, and ``memory`` the plan's memory per
    accelerator, which must fit: a job that does not fit is infeasible.
    """

    parameters: Value
    run: RunEstimate
    memory: MemoryReport

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        p = self.parameters
        if p.unit is not Unit.ONE or p.provenance is not Provenance.MODELED or p.magnitude < 1:
            raise ValueError("a parameter count is a Modeled count of at least 1, in unit 1")
        if not self.memory.fits:
            raise ValueError("a resolved job's plan must fit its accelerators' memory")
        return self


class RuleApplication(Contract):
    """One proxy-map rule the resolver applied: the target and proxy values it links, and
    the resolved fields it set (T12-D5).

    ``target`` and ``proxy`` are the dimension's value on each side where it is a number
    (parameters, tokens per parameter, tokens per step), in the same dimension; a rule over
    a model or a plan as a whole gives neither. ``fields`` are paths into the resolved job
    (``"proxy.model"``, ``"target.plan"``), each named once and marked derived; ``note``
    says, for a reader, what the rule did here.
    """

    rule: ProxyRule
    target: Value | None = None
    proxy: Value | None = None
    fields: tuple[NonBlank, ...] = Field(min_length=1)
    note: NonBlank

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if len(set(self.fields)) != len(self.fields):
            raise ValueError(f"a rule application names a field twice: {self.fields}")
        if (
            self.target is not None
            and self.proxy is not None
            and self.target.unit.dimension is not self.proxy.unit.dimension
        ):
            raise ValueError("a rule's target and proxy values measure different things")
        return self


class Conflict(Contract):
    """A rule the resolver relaxed: what the rule would give, what it used, and why.

    The user's values, or another rule, forced the change (PRD §4.7): a fixed proxy size
    and time budget force a lower tokens-per-parameter ratio. ``default`` and ``used``
    differ, in the same dimension.
    """

    rule: ProxyRule
    default: Value
    used: Value
    reason: NonBlank

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.default.unit.dimension is not self.used.unit.dimension:
            raise ValueError("a conflict's default and used values measure different things")
        used = convert(self.used.magnitude, self.used.unit, self.default.unit)
        if math.isclose(used, self.default.magnitude, rel_tol=1e-9):
            raise ValueError("a conflict's used value is the rule's own")
        return self


def _check_marked(
    origins: FrozenMap[Origin], expected: tuple[str, ...], plan: tuple[RuleApplication, ...]
) -> None:
    """Every path in ``expected`` marked, and no other; rules set derived fields only, and
    every derived proxy field is set by a rule."""
    if tuple(origins) != expected:
        missing = sorted(set(expected) - set(origins))
        unknown = sorted(set(origins) - set(expected))
        raise ValueError(f"marks missing for {missing}; marks for no field: {unknown}")
    applied: set[str] = set()
    for application in plan:
        for path in application.fields:
            if origins.get(path) is not Origin.DERIVED:
                raise ValueError(
                    f"rule {application.rule} sets {path!r}, which is not a derived field"
                )
            applied.add(path)
    for path, origin in origins.items():
        if path.startswith("proxy.") and origin is Origin.DERIVED and path not in applied:
            raise ValueError(f"no rule in the proxy plan sets the derived {path!r}")


def _check_user_marks(origins: FrozenMap[Origin], given: dict[str, object]) -> None:
    """A user mark only on a path whose value in ``given`` the request sets (T12-D18)."""
    for path, origin in origins.items():
        if origin is Origin.USER and given.get(path) is None:
            raise ValueError(f"{path!r} is marked user, but the request does not set it")


def _check_kept(origins: FrozenMap[Origin], path: str, given: object, resolved: object) -> None:
    """A value the request sets is kept and marked user (PRD §4.7)."""
    if given is None:
        return
    if resolved != given or origins[path] is not Origin.USER:
        raise ValueError(f"the request sets {path!r}, so it is kept and marked user")


def _either(a: object, b: object) -> object:
    """``a`` if the request sets it, else ``b``: one value of two ways to give it."""
    return a if a is not None else b


_TARGET_FIELDS = tuple(TrainingTarget.model_fields)
_PROXY_FIELDS = tuple(f for f in TrainingJob.model_fields if f not in ("kind", "run_id"))
_RESOURCE_FIELDS = tuple(Resources.model_fields)


def proxy_tokens(job: TrainingJob) -> int:
    """The tokens a proxy training job trains on: its steps of its plan's tokens."""
    return job.steps * job.plan.tokens_per_step


def _tokens(value: Value) -> float:
    return convert(value.magnitude, value.unit, Unit.TOKENS)


def _seconds(value: Value) -> float:
    return convert(value.magnitude, value.unit, Unit.S)


class ResolvedTrainingJob(Contract):
    """A training request completed: both sides whole, each value marked (T12-D3, T12-D4).

    ``request`` is the request as given. ``target`` is what box 2 prices; ``proxy`` the
    ``RealJob`` box 3 runs, absent only for a Modeled job. ``origins`` marks every field,
    by its path: ``target.<field>`` for each target field, ``proxy.<field>`` for each proxy
    job field but its kind and run ID (box 4 mints those), ``resources.<field>``,
    ``fidelity`` and, with a proxy, ``time_budget``. A value the request sets is kept and
    marked user; a derived proxy value is set by a rule in ``proxy_plan``; ``conflicts``
    lists each rule relaxed. ``target_estimate`` and ``proxy_estimate`` are box 2's
    predictions; the proxy's runs the proxy job's steps within ``time_budget``.
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    kind: Literal["training"] = "training"
    request: TrainingJobRequest
    target: TrainingTarget
    proxy: TrainingJob | None
    fidelity: Fidelity
    resources: Resources
    time_budget: Value | None
    origins: FrozenMap[Origin]
    proxy_plan: tuple[RuleApplication, ...] = ()
    conflicts: tuple[Conflict, ...] = ()
    target_estimate: Estimate
    proxy_estimate: Estimate | None

    def origin(self, *path: str) -> Origin:
        """The mark on the field at ``path``: ``origin("proxy", "model")``."""
        return self.origins[_path(*path)]

    @property
    def marked_fields(self) -> tuple[str, ...]:
        """The paths ``origins`` must mark, exactly."""
        paths = [_path("target", f) for f in _TARGET_FIELDS]
        paths += [_path("resources", f) for f in _RESOURCE_FIELDS]
        paths.append("fidelity")
        if self.proxy is not None:
            paths += [_path("proxy", f) for f in _PROXY_FIELDS]
            paths.append("time_budget")
        return tuple(sorted(paths))

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        self._check_sides()
        self._check_marks()
        self._check_user_values()
        self._check_estimates()
        return self

    def _check_sides(self) -> None:
        has_proxy = self.proxy is not None
        if has_proxy == (self.fidelity is Fidelity.MODELED):
            raise ValueError("a job has a proxy unless, and only if, it is Modeled")
        if (self.proxy_estimate is not None) != has_proxy:
            raise ValueError("a proxy estimate is given with a proxy, and only then")
        if (self.time_budget is not None) != has_proxy:
            raise ValueError("a time budget is given with a proxy, and only then")
        if self.time_budget is not None:
            check_measure(self.time_budget, Dimension.TIME, "time budget")
        if self.resources.accelerators != self.target.plan.world_size:
            raise ValueError(
                f"the job holds {self.resources.accelerators} accelerators, but its plan "
                f"uses {self.target.plan.world_size}"
            )
        cluster = self.target.cluster
        if self.resources.nodes > cluster.node_count or (
            self.resources.accelerators_per_node > cluster.node.accelerators_per_node
        ):
            raise ValueError("the job asks for more than its cluster has")

    def _check_marks(self) -> None:
        _check_marked(self.origins, self.marked_fields, self.proxy_plan)
        if self.request.target.preset is None and Origin.PRESET in self.origins.values():
            raise ValueError("a value is marked preset, but the request names no preset")

    def _kept(self, path: str, given: object, resolved: object) -> None:
        _check_kept(self.origins, path, given, resolved)

    def _check_user_values(self) -> None:
        t, p = self.request.target, self.request.proxy
        given = {
            "target.model": t.model,
            "target.cluster": t.cluster,
            "target.plan": t.plan,
            "target.training_tokens": _either(t.training_tokens, t.tokens_per_parameter),
            "resources.nodes": t.nodes,
            "resources.accelerators_per_node": t.accelerators_per_node,
            "resources.time_limit": t.time_limit,
            "fidelity": self.request.fidelity,
            "proxy.model": p.model,
            "proxy.plan": p.plan,
            "proxy.dataset": p.dataset,
            "proxy.tokenizer": p.tokenizer,
            "proxy.hyperparameters": p.hyperparameters,
            "proxy.seed": self.request.seed,
            "proxy.steps": _either(p.training_tokens, p.tokens_per_parameter),
            "time_budget": p.time_budget,
        }
        _check_user_marks(self.origins, given)
        self._check_kept_values()

    def _check_kept_values(self) -> None:
        t, p = self.request.target, self.request.proxy
        self._kept("target.model", t.model, self.target.model)
        self._kept("target.cluster", t.cluster, self.target.cluster)
        self._kept("target.plan", t.plan, self.target.plan)
        self._kept("target.training_tokens", t.training_tokens, self.target.training_tokens)
        self._kept("resources.nodes", t.nodes, self.resources.nodes)
        per_node = self.resources.accelerators_per_node
        self._kept("resources.accelerators_per_node", t.accelerators_per_node, per_node)
        self._kept("resources.time_limit", t.time_limit, self.resources.time_limit)
        self._kept("fidelity", self.request.fidelity, self.fidelity)
        if self.proxy is None:
            return
        self._kept("proxy.model", p.model, self.proxy.model)
        self._kept("proxy.plan", p.plan, self.proxy.plan)
        self._kept("proxy.dataset", p.dataset, self.proxy.dataset)
        self._kept("proxy.tokenizer", p.tokenizer, self.proxy.tokenizer)
        self._kept("proxy.hyperparameters", p.hyperparameters, self.proxy.hyperparameters)
        self._kept("proxy.seed", self.request.seed, self.proxy.seed)
        self._kept("time_budget", p.time_budget, self.time_budget)
        if p.training_tokens is not None:
            tokens = _tokens(p.training_tokens)
            step = self.proxy.plan.tokens_per_step
            if not (self.proxy.steps - 1) * step < tokens <= self.proxy.steps * step:
                raise ValueError(
                    f"the request sets {tokens:g} proxy tokens, but the proxy runs "
                    f"{self.proxy.steps} steps of {step}"
                )
            if self.origins["proxy.steps"] is not Origin.USER:
                raise ValueError("the request sets the proxy's tokens, so its steps are user")

    def _check_estimates(self) -> None:
        target_tokens = _tokens(self.target.training_tokens)
        steps = math.ceil(target_tokens / self.target.plan.tokens_per_step)
        if self.target_estimate.run.steps != steps:
            raise ValueError(
                f"the target estimate runs {self.target_estimate.run.steps} steps, but the "
                f"target's tokens take {steps}"
            )
        per_parameter = self.request.target.tokens_per_parameter
        if per_parameter is not None:
            if self.origins["target.training_tokens"] is not Origin.USER:
                raise ValueError("the request sets the target's ratio, so its tokens are user")
            ratio = target_tokens / self.target_estimate.parameters.magnitude
            if not math.isclose(ratio, per_parameter, rel_tol=RATIO_TOLERANCE):
                raise ValueError(
                    f"the request sets {per_parameter:g} target tokens per parameter, but "
                    f"the target trains on {ratio:g}"
                )
        if self.proxy is None or self.proxy_estimate is None or self.time_budget is None:
            return
        run = self.proxy_estimate.run
        if run.steps != self.proxy.steps:
            raise ValueError(
                f"the proxy estimate runs {run.steps} steps, the proxy job {self.proxy.steps}"
            )
        if _seconds(run.time) > _seconds(self.time_budget):
            raise ValueError("the proxy's predicted host time passes its time budget")
        per_parameter = self.request.proxy.tokens_per_parameter
        if per_parameter is not None:
            if self.origins["proxy.steps"] is not Origin.USER:
                raise ValueError("the request sets the proxy's ratio, so its steps are user")
            ratio = proxy_tokens(self.proxy) / self.proxy_estimate.parameters.magnitude
            if not math.isclose(ratio, per_parameter, rel_tol=RATIO_TOLERANCE):
                raise ValueError(
                    f"the request sets {per_parameter:g} proxy tokens per parameter, but "
                    f"the proxy trains on {ratio:g}"
                )


def _job_fields(job: type[Contract]) -> tuple[str, ...]:
    return tuple(sorted(_path("proxy", f) for f in job.model_fields if f not in ("kind", "run_id")))


def _check_checkpoint_job(
    origins: FrozenMap[Origin],
    plan: tuple[RuleApplication, ...],
    request: Contract,
    job: Contract,
) -> None:
    """The marks and kept values of an eval or serving job: every field of ``job`` but its
    kind and run ID is marked, and each the request sets, by the same name, is kept."""
    _check_marked(origins, _job_fields(type(job)), plan)
    given = {
        _path("proxy", f): getattr(request, f) for f in type(request).model_fields if f != "kind"
    }
    _check_user_marks(origins, given)
    for path, value in given.items():
        _check_kept(origins, path, value, getattr(job, path.removeprefix("proxy.")))


class ResolvedEvalJob(Contract):
    """An eval request completed: the ``EvalJob`` box 3 runs, each field marked (T12-D1).

    An eval runs for real on the host and has no target. ``origins`` marks each field of
    the job but its kind and run ID, as ``proxy.<field>``; ``proxy_plan`` lists the rules
    that set the derived ones (its model and tokenizer, from the checkpoint's run).
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    kind: Literal["eval"] = "eval"
    request: EvalJobRequest
    proxy: EvalJob
    origins: FrozenMap[Origin]
    proxy_plan: tuple[RuleApplication, ...] = ()

    def origin(self, *path: str) -> Origin:
        """The mark on the field at ``path``: ``origin("proxy", "model")``."""
        return self.origins[_path(*path)]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _check_checkpoint_job(self.origins, self.proxy_plan, self.request, self.proxy)
        return self


class ResolvedServingJob(Contract):
    """A serving request completed: the ``ServingJob`` box 3 runs, each field marked (T12-D1).

    As a resolved eval: no target, ``origins`` over the job's fields but its kind and run
    ID, and ``proxy_plan`` for the derived ones.
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    kind: Literal["serving"] = "serving"
    request: ServingJobRequest
    proxy: ServingJob
    origins: FrozenMap[Origin]
    proxy_plan: tuple[RuleApplication, ...] = ()

    def origin(self, *path: str) -> Origin:
        """The mark on the field at ``path``: ``origin("proxy", "model")``."""
        return self.origins[_path(*path)]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        _check_checkpoint_job(self.origins, self.proxy_plan, self.request, self.proxy)
        return self


ResolvedJob = Annotated[
    ResolvedTrainingJob | ResolvedEvalJob | ResolvedServingJob, Field(discriminator="kind")
]
"""Any resolved job, told apart by ``kind`` (T12-D1)."""


class Infeasible(Contract):
    """A request that cannot be completed: why, and the nearest one that can (T12-D6).

    ``nearest`` differs from ``request``; resolving it gives a ``ResolvedJob``.
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    request: JobRequest
    reason: NonBlank
    nearest: JobRequest

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.nearest == self.request:
            raise ValueError("the nearest feasible request is the infeasible one")
        if self.nearest.kind != self.request.kind:
            raise ValueError("the nearest feasible request is for another kind of job")
        return self


class Resolver(Protocol):
    """Completes requests (P2): box 4's resolver, and ``FakeResolver`` until it exists.

    ``resolve`` needs no running lab. ``run_id`` is the ID the caller minted for the
    proxy's run, a new one: it is the proxy job's, so never the run of the checkpoint an
    eval or serving job reads. Resolving the same request with the same ID
    gives the same result (NFR-1).
    """

    def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
        """``request``, completed, or why it cannot be."""
        ...
