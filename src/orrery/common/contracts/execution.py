"""Real execution: the jobs box 4 hands box 3, and the handles it drives them through.

Box 4 sends box 3 a ``RealJob``, the proxy side of a resolved job, and gets a handle back
from a ``Runner`` (T11-D9). Box 4 drives the job: ``handle.step(n)`` runs ``n`` optimizer
steps and blocks until they are done, so what the lab sees never depends on how fast the
host is (T11-D4, NFR-1). Progress is counted in whole steps (T11-D3). Each step reports
its Measured Values under W&B-style keys (``train/loss``); box 4 stamps their virtual time
and logs them (T10-D5, T11-D5). Checkpoints are saved when box 4 asks (``save``), under
the run's ID in the lab directory (T11-D6); ``kill`` is abrupt, and ``relaunch`` resumes
from a checkpoint (T11-D7). After a relaunch box 4 logs only steps past the latest it
logged, so a tracked run keeps one curve (T11-D8).

An ``EvalJob`` evaluates a saved checkpoint the same way, batch by batch, and its handle
gives an ``EvalResult`` once done (T11-D10, GAP-2). A ``ServingJob`` runs the real engine
on a checkpoint; box 4 sends it requests one at a time and gets Measured timings back.

Every refusal by a handle or a runner is a ``ValueError`` that changes nothing. A job
failing on its own, out of memory or crashed, is a ``RealJobFailed`` from the handle's
working call; the handle is then dead and its run ID free, so box 4 relaunches it from
its last checkpoint (FR-RL-2, T47-D1 to T47-D3).
"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, ClassVar, Literal, Protocol, Self, overload

from pydantic import Field, JsonValue, field_validator, model_validator

from orrery.common.contracts.workload import (
    HfDatasetId,
    HfModelId,
    HuggingFaceModel,
    ModelSpec,
    ParallelPlan,
    ServingLayout,
    max_context,
)
from orrery.common.core import (
    Contract,
    Dimension,
    FrozenMap,
    LabDir,
    NonBlank,
    Provenance,
    RunId,
    Value,
)


class DatasetSource(Contract):
    """Where a job's data comes from: a Hub dataset, its subset, split and revision.

    ``subset`` is the Hub's config name (FineWeb-Edu's ``sample-10BT``); ``revision`` a
    branch, tag or commit, or None for the default branch.
    """

    dataset: HfDatasetId
    subset: NonBlank | None = None
    split: NonBlank
    revision: NonBlank | None = None


class DataRecord(Contract):
    """What a run's data was (FR-DP-1, GAP-3): its source, licence, filters and tokenizer.

    ``licence`` is an SPDX-style identifier (``ODC-By-1.0``) as the source states it;
    ``filters`` names each filter applied, in order: none for data used as published.
    Box 3 produces it; box 5 keeps it in a model version's lineage (T11-D12).
    """

    source: DatasetSource
    licence: NonBlank
    filters: tuple[NonBlank, ...] = ()
    tokenizer: HfModelId


class LrSchedule(StrEnum):
    """How the learning rate decays after warmup: held, linearly to 0, or by a cosine to 0."""

    CONSTANT = "constant"
    LINEAR = "linear"
    COSINE = "cosine"


class Hyperparameters(Contract):
    """The optimizer settings of a training job: AdamW's peak rate, warmup, decay and schedule.

    The rate warms up linearly over ``warmup_steps``, at most the job's steps, then follows
    ``schedule``. Finite, with a positive peak rate and a non-negative weight decay.
    """

    learning_rate: float = Field(gt=0, allow_inf_nan=False)
    warmup_steps: int = Field(default=0, ge=0)
    schedule: LrSchedule = LrSchedule.COSINE
    weight_decay: float = Field(default=0.0, ge=0, allow_inf_nan=False)


class TrainingJob(Contract):
    """A proxy training run, as box 4 resolved it: everything box 3 needs, nothing to choose.

    ``plan`` sizes the host's one device: world size 1, its micro and global batch giving the
    gradient accumulation, its sequence length, precision and recomputation. The job runs
    ``steps`` optimizer steps on ``dataset``, tokenized by ``tokenizer``, from ``seed``
    (T11-D2). Box 3 makes no sizing choice (T1-D7).
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    kind: Literal["training"] = "training"
    run_id: RunId
    model: ModelSpec
    plan: ParallelPlan
    dataset: DatasetSource
    tokenizer: HfModelId
    steps: int = Field(ge=1)
    seed: int
    hyperparameters: Hyperparameters

    @model_validator(mode="after")
    def _fits(self) -> Self:
        if self.plan.world_size != 1:
            raise ValueError(f"a real job runs on one device, not {self.plan.world_size}")
        if self.hyperparameters.warmup_steps > self.steps:
            raise ValueError(
                f"warmup of {self.hyperparameters.warmup_steps} steps is longer than the job's "
                f"{self.steps}"
            )
        return self


class CheckpointRef(Contract):
    """A saved checkpoint: the run it belongs to and the steps done when it was saved.

    Its files are in ``path(lab)``, ``<lab>/runs/<run_id>/checkpoints/step-<step>/``
    (T1-D17, T11-D6). Step 0 is a checkpoint saved before any step.
    """

    run_id: RunId
    step: int = Field(ge=0)

    def path(self, lab: LabDir) -> Path:
        """The checkpoint's folder in ``lab``."""
        return lab.run(self.run_id).checkpoints / f"step-{self.step}"


class EvalJob(Contract):
    """An eval of a saved checkpoint (FR-EV-1): its own run, the weights, the suite and tasks.

    ``run_id`` is the eval's own run, which its outputs go under; ``checkpoint`` is a training
    run's, so of another run. ``model`` and ``tokenizer`` are those the checkpoint was trained
    with. ``plan`` sizes the host's one device as a training job's does (T1-D7): each step is
    one batch of its global batch size, at its sequence length and precision. The eval runs
    ``steps`` batches over its ``tasks``, named once each, reading ``datasets``, each once (none for
    tasks that generate their own data), from ``seed``; gates compare its result with their
    thresholds (FR-MR-3, T11-D10).
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    kind: Literal["eval"] = "eval"
    run_id: RunId
    model: ModelSpec
    tokenizer: HfModelId
    checkpoint: CheckpointRef
    plan: ParallelPlan
    suite: NonBlank
    tasks: tuple[NonBlank, ...] = Field(min_length=1)
    datasets: tuple[DatasetSource, ...] = ()
    steps: int = Field(ge=1)
    seed: int

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.plan.world_size != 1:
            raise ValueError(f"a real job runs on one device, not {self.plan.world_size}")
        if self.checkpoint.run_id == self.run_id:
            raise ValueError(f"an eval run {self.run_id} evaluates another run's checkpoint")
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError(f"the eval names a task twice: {self.tasks}")
        if len(set(self.datasets)) != len(self.datasets):
            raise ValueError("the eval names a dataset twice")
        return self


class ServingJob(Contract):
    """A proxy serving a saved checkpoint through the real engine (FR-SV-1, T11-D11).

    ``run_id`` is the serving run's own; ``checkpoint`` another run's, with the ``model`` and
    ``tokenizer`` it was trained with. ``layout`` is a one-device ``ServingLayout``, its
    precisions the weights' and KV cache's (FR-SV-4); ``max_model_len`` (prompt and output
    tokens of one request) and ``max_num_seqs`` (sequences batched at once) are vLLM's
    engine limits, set by box 4 as box 3 makes no sizing choice (T1-D7); ``max_model_len``
    is at most the model's context where the model states one (as ``Preset`` reads it:
    a Hugging Face config's ``max_position_embeddings``, or a factory config's value under
    its context knob), as vLLM refuses a longer one. That reads less than vLLM does, so for
    a Hugging Face config it refuses only what vLLM would by default: a config whose
    ``rope_scaling`` or ``rope_parameters`` names a rope type other than ``default``, which
    vLLM stretches the context by, is not capped (T52-D3). Requests come one at a time for
    now (T11-D11), so ``max_num_seqs`` matters once they come concurrently.
    ``seed`` seeds sampling for requests that give none.
    """

    __hash__: ClassVar[None]  # for pyright: a model's config is a JSON payload (T21-D3)

    kind: Literal["serving"] = "serving"
    run_id: RunId
    model: ModelSpec
    tokenizer: HfModelId
    checkpoint: CheckpointRef
    layout: ServingLayout
    max_model_len: int = Field(ge=1)
    max_num_seqs: int = Field(ge=1)
    seed: int

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.layout.accelerators != 1:
            raise ValueError(f"a real job runs on one device, not {self.layout.accelerators}")
        if self.checkpoint.run_id == self.run_id:
            raise ValueError(f"a serving run {self.run_id} serves another run's checkpoint")
        context = _serving_context(self.model)
        if context is not None and self.max_model_len > context:
            raise ValueError(
                f"max_model_len {self.max_model_len} exceeds the model's context of {context}"
            )
        return self


def _serving_context(model: ModelSpec) -> int | None:
    """The model's context as vLLM would at least allow it, or None for no cap."""
    if isinstance(model, HuggingFaceModel) and isinstance(model.config, dict):
        for key in ("rope_scaling", "rope_parameters"):
            if _scales_rope(model.config.get(key)):
                return None
    return max_context(model)


def _scales_rope(rope: JsonValue) -> bool:
    """Whether rope settings may stretch the context: anything but none or the default type.

    Transformers v5 writes ``rope_parameters`` with ``rope_type`` ``default`` on every
    unscaled model, which stretches nothing.
    """
    if rope is None:
        return False
    if isinstance(rope, dict):
        kind = rope.get("rope_type", rope.get("type"))
        return kind != "default"
    return True


RealJob = Annotated[TrainingJob | EvalJob | ServingJob, Field(discriminator="kind")]
"""The proxy side of a resolved job (T11-D1), told apart by ``kind``."""


class ServingRequest(Contract):
    """One completion request: a text prompt and OpenAI-style sampling (T11-D11).

    ``prompt`` is text, not empty (whitespace is text); ``max_tokens`` at least 1;
    ``temperature`` finite and at least 0 (0 is greedy), default 1 as OpenAI's; ``seed``
    None to use the job's.
    """

    prompt: str = Field(min_length=1)
    max_tokens: int = Field(ge=1)
    temperature: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    seed: int | None = None


class FinishReason(StrEnum):
    """Why a completion ended, as OpenAI names it: a stop token, or ``max_tokens`` reached."""

    STOP = "stop"
    LENGTH = "length"


class RequestResult(Contract):
    """What the engine returned for one request, at proxy scale (§7.1 step 5, T11-D11).

    ``text`` is the completion; token counts are by the job's tokenizer, and the cached
    prompt tokens are those read from the prefix cache (at most the prompt's). As in vLLM
    and the OpenAI API, a stop token counts as an output token, so a completion has at
    least one, and ``stop`` may come at ``max_tokens``; ``length`` comes only there. ``ttft``
    (time to first token) and ``tpot`` (mean time per output token after the first) are
    Measured positive times on the host; ``tpot`` is None when fewer than 2 tokens came out.
    """

    text: str
    finish_reason: FinishReason
    prompt_tokens: int = Field(ge=1)
    cached_prompt_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=1)
    ttft: Value
    tpot: Value | None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.cached_prompt_tokens > self.prompt_tokens:
            raise ValueError(
                f"{self.cached_prompt_tokens} cached tokens of a {self.prompt_tokens}-token prompt"
            )
        if (self.tpot is None) != (self.output_tokens < 2):
            raise ValueError(
                f"tpot is given only for 2 or more output tokens, not {self.output_tokens}"
            )
        for name, value in (("ttft", self.ttft), ("tpot", self.tpot)):
            if value is None:
                continue
            if value.provenance is not Provenance.MEASURED:
                raise ValueError(f"{name} is {value.provenance.name.title()}, not Measured")
            if value.unit.dimension is not Dimension.TIME:
                raise ValueError(f"{name} is in {value.unit.value}, not a time")
            if value.magnitude <= 0:
                raise ValueError(f"{name} is {value.magnitude} {value.unit.value}, not positive")
        return self


class JobFailure(StrEnum):
    """Why a real job failed on its own: out of memory box 3 could not degrade away (NFR-2),
    or a crash of its worker.
    """

    OOM = "oom"
    CRASH = "crash"


class RealJobFailed(Exception):
    """A real job failed on its own (T47-D1): its ``reason`` and box 3's ``detail``.

    Not a ``ValueError``: a refusal changes nothing, while this ends the job. A handle's
    working call raises it (training ``step`` and ``save``, eval ``step``, serving
    ``submit_request``), only for a call the contract takes; a kill never does (T47-D2).
    Until that call raises, the handle is alive and holds its run ID, even if its worker
    has already died; then it is dead as if killed, and its runner has freed the run ID.
    The steps done are as before the call, whose reports are lost, and a save that failed
    has left no checkpoint folder it had not saved before, so a checkpoint is written
    whole or not at all (T47-D3).
    """

    def __init__(self, reason: JobFailure, detail: str) -> None:
        reason = JobFailure(reason)  # a reason box 3 read from its worker, parsed once
        super().__init__(reason, detail)  # both in args, so it pickles across processes
        self.reason = reason
        self.detail = detail

    def __str__(self) -> str:
        return f"the job failed ({self.reason.value}): {self.detail}"


def _measured_values(values: FrozenMap[Value], what: str) -> FrozenMap[Value]:
    for key, value in values.items():
        if not key.strip():
            raise ValueError(f"{what} key is blank: {key!r}")
        if value.provenance is not Provenance.MEASURED:
            raise ValueError(f"{key!r} is {value.provenance.name.title()}, not Measured")
    return values


class StepReport(Contract):
    """What one optimizer step measured: its number, from 1, and its Values by key.

    Keys are free-form, W&B style (``train/loss``), as box 4 logs them (T11-D5); every Value
    is Measured, at proxy scale. A step may measure nothing.
    """

    step: int = Field(ge=1)
    values: FrozenMap[Value] = Field(default_factory=FrozenMap, json_schema_extra={"default": {}})

    @field_validator("values")
    @classmethod
    def _measured(cls, values: FrozenMap[Value]) -> FrozenMap[Value]:
        return _measured_values(values, "a step report")


class EvalResult(Contract):
    """An eval's scores (GAP-2): its run, the checkpoint evaluated, the suite, a score per task.

    ``data`` records each dataset the eval read, in its job's order (FR-DP-1). Every score is
    a Measured Value at proxy scale. Whether higher is better is the gate's to
    say, not the result's (T11-D10). Box 3 produces it; box 4's gates and box 5 read it.
    """

    run_id: RunId
    checkpoint: CheckpointRef
    suite: NonBlank
    scores: FrozenMap[Value]
    data: tuple[DataRecord, ...] = ()

    @field_validator("scores")
    @classmethod
    def _measured(cls, scores: FrozenMap[Value]) -> FrozenMap[Value]:
        if not scores:
            raise ValueError("an eval result has no scores")
        return _measured_values(scores, "a score")


class TrainingHandle(Protocol):
    """A running training job, as ``Runner.launch`` or ``Runner.relaunch`` returns it.

    It is alive until ``kill``, or until its job fails on its own and ``step`` or ``save``
    raises ``RealJobFailed``; then every ``step`` and ``save`` is refused. A job run to its
    end stays alive, holding its run ID, until box 4 kills it.
    """

    @property
    def job(self) -> TrainingJob:
        """The job the handle runs."""
        ...

    @property
    def steps_done(self) -> int:
        """Optimizer steps completed, from 0 up to the job's ``steps`` (T11-D3)."""
        ...

    @property
    def progress(self) -> float:
        """The fraction of the job done: ``steps_done / job.steps``."""
        ...

    @property
    def alive(self) -> bool:
        """True until ``kill`` or a failure, a job run to its end included."""
        ...

    @property
    def data_record(self) -> DataRecord:
        """The record of the data the job trains on (FR-DP-1)."""
        ...

    def step(self, n: int) -> tuple[StepReport, ...]:
        """Run the next ``n`` steps and return their reports, one per step, in order.

        ``n`` is an ``int`` of at least 1 that does not pass the job's ``steps``. Blocks
        until the steps are done (T11-D4). Every report holds the step's ``train/loss``.
        Raises ``RealJobFailed`` if the job fails on its own, ``steps_done`` left as it was.
        """
        ...

    def save(self) -> CheckpointRef:
        """Save a checkpoint at ``steps_done``, blocking until it is written, and return it.

        Saving twice at one step gives one checkpoint. Raises ``RealJobFailed`` if the job
        fails on its own, leaving no checkpoint it had not saved before.
        """
        ...

    def kill(self) -> None:
        """Stop the job at once, losing work since its last checkpoint; again, or once the
        job has failed, does nothing.
        """
        ...


class EvalHandle(Protocol):
    """A running eval, as ``Runner.launch`` returns it for an ``EvalJob`` (T11-D9, T11-D10).

    It steps over the eval's batches like a training job, saves nothing, and is not
    relaunched: an eval killed part way, or failed (``RealJobFailed`` from ``step``), is
    launched again. ``result`` is ready once every step is done, a killed eval's included.
    """

    @property
    def job(self) -> EvalJob:
        """The eval the handle runs."""
        ...

    @property
    def steps_done(self) -> int:
        """Batches completed, from 0 up to the job's ``steps``."""
        ...

    @property
    def progress(self) -> float:
        """The fraction of the eval done: ``steps_done / job.steps``."""
        ...

    @property
    def alive(self) -> bool:
        """True until ``kill`` or a failure, an eval run to its end included."""
        ...

    def step(self, n: int) -> tuple[StepReport, ...]:
        """Run the next ``n`` batches and return a report per batch, in order.

        ``n`` is an ``int`` of at least 1 that does not pass the job's ``steps``. Blocks
        until the batches are done; reports may hold no Values. Raises ``RealJobFailed``
        if the eval fails on its own, ``steps_done`` left as it was.
        """
        ...

    def result(self) -> EvalResult:
        """The eval's result: a score for each of the job's tasks, under the task's name, and a
        record of each of its datasets, in order, with the job's tokenizer.

        Refused until every step is done.
        """
        ...

    def kill(self) -> None:
        """Stop the eval at once; again, or once it has failed, does nothing."""
        ...


class ServingHandle(Protocol):
    """A running engine, as ``Runner.launch`` returns it for a ``ServingJob`` (T11-D9).

    It serves until killed or failed: it has no steps and no end, and is launched again.
    """

    @property
    def job(self) -> ServingJob:
        """The serving job the handle runs."""
        ...

    @property
    def alive(self) -> bool:
        """True until ``kill`` or a failure."""
        ...

    def submit_request(self, request: ServingRequest) -> RequestResult:
        """Serve ``request`` and return its result, blocking until it is done (T11-D11).

        Refused once killed or failed, and for a request whose prompt and ``max_tokens``
        together pass the job's ``max_model_len``, as vLLM's API refuses it. Requests served
        one after another share the prefix cache: a prompt repeated is read from it in part.
        Raises ``RealJobFailed`` if the engine fails on its own.
        """
        ...

    def kill(self) -> None:
        """Stop the engine at once; again, or once it has failed, does nothing."""
        ...


class Runner(Protocol):
    """Starts real jobs: box 3 provides it, ``FakeRunner`` is the fake. Checked by ``check_runner``.

    A runner works in one lab directory. At most one live handle runs a run ID at a time;
    jobs of different run IDs may run at once. A handle that raised ``RealJobFailed`` is no
    longer live. ``launch`` and ``relaunch`` never raise it: a job failing as it starts
    fails at its handle's first working call (T47-D2).
    """

    @overload
    def launch(self, job: TrainingJob) -> TrainingHandle: ...
    @overload
    def launch(self, job: EvalJob) -> EvalHandle: ...
    @overload
    def launch(self, job: ServingJob) -> ServingHandle: ...
    def launch(
        self, job: TrainingJob | EvalJob | ServingJob
    ) -> TrainingHandle | EvalHandle | ServingHandle:
        """Start ``job`` from its first step. Refused while a live handle runs its run ID.

        An eval or serving job is refused for a checkpoint not saved in the lab directory, or
        saved by a job of another model or tokenizer.
        """
        ...

    def relaunch(self, job: TrainingJob, checkpoint: CheckpointRef) -> TrainingHandle:
        """Start ``job`` again from ``checkpoint``, at its step (FR-RL-2, T11-D7).

        ``job`` must be the job that saved the checkpoint: a changed job is a new run.
        Refused for a checkpoint of another run, one not saved in the lab directory, one
        saved by another job, or while a live handle runs the job's run ID.
        """
        ...
