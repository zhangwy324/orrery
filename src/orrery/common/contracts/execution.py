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

Every refusal by a handle or a runner is a ``ValueError`` that changes nothing.
"""

from enum import StrEnum
from pathlib import Path
from typing import ClassVar, Literal, Protocol, Self

from pydantic import Field, field_validator, model_validator

from orrery.common.contracts.workload import HfDatasetId, HfModelId, ModelSpec, ParallelPlan
from orrery.common.core import Contract, FrozenMap, LabDir, NonBlank, Provenance, RunId, Value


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


RealJob = TrainingJob
"""The proxy side of a resolved job (T11-D1); eval and serving jobs join it by ``kind``."""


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
        for key, value in values.items():
            if not key.strip():
                raise ValueError(f"a step report key is blank: {key!r}")
            if value.provenance is not Provenance.MEASURED:
                raise ValueError(f"{key!r} is {value.provenance.name.title()}, not Measured")
        return values


class TrainingHandle(Protocol):
    """A running training job, as ``Runner.launch`` or ``Runner.relaunch`` returns it.

    It is alive until ``kill``; then every ``step`` and ``save`` is refused. A job run to its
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
        """True until ``kill``, a job run to its end included."""
        ...

    @property
    def data_record(self) -> DataRecord:
        """The record of the data the job trains on (FR-DP-1)."""
        ...

    def step(self, n: int) -> tuple[StepReport, ...]:
        """Run the next ``n`` steps and return their reports, one per step, in order.

        ``n`` is an ``int`` of at least 1 that does not pass the job's ``steps``. Blocks
        until the steps are done (T11-D4). Every report holds the step's ``train/loss``.
        """
        ...

    def save(self) -> CheckpointRef:
        """Save a checkpoint at ``steps_done``, blocking until it is written, and return it.

        Saving twice at one step gives one checkpoint.
        """
        ...

    def kill(self) -> None:
        """Stop the job at once, losing work since its last checkpoint; again does nothing."""
        ...


class Runner(Protocol):
    """Starts real jobs: box 3 provides it, ``FakeRunner`` is the fake. Checked by ``check_runner``.

    A runner works in one lab directory. At most one live handle runs a run ID at a time;
    jobs of different run IDs may run at once.
    """

    def launch(self, job: TrainingJob) -> TrainingHandle:
        """Start ``job`` from its first step. Refused while a live handle runs its run ID."""
        ...

    def relaunch(self, job: TrainingJob, checkpoint: CheckpointRef) -> TrainingHandle:
        """Start ``job`` again from ``checkpoint``, at its step (FR-RL-2, T11-D7).

        ``job`` must be the job that saved the checkpoint: a changed job is a new run.
        Refused for a checkpoint of another run, one not saved in the lab directory, one
        saved by another job, or while a live handle runs the job's run ID.
        """
        ...
