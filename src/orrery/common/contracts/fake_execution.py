"""A stand-in for box 3's runner, for box 4's tests before real execution exists (T11-D13).

``FakeRunner(lab)`` runs no model: each step's loss follows a seeded curve, the same for a
step whatever came before it, so a relaunched job measures what the first run did. Its
checkpoints are small JSON files in the lab directory, under the run's ID, holding the
job that saved them, so a relaunch finds and checks them as box 3's would.
It passes ``check_runner``.
"""

from typing import ClassVar

from orrery.common.contracts.execution import (
    CheckpointRef,
    DataRecord,
    StepReport,
    TrainingJob,
)
from orrery.common.core import Contract, Derivation, FrozenMap, LabDir, Provenance, Rng, Unit, Value

FAKE_TOKENS_PER_S = 50_000.0
"""The throughput every fake step measures."""

_STATE_FILE = "fake-state.json"


class _FakeState(Contract):
    """What a fake checkpoint holds: itself, and the job that saved it."""

    __hash__: ClassVar[None]  # for pyright: the job holds a JSON payload (T21-D3)

    checkpoint: CheckpointRef
    job: TrainingJob


def _loss(seed: int, step: int) -> Value:
    noise = Rng(seed).stream(f"fake-runner/loss/{step}").random() * 2 - 1
    return Value(
        magnitude=(2.0 + 6.0 * step**-0.3) * (1 + 0.02 * noise),
        unit=Unit.ONE,
        provenance=Provenance.MEASURED,
        derivation=Derivation(
            formula="fake: (2 + 6 * step^-0.3) * (1 + 0.02 * noise), noise seeded per step",
            source="FakeRunner",
        ),
    )


_THROUGHPUT = Value(
    magnitude=FAKE_TOKENS_PER_S,
    unit=Unit.TOKENS_PER_S,
    provenance=Provenance.MEASURED,
    derivation=Derivation(formula="fake: constant", source="FakeRunner"),
)


class FakeTrainingHandle:
    """A ``TrainingHandle`` for a ``FakeRunner``'s job, from ``start`` steps done."""

    def __init__(self, runner: "FakeRunner", job: TrainingJob, start: int) -> None:
        self._runner = runner
        self._job = job
        self._steps_done = start
        self._alive = True

    @property
    def job(self) -> TrainingJob:
        return self._job

    @property
    def steps_done(self) -> int:
        return self._steps_done

    @property
    def progress(self) -> float:
        return self._steps_done / self._job.steps

    @property
    def alive(self) -> bool:
        return self._alive

    @property
    def data_record(self) -> DataRecord:
        # The fake reads no data, so it cannot know the licence: SPDX's NOASSERTION.
        return DataRecord(
            source=self._job.dataset, licence="NOASSERTION", tokenizer=self._job.tokenizer
        )

    def _check_alive(self) -> None:
        if not self._alive:
            raise ValueError(f"the job of {self._job.run_id} was killed")

    def step(self, n: int) -> tuple[StepReport, ...]:
        self._check_alive()
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"not a number of steps: {n!r}")
        if self._steps_done + n > self._job.steps:
            raise ValueError(f"{n} steps after {self._steps_done} pass the job's {self._job.steps}")
        first = self._steps_done + 1
        reports = tuple(
            StepReport(
                step=step,
                values=FrozenMap(
                    {"train/loss": _loss(self._job.seed, step), "train/tokens_per_s": _THROUGHPUT}
                ),
            )
            for step in range(first, first + n)
        )
        self._steps_done += n
        return reports

    def save(self) -> CheckpointRef:
        self._check_alive()
        ref = CheckpointRef(run_id=self._job.run_id, step=self._steps_done)
        folder = ref.path(self._runner.lab)
        folder.mkdir(parents=True, exist_ok=True)
        state = _FakeState(checkpoint=ref, job=self._job)
        (folder / _STATE_FILE).write_text(state.model_dump_json(), encoding="utf-8")
        return ref

    def kill(self) -> None:
        if self._alive:
            self._alive = False
            self._runner._finished(self)  # pyright: ignore[reportPrivateUsage]


class FakeRunner:
    """A ``Runner`` whose jobs step instantly and checkpoint to small files in ``lab``."""

    def __init__(self, lab: LabDir) -> None:
        self.lab = lab
        self._live: dict[str, FakeTrainingHandle] = {}

    def _start(self, job: TrainingJob, start: int) -> FakeTrainingHandle:
        if job.run_id in self._live:
            raise ValueError(f"the run {job.run_id} is already running")
        handle = FakeTrainingHandle(self, job, start)
        self._live[job.run_id] = handle
        return handle

    def _finished(self, handle: FakeTrainingHandle) -> None:
        if self._live.get(handle.job.run_id) is handle:
            del self._live[handle.job.run_id]

    def launch(self, job: TrainingJob) -> FakeTrainingHandle:
        return self._start(job, 0)

    def relaunch(self, job: TrainingJob, checkpoint: CheckpointRef) -> FakeTrainingHandle:
        if checkpoint.run_id != job.run_id:
            raise ValueError(f"the checkpoint is of {checkpoint.run_id}, not {job.run_id}")
        state = checkpoint.path(self.lab) / _STATE_FILE
        try:
            saved = _FakeState.model_validate_json(state.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"no checkpoint of {job.run_id} at step {checkpoint.step}") from error
        if saved.checkpoint != checkpoint:
            raise ValueError(f"the checkpoint at {state} is not {checkpoint}")
        if saved.job != job:
            raise ValueError(f"the checkpoint at step {checkpoint.step} was saved by another job")
        return self._start(job, checkpoint.step)
