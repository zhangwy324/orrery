"""A stand-in for box 3's runner, for box 4's tests before real execution exists (T11-D13).

``FakeRunner(lab)`` runs no model: each step's loss follows a seeded curve, the same for a
step whatever came before it, so a relaunched job measures what the first run did. Its
checkpoints are small JSON files in the lab directory, under the run's ID, holding the
job that saved them, so a relaunch or an eval finds and checks them as box 3's would. An
eval scores each task on the same curve at the checkpoint's step; an engine counts words
as tokens and caches prompts' common starts. It passes
``check_runner``.
"""

from typing import ClassVar, overload

from orrery.common.contracts.execution import (
    CheckpointRef,
    DataRecord,
    DatasetSource,
    EvalJob,
    EvalResult,
    FinishReason,
    RequestResult,
    ServingJob,
    ServingRequest,
    StepReport,
    TrainingJob,
)
from orrery.common.contracts.workload import HfModelId
from orrery.common.core import Contract, Derivation, FrozenMap, LabDir, Provenance, Rng, Unit, Value

FAKE_TOKENS_PER_S = 50_000.0
"""The throughput every fake step measures."""

_STATE_FILE = "fake-state.json"


class _FakeState(Contract):
    """What a fake checkpoint holds: itself, and the job that saved it."""

    __hash__: ClassVar[None]  # for pyright: the job holds a JSON payload (T21-D3)

    checkpoint: CheckpointRef
    job: TrainingJob


def _curve(seed: int, step: int, stream: str, formula: str) -> Value:
    noise = Rng(seed).stream(stream).random() * 2 - 1
    return Value(
        magnitude=(2.0 + 6.0 * max(step, 1) ** -0.3) * (1 + 0.02 * noise),
        unit=Unit.ONE,
        provenance=Provenance.MEASURED,
        derivation=Derivation(formula=formula, source="FakeRunner"),
    )


def _loss(seed: int, step: int) -> Value:
    return _curve(
        seed,
        step,
        f"fake-runner/loss/{step}",
        "fake: (2 + 6 * step^-0.3) * (1 + 0.02 * noise), noise seeded per step",
    )


def _unknown_licence(source: DatasetSource, tokenizer: HfModelId) -> DataRecord:
    # The fake reads no data, so it cannot know the licence: SPDX's NOASSERTION.
    return DataRecord(source=source, licence="NOASSERTION", tokenizer=tokenizer)


def _check_steps(n: int, done: int, total: int) -> None:
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:  # pyright: ignore[reportUnnecessaryIsInstance]
        raise ValueError(f"not a number of steps: {n!r}")
    if done + n > total:
        raise ValueError(f"{n} steps after {done} pass the job's {total}")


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
        return _unknown_licence(self._job.dataset, self._job.tokenizer)

    def _check_alive(self) -> None:
        if not self._alive:
            raise ValueError(f"the job of {self._job.run_id} was killed")

    def step(self, n: int) -> tuple[StepReport, ...]:
        self._check_alive()
        _check_steps(n, self._steps_done, self._job.steps)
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


class FakeEvalHandle:
    """An ``EvalHandle`` for a ``FakeRunner``'s eval."""

    def __init__(self, runner: "FakeRunner", job: EvalJob) -> None:
        self._runner = runner
        self._job = job
        self._steps_done = 0
        self._alive = True

    @property
    def job(self) -> EvalJob:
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

    def step(self, n: int) -> tuple[StepReport, ...]:
        if not self._alive:
            raise ValueError(f"the eval {self._job.run_id} was killed")
        _check_steps(n, self._steps_done, self._job.steps)
        first = self._steps_done + 1
        self._steps_done += n
        return tuple(StepReport(step=step) for step in range(first, first + n))

    def result(self) -> EvalResult:
        if self._steps_done < self._job.steps:
            raise ValueError(f"the eval {self._job.run_id} is not done")
        at = self._job.checkpoint.step
        return EvalResult(
            run_id=self._job.run_id,
            checkpoint=self._job.checkpoint,
            suite=self._job.suite,
            scores=FrozenMap(
                {
                    task: _curve(
                        self._job.seed,
                        at,
                        f"fake-runner/eval/{task}/{at}",
                        "fake: a loss, (2 + 6 * max(checkpoint step, 1)^-0.3) * (1 + 0.02 * noise),"
                        " noise seeded per task and step",
                    )
                    for task in self._job.tasks
                }
            ),
            data=tuple(
                _unknown_licence(source, self._job.tokenizer) for source in self._job.datasets
            ),
        )

    def kill(self) -> None:
        if self._alive:
            self._alive = False
            self._runner._finished(self)  # pyright: ignore[reportPrivateUsage]


FAKE_TTFT_BASE_S = 0.002
FAKE_PREFILL_S_PER_TOKEN = 0.0001
FAKE_TPOT_S = 0.004


def _seconds(magnitude: float, formula: str) -> Value:
    return Value(
        magnitude=magnitude,
        unit=Unit.S,
        provenance=Provenance.MEASURED,
        derivation=Derivation(formula=formula, source="FakeRunner"),
    )


def _common_start(a: list[str], b: list[str]) -> int:
    common = 0
    for mine, theirs in zip(a, b, strict=False):
        if mine != theirs:
            break
        common += 1
    return common


class FakeServingHandle:
    """A ``ServingHandle`` for a ``FakeRunner``'s engine.

    A token is a word of the prompt (a prompt of only whitespace is one token). A prompt's
    cached tokens are the words it starts with in common with an earlier prompt, never its
    last, as an engine computes the last prompt token again. Every completion runs to
    ``max_tokens``: the words ``w0``, ``w1``, ...
    """

    def __init__(self, runner: "FakeRunner", job: ServingJob) -> None:
        self._runner = runner
        self._job = job
        self._alive = True
        self._seen: list[list[str]] = []

    @property
    def job(self) -> ServingJob:
        return self._job

    @property
    def alive(self) -> bool:
        return self._alive

    def submit_request(self, request: ServingRequest) -> RequestResult:
        if not self._alive:
            raise ValueError(f"the engine of {self._job.run_id} was killed")
        words = request.prompt.split() or [request.prompt]
        if len(words) + request.max_tokens > self._job.max_model_len:
            raise ValueError(
                f"{len(words)} prompt tokens and {request.max_tokens} more pass the job's "
                f"max_model_len of {self._job.max_model_len}"
            )
        cached = max((_common_start(words, earlier) for earlier in self._seen), default=0)
        cached = min(cached, len(words) - 1)
        self._seen.append(words)
        out = request.max_tokens
        return RequestResult(
            text=" ".join(f"w{i}" for i in range(out)),
            finish_reason=FinishReason.LENGTH,
            prompt_tokens=len(words),
            cached_prompt_tokens=cached,
            output_tokens=out,
            ttft=_seconds(
                FAKE_TTFT_BASE_S + FAKE_PREFILL_S_PER_TOKEN * (len(words) - cached),
                "fake: 2 ms + 0.1 ms per uncached prompt token",
            ),
            tpot=_seconds(FAKE_TPOT_S, "fake: constant") if out >= 2 else None,
        )

    def kill(self) -> None:
        if self._alive:
            self._alive = False
            self._runner._finished(self)  # pyright: ignore[reportPrivateUsage]


type _FakeHandle = FakeTrainingHandle | FakeEvalHandle | FakeServingHandle


class FakeRunner:
    """A ``Runner`` whose jobs step instantly and checkpoint to small files in ``lab``."""

    def __init__(self, lab: LabDir) -> None:
        self.lab = lab
        self._live: dict[str, _FakeHandle] = {}

    def _free(self, job: TrainingJob | EvalJob | ServingJob) -> None:
        if job.run_id in self._live:
            raise ValueError(f"the run {job.run_id} is already running")

    def _start(self, job: TrainingJob, start: int) -> FakeTrainingHandle:
        self._free(job)
        handle = FakeTrainingHandle(self, job, start)
        self._live[job.run_id] = handle
        return handle

    def _finished(self, handle: _FakeHandle) -> None:
        if self._live.get(handle.job.run_id) is handle:
            del self._live[handle.job.run_id]

    def _saved(self, checkpoint: CheckpointRef) -> _FakeState:
        state = checkpoint.path(self.lab) / _STATE_FILE
        try:
            saved = _FakeState.model_validate_json(state.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(
                f"no checkpoint of {checkpoint.run_id} at step {checkpoint.step}"
            ) from error
        if saved.checkpoint != checkpoint:
            raise ValueError(f"the checkpoint at {state} is not {checkpoint}")
        return saved

    @overload
    def launch(self, job: TrainingJob) -> FakeTrainingHandle: ...
    @overload
    def launch(self, job: EvalJob) -> FakeEvalHandle: ...
    @overload
    def launch(self, job: ServingJob) -> FakeServingHandle: ...
    def launch(self, job: TrainingJob | EvalJob | ServingJob) -> _FakeHandle:
        if isinstance(job, TrainingJob):
            return self._start(job, 0)
        self._free(job)
        trained = self._saved(job.checkpoint).job
        if (trained.model, trained.tokenizer) != (job.model, job.tokenizer):
            raise ValueError(f"the checkpoint {job.checkpoint} is of another model or tokenizer")
        handle = (
            FakeEvalHandle(self, job) if isinstance(job, EvalJob) else FakeServingHandle(self, job)
        )
        self._live[job.run_id] = handle
        return handle

    def relaunch(self, job: TrainingJob, checkpoint: CheckpointRef) -> FakeTrainingHandle:
        if checkpoint.run_id != job.run_id:
            raise ValueError(f"the checkpoint is of {checkpoint.run_id}, not {job.run_id}")
        if self._saved(checkpoint).job != job:
            raise ValueError(f"the checkpoint at step {checkpoint.step} was saved by another job")
        return self._start(job, checkpoint.step)
