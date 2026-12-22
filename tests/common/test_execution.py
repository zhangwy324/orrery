import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from pydantic import JsonValue, TypeAdapter, ValidationError

from orrery.common import (
    CheckpointRef,
    DataRecord,
    DatasetSource,
    EvalJob,
    EvalResult,
    FakeEvalHandle,
    FakeRunner,
    FakeServingHandle,
    FakeTrainingHandle,
    FinishReason,
    FrozenMap,
    HfDatasetId,
    HfModelId,
    HuggingFaceModel,
    Hyperparameters,
    JobFailure,
    LabDir,
    LrSchedule,
    ParallelPlan,
    Provenance,
    RealJob,
    RealJobFailed,
    RequestResult,
    RunId,
    Runner,
    ServingJob,
    ServingLayout,
    ServingRequest,
    StepReport,
    TrainingHandle,
    TrainingJob,
    Unit,
    Value,
    check_round_trip,
    check_runner,
    fixtures,
    freeze_json,
)


def _job(**changes: Any) -> TrainingJob:
    return TrainingJob.model_validate({**dict(fixtures.tiny_dense_training_job()), **changes})


def _measured(magnitude: float) -> Value:
    return Value(magnitude=magnitude, unit=Unit.ONE, provenance=Provenance.MEASURED)


def _result(**changes: Any) -> EvalResult:
    fields = {
        "run_id": RunId("run-3"),
        "checkpoint": CheckpointRef(run_id=RunId("run-1"), step=10),
        "suite": "proxy-basics",
        "scores": FrozenMap({"heldout/loss": _measured(3.1)}),
    }
    return EvalResult.model_validate({**fields, **changes})


def _eval(**changes: Any) -> EvalJob:
    return EvalJob.model_validate({**dict(fixtures.tiny_dense_eval_job()), **changes})


def test_the_fake_runner_passes_conformance() -> None:
    check_runner(FakeRunner, FakeRunner.fail)


def test_the_fake_runner_satisfies_the_protocols(tmp_path: Path) -> None:
    runner: Runner = FakeRunner(LabDir(tmp_path))
    handle: TrainingHandle = runner.launch(fixtures.tiny_dense_training_job())
    assert handle.steps_done == 0


def test_execution_fixtures_round_trip() -> None:
    for contract in (
        fixtures.fineweb_edu_source(),
        fixtures.fineweb_edu_data_record(),
        fixtures.tiny_dense_training_job(),
        StepReport(step=1, values=FrozenMap({"train/loss": _measured(3.0)})),
        CheckpointRef(run_id=RunId("run-1"), step=0),
        fixtures.tiny_dense_eval_job(),
        fixtures.tiny_dense_eval_result(),
    ):
        check_round_trip(contract)


def test_a_real_job_is_told_apart_by_kind() -> None:
    real: TypeAdapter[TrainingJob | EvalJob | ServingJob] = TypeAdapter(RealJob)
    for job in (
        fixtures.tiny_dense_training_job(),
        fixtures.tiny_dense_eval_job(),
        fixtures.tiny_dense_serving_job(),
    ):
        assert real.validate_json(job.model_dump_json()) == job
    with pytest.raises(ValidationError):
        real.validate_json('{"kind": "data"}')


def test_a_training_job_runs_on_one_device() -> None:
    plan = ParallelPlan(
        micro_batch_size=8, global_batch_size=32, seq_length=512, data_parallel_size=2
    )
    with pytest.raises(ValidationError, match="one device, not 2"):
        _job(plan=plan)


def test_a_training_job_refuses_warmup_longer_than_its_steps() -> None:
    with pytest.raises(ValidationError, match="longer than the job's 10"):
        _job(hyperparameters=Hyperparameters(learning_rate=1e-3, warmup_steps=11))
    assert _job(hyperparameters=Hyperparameters(learning_rate=1e-3, warmup_steps=10)).steps == 10


@pytest.mark.parametrize("steps", [0, -1, True, 2.0, "10"])
def test_a_training_job_refuses_a_step_count_that_is_not_a_positive_int(steps: object) -> None:
    with pytest.raises(ValidationError):
        _job(steps=steps)


@pytest.mark.parametrize(
    "fields",
    [
        {"learning_rate": 0.0},
        {"learning_rate": float("inf")},
        {"learning_rate": float("nan")},
        {"learning_rate": 1e-3, "weight_decay": -0.1},
        {"learning_rate": 1e-3, "weight_decay": float("inf")},
        {"learning_rate": 1e-3, "warmup_steps": -1},
        {"learning_rate": 1e-3, "schedule": "cosine"},  # a member, not a string, in Python
        {"learning_rate": "1e-3"},
    ],
)
def test_hyperparameters_refuse_invalid_values(fields: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Hyperparameters.model_validate(fields)


def test_hyperparameters_take_an_int_rate_as_a_float() -> None:
    rate = Hyperparameters.model_validate({"learning_rate": 1}).learning_rate
    assert type(rate) is float and rate == 1.0


def test_hyperparameters_default_to_a_cosine_schedule_without_warmup_or_decay() -> None:
    params = Hyperparameters(learning_rate=1e-3)
    assert (params.schedule, params.warmup_steps, params.weight_decay) == (
        LrSchedule.COSINE,
        0,
        0.0,
    )


@pytest.mark.parametrize("dataset", ["", "a/b/c", "-x", "a--b", "a b"])
def test_a_dataset_id_follows_the_hubs_naming_rules(dataset: str) -> None:
    with pytest.raises(ValueError, match="dataset id"):
        HfDatasetId(dataset)


def test_a_dataset_source_refuses_blank_names() -> None:
    for blank in ({"split": " "}, {"subset": ""}, {"revision": "\t"}):
        with pytest.raises(ValidationError):
            DatasetSource.model_validate(
                {"dataset": "HuggingFaceFW/fineweb-edu", "split": "train", **blank}
            )


def test_a_data_record_needs_a_licence_and_names_its_filters_in_order() -> None:
    record = fixtures.fineweb_edu_data_record()
    assert record.licence == "ODC-By-1.0" and record.filters == ()
    filtered = DataRecord.model_validate(
        {**dict(record), "filters": ("language: en", "exact dedup")}
    )
    assert filtered.filters == ("language: en", "exact dedup")
    with pytest.raises(ValidationError):
        DataRecord.model_validate({**dict(record), "licence": " "})
    with pytest.raises(ValidationError):
        DataRecord.model_validate({**dict(record), "filters": ["x"]})  # a tuple in Python
    with pytest.raises(ValidationError):
        DataRecord.model_validate({**dict(record), "filters": ("x", " ")})


def test_a_step_report_holds_only_measured_values() -> None:
    modeled = Value(magnitude=1.0, unit=Unit.S, provenance=Provenance.MODELED)
    with pytest.raises(ValidationError, match="'perf/step_time' is Modeled, not Measured"):
        StepReport(step=1, values=FrozenMap({"perf/step_time": modeled}))
    with pytest.raises(ValidationError, match="blank"):
        StepReport(step=1, values=FrozenMap({" ": _measured(1.0)}))
    with pytest.raises(ValidationError):
        StepReport(step=0)
    assert StepReport(step=1).values == FrozenMap()


def test_a_checkpoint_lives_under_its_run_in_the_lab_directory(tmp_path: Path) -> None:
    lab = LabDir(tmp_path)
    ref = CheckpointRef(run_id=RunId("run-7"), step=40)
    assert ref.path(lab) == lab.run(RunId("run-7")).checkpoints / "step-40"
    with pytest.raises(ValidationError):
        CheckpointRef(run_id=RunId("run-7"), step=-1)
    with pytest.raises(ValidationError):
        CheckpointRef.model_validate({"run_id": "../x", "step": 1})


def test_a_killed_fake_job_relaunched_measures_what_it_did_before(tmp_path: Path) -> None:
    runner = FakeRunner(LabDir(tmp_path))
    job = fixtures.tiny_dense_training_job()
    first = runner.launch(job)
    first.step(2)
    checkpoint = first.save()
    before = first.step(3)
    first.kill()  # steps 3 to 5 are lost
    again = runner.relaunch(job, checkpoint)
    assert again.step(3) == before


def test_the_fake_loss_falls_and_depends_on_the_seed(tmp_path: Path) -> None:
    runner = FakeRunner(LabDir(tmp_path))
    reports = runner.launch(fixtures.tiny_dense_training_job()).step(10)
    losses = [r.values["train/loss"].magnitude for r in reports]
    assert losses[-1] < losses[0]
    other = FakeRunner(LabDir(tmp_path / "b")).launch(_job(seed=99)).step(10)
    assert [r.values["train/loss"].magnitude for r in other] != losses


def test_every_value_of_the_fake_runner_names_a_source_that_trains_nothing(tmp_path: Path) -> None:
    runner = FakeRunner(LabDir(tmp_path))
    training = runner.launch(_job())
    *_, report = training.step(10)
    training.save()
    evaluation = runner.launch(_eval())
    evaluation.step(evaluation.job.steps)
    engine = runner.launch(fixtures.tiny_dense_serving_job())
    request = engine.submit_request(ServingRequest(prompt="a b", max_tokens=2))
    assert request.tpot is not None

    values = (*report.values.values(), *evaluation.result().scores.values())
    for value in (*values, request.ttft, request.tpot):
        assert value.derivation is not None
        assert value.derivation.source == (
            "fake runner (orrery.common.FakeRunner), which trains nothing"
        )


def test_the_fake_refuses_a_checkpoint_file_of_another_step(tmp_path: Path) -> None:
    lab = LabDir(tmp_path)
    runner = FakeRunner(lab)
    job = fixtures.tiny_dense_training_job()
    handle = runner.launch(job)
    handle.step(2)
    saved = handle.save()
    handle.kill()
    moved = CheckpointRef(run_id=job.run_id, step=4)
    saved.path(lab).rename(moved.path(lab))
    with pytest.raises(ValueError, match="is not"):
        runner.relaunch(job, moved)


def test_the_fake_refuses_a_relaunch_of_a_changed_job(tmp_path: Path) -> None:
    runner = FakeRunner(LabDir(tmp_path))
    job = fixtures.tiny_dense_training_job()
    handle = runner.launch(job)
    handle.step(5)
    checkpoint = handle.save()
    handle.kill()
    with pytest.raises(ValueError, match="saved by another job"):
        runner.relaunch(_job(steps=5), checkpoint)
    assert runner.relaunch(job, checkpoint).steps_done == 5


def test_a_real_job_failure_is_no_refusal_and_keeps_its_reason_across_processes() -> None:
    error = RealJobFailed(JobFailure.OOM, "CUDA out of memory")
    assert not isinstance(error, ValueError)
    again = pickle.loads(pickle.dumps(error))
    assert again.reason is JobFailure.OOM
    assert again.detail == "CUDA out of memory"
    assert str(again) == "the job failed (oom): CUDA out of memory"


def test_a_real_job_failure_parses_the_reason_box_3_read_from_its_worker() -> None:
    assert RealJobFailed(JobFailure("oom"), "x").reason is JobFailure.OOM
    assert RealJobFailed("crash", "x").reason is JobFailure.CRASH  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match="'hang' is not a valid JobFailure"):
        RealJobFailed("hang", "x")  # pyright: ignore[reportArgumentType]


def test_conformance_catches_a_runner_whose_jobs_never_fail() -> None:
    with pytest.raises(AssertionError, match="does not fail a step of a job failing on its own"):
        check_runner(FakeRunner, lambda runner, run_id: None)


class _KeepsFailedRunIds(FakeRunner):
    """A runner that never frees a failed job's run ID for a relaunch."""

    def __init__(self, lab: LabDir) -> None:
        super().__init__(lab)
        self.failed: set[RunId] = set()

    def fail(self, run_id: RunId, reason: JobFailure = JobFailure.CRASH) -> None:
        super().fail(run_id, reason)
        self.failed.add(run_id)

    def relaunch(self, job: TrainingJob, checkpoint: CheckpointRef) -> FakeTrainingHandle:
        if job.run_id in self.failed:
            raise ValueError(f"the run {job.run_id} is already running")
        return super().relaunch(job, checkpoint)


def test_conformance_catches_a_runner_that_keeps_a_failed_jobs_run_id() -> None:
    with pytest.raises(AssertionError, match="refuses a relaunch once failed"):
        check_runner(_KeepsFailedRunIds, _KeepsFailedRunIds.fail)


def test_conformance_catches_a_runner_failing_a_call_it_should_refuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    step = FakeTrainingHandle.step

    def failing_on_zero(self: FakeTrainingHandle, n: int) -> tuple[StepReport, ...]:
        if n == 0:
            raise RealJobFailed(JobFailure.CRASH, "a step count of 0")
        return step(self, n)

    monkeypatch.setattr(FakeTrainingHandle, "step", failing_on_zero)
    with pytest.raises(AssertionError, match="fails 0 steps instead of refusing it"):
        check_runner(FakeRunner, FakeRunner.fail)


def test_a_fake_job_fails_for_the_reason_given_and_frees_its_run_id(tmp_path: Path) -> None:
    runner = FakeRunner(LabDir(tmp_path))
    job = fixtures.tiny_dense_training_job()
    handle = runner.launch(job)
    handle.step(2)
    runner.fail(job.run_id, JobFailure.OOM)
    with pytest.raises(RealJobFailed) as failed:
        handle.step(1)
    assert failed.value.reason is JobFailure.OOM
    assert (handle.alive, handle.steps_done) == (False, 2)
    with pytest.raises(ValueError, match="killed or failed"):
        handle.step(1)
    assert runner.launch(job).step(1)[0].step == 1


def test_a_fake_failure_belongs_to_the_handle_it_was_set_on(tmp_path: Path) -> None:
    runner = FakeRunner(LabDir(tmp_path))
    job = fixtures.tiny_dense_training_job()
    handle = runner.launch(job)
    runner.fail(job.run_id)
    handle.kill()
    with pytest.raises(ValueError, match="no live job runs run-1"):
        runner.fail(job.run_id)
    assert len(runner.launch(job).step(2)) == 2


def test_a_fake_engine_fails_as_a_crash_by_default(tmp_path: Path) -> None:
    runner = _serving_runner(tmp_path)
    job = fixtures.tiny_dense_serving_job()
    engine = runner.launch(job)
    runner.fail(job.run_id)
    with pytest.raises(RealJobFailed) as failed:
        engine.submit_request(fixtures.serving_request())
    assert failed.value.reason is JobFailure.CRASH
    assert not engine.alive


def test_an_eval_evaluates_another_runs_checkpoint() -> None:
    with pytest.raises(ValidationError, match="evaluates another run's checkpoint"):
        _eval(run_id=RunId("run-1"))


def test_an_eval_names_each_task_once_and_at_least_one() -> None:
    with pytest.raises(ValidationError, match="names a task twice"):
        _eval(tasks=("heldout/loss", "heldout/loss"))
    with pytest.raises(ValidationError, match="at least 1 item"):
        _eval(tasks=())
    with pytest.raises(ValidationError, match="only whitespace"):
        _eval(tasks=(" ",))


@pytest.mark.parametrize("steps", [0, True, 1.0])
def test_an_eval_refuses_a_step_count_that_is_not_a_positive_int(steps: object) -> None:
    with pytest.raises(ValidationError):
        _eval(steps=steps)


def test_an_eval_result_holds_measured_scores_and_at_least_one() -> None:
    modeled = Value(magnitude=1.0, unit=Unit.ONE, provenance=Provenance.MODELED)
    with pytest.raises(ValidationError, match="'x' is Modeled, not Measured"):
        _result(scores=FrozenMap({"x": modeled}))
    with pytest.raises(ValidationError, match="no scores"):
        _result(scores=FrozenMap())
    with pytest.raises(ValidationError, match="blank"):
        _result(scores=FrozenMap({"": _measured(1.0)}))
    with pytest.raises(ValidationError):
        _result(suite=" ")


def test_the_fake_eval_scores_depend_on_the_checkpoint_step(tmp_path: Path) -> None:
    runner = FakeRunner(LabDir(tmp_path))
    trained = runner.launch(fixtures.tiny_dense_training_job())
    early = trained.save()
    trained.step(10)
    end = trained.save()
    trained.kill()

    def scores(checkpoint: CheckpointRef) -> FrozenMap[Value]:
        handle = runner.launch(_eval(checkpoint=checkpoint))
        handle.step(4)
        handle.kill()
        return handle.result().scores

    first, last = scores(early), scores(end)
    assert first.keys() == last.keys() == {"heldout/loss", "synthetic/copy-loss"}
    assert last["heldout/loss"].magnitude < first["heldout/loss"].magnitude
    assert scores(end) == last


def test_an_eval_runs_on_one_device_and_records_its_datasets() -> None:
    plan = ParallelPlan(
        micro_batch_size=8, global_batch_size=32, seq_length=512, data_parallel_size=2
    )
    with pytest.raises(ValidationError, match="one device, not 2"):
        _eval(plan=plan)
    assert _eval(datasets=()).datasets == ()  # tasks generating their own data
    with pytest.raises(ValidationError, match="names a dataset twice"):
        _eval(datasets=(fixtures.wikitext_source(), fixtures.wikitext_source()))
    records = fixtures.tiny_dense_eval_result().data
    assert [r.source for r in records] == list(fixtures.tiny_dense_eval_job().datasets)


def test_the_fake_eval_records_each_dataset_in_order(tmp_path: Path) -> None:
    runner = FakeRunner(LabDir(tmp_path))
    trained = runner.launch(fixtures.tiny_dense_training_job())
    trained.step(10)
    trained.save()
    trained.kill()
    other = DatasetSource(dataset=HfDatasetId("openai/gsm8k"), subset="main", split="test")
    sources = (other, fixtures.fineweb_edu_source())
    handle = runner.launch(_eval(datasets=sources))
    handle.step(4)
    assert tuple(r.source for r in handle.result().data) == sources


def _serving(**changes: Any) -> ServingJob:
    return ServingJob.model_validate({**dict(fixtures.tiny_dense_serving_job()), **changes})


def _seconds(magnitude: float, provenance: Provenance = Provenance.MEASURED) -> Value:
    return Value(magnitude=magnitude, unit=Unit.MS, provenance=provenance)


def _request_result(**changes: Any) -> RequestResult:
    fields = {
        "text": "w0 w1",
        "finish_reason": FinishReason.LENGTH,
        "prompt_tokens": 10,
        "cached_prompt_tokens": 9,
        "output_tokens": 2,
        "ttft": _seconds(3.0),
        "tpot": _seconds(4.0),
    }
    return RequestResult.model_validate({**fields, **changes})


def test_serving_fixtures_round_trip() -> None:
    for contract in (
        fixtures.tiny_dense_serving_job(),
        fixtures.serving_request(),
        _request_result(),
    ):
        check_round_trip(contract)


def test_a_serving_job_runs_on_one_device_and_serves_another_runs_checkpoint() -> None:
    with pytest.raises(ValidationError, match="one device, not 2"):
        _serving(layout=ServingLayout(tensor_parallel_size=2))
    with pytest.raises(ValidationError, match="serves another run's checkpoint"):
        _serving(run_id=RunId("run-1"))
    for limits in ({"max_model_len": 0}, {"max_num_seqs": 0}, {"max_num_seqs": True}):
        with pytest.raises(ValidationError):
            _serving(**limits)


def test_a_serving_job_serves_no_longer_context_than_its_model_states() -> None:
    # The tiny dense model's config states a 1024-token context, as vLLM would read it.
    assert _serving(max_model_len=1024).max_model_len == 1024
    with pytest.raises(ValidationError, match="1025 exceeds the model's context of 1024"):
        _serving(max_model_len=1025)
    with pytest.raises(ValidationError, match="exceeds the model's context of 1024"):
        _serving(max_model_len=10**6)


def test_a_serving_job_on_a_model_stating_no_context_takes_any_length() -> None:
    by_id = HuggingFaceModel.model_validate_json('{"model_id": "meta-llama/Meta-Llama-3-70B"}')
    assert _serving(model=by_id, max_model_len=10**6).max_model_len == 10**6


def _rope_model(key: str, rope: JsonValue) -> HuggingFaceModel:
    return HuggingFaceModel(config=freeze_json({"max_position_embeddings": 1024, key: rope}))


@pytest.mark.parametrize("key", ["rope_scaling", "rope_parameters"])
def test_a_serving_job_on_a_model_with_rope_scaling_is_not_capped(key: str) -> None:
    # vLLM stretches a context by its rope scaling, which the cap does not read.
    model = _rope_model(key, {"rope_type": "yarn", "factor": 4.0})
    assert _serving(model=model, max_model_len=4096).max_model_len == 4096
    # A shape the cap cannot read lifts it, as only vLLM knows what it stretches.
    unread = _rope_model(key, "yarn")
    assert _serving(model=unread, max_model_len=4096).max_model_len == 4096


def test_a_serving_job_on_a_model_with_default_rope_is_capped() -> None:
    # Transformers v5 writes default rope parameters on unscaled models.
    model = _rope_model("rope_parameters", {"rope_type": "default", "rope_theta": 10000.0})
    with pytest.raises(ValidationError, match="exceeds the model's context of 1024"):
        _serving(model=model, max_model_len=4096)
    legacy = _rope_model("rope_scaling", {"type": "default"})
    with pytest.raises(ValidationError, match="exceeds the model's context of 1024"):
        _serving(model=legacy, max_model_len=4096)


def test_a_serving_request_refuses_invalid_sampling() -> None:
    for fields in (
        {"prompt": "", "max_tokens": 1},
        {"prompt": "x", "max_tokens": 0},
        {"prompt": "x", "max_tokens": 1, "temperature": -0.1},
        {"prompt": "x", "max_tokens": 1, "temperature": float("nan")},
        {"prompt": "x", "max_tokens": "1"},
    ):
        with pytest.raises(ValidationError):
            ServingRequest.model_validate(fields)
    request = ServingRequest(prompt=" ", max_tokens=1)  # whitespace is text
    assert (request.temperature, request.seed) == (1.0, None)


def test_a_request_result_keeps_its_counts_and_timings_consistent() -> None:
    with pytest.raises(ValidationError, match="11 cached tokens of a 10-token prompt"):
        _request_result(cached_prompt_tokens=11)
    with pytest.raises(ValidationError, match="tpot is given only for 2 or more"):
        _request_result(output_tokens=1)
    with pytest.raises(ValidationError, match="tpot is given only for 2 or more"):
        _request_result(tpot=None)
    assert _request_result(output_tokens=1, tpot=None, text="w0").tpot is None
    with pytest.raises(ValidationError, match="ttft is Modeled, not Measured"):
        _request_result(ttft=_seconds(3.0, Provenance.MODELED))
    with pytest.raises(ValidationError, match=r"ttft is 0\.0 ms, not positive"):
        _request_result(ttft=_seconds(0.0))
    with pytest.raises(ValidationError, match=r"tpot is -1\.0 ms, not positive"):
        _request_result(tpot=_seconds(-1.0))
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        _request_result(output_tokens=0, tpot=None, text="")  # a stop token counts
    stopped = _request_result(finish_reason=FinishReason.STOP)  # stop at max_tokens
    assert stopped.output_tokens == 2
    with pytest.raises(ValidationError, match="tpot is in tokens, not a time"):
        _request_result(tpot=Value(magnitude=1.0, unit=Unit.TOKENS, provenance=Provenance.MEASURED))


def _serving_runner(tmp_path: Path) -> FakeRunner:
    runner = FakeRunner(LabDir(tmp_path))
    trained = runner.launch(fixtures.tiny_dense_training_job())
    trained.step(10)
    trained.save()
    trained.kill()
    return runner


def test_the_fake_engine_caches_a_shared_prompt_start_but_never_the_last_token(
    tmp_path: Path,
) -> None:
    engine = _serving_runner(tmp_path).launch(fixtures.tiny_dense_serving_job())
    first = engine.submit_request(ServingRequest(prompt="a b c d", max_tokens=3))
    assert (first.prompt_tokens, first.cached_prompt_tokens) == (4, 0)
    shared = engine.submit_request(ServingRequest(prompt="a b x y z", max_tokens=3))
    assert shared.cached_prompt_tokens == 2
    same = engine.submit_request(ServingRequest(prompt="a b c d", max_tokens=3))
    assert same.cached_prompt_tokens == 3
    assert same.ttft.magnitude < first.ttft.magnitude
    assert (same.output_tokens, same.text, same.finish_reason) == (
        3,
        "w0 w1 w2",
        FinishReason.LENGTH,
    )


def test_the_fake_engine_refuses_a_request_past_max_model_len(tmp_path: Path) -> None:
    engine = _serving_runner(tmp_path).launch(_serving(max_model_len=6))
    assert engine.submit_request(ServingRequest(prompt="a b c", max_tokens=3)).output_tokens == 3
    with pytest.raises(ValueError, match="pass the job's max_model_len of 6"):
        engine.submit_request(ServingRequest(prompt="a b c", max_tokens=4))


# Runners that break one rule of the contract, each by patching one call of the fake, to
# show check_runner catches each on its own.


def _patch_property(
    monkeypatch: pytest.MonkeyPatch, cls: type, name: str, value: Callable[[Any, Any], object]
) -> None:
    """Make ``cls.name`` give ``value(handle, what the fake gives)``."""
    original = getattr(cls, name)
    assert isinstance(original, property) and original.fget is not None
    fget = original.fget
    monkeypatch.setattr(cls, name, property(lambda self: value(self, fget(self))))


def _patch_method(
    monkeypatch: pytest.MonkeyPatch,
    cls: type,
    name: str,
    wrap: Callable[[Callable[..., Any]], Callable[..., Any]],
) -> None:
    """Replace ``cls.name`` by ``wrap`` of the fake's."""
    monkeypatch.setattr(cls, name, wrap(getattr(cls, name)))


def _another_job_at_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    def job(handle: FakeTrainingHandle, job: TrainingJob) -> TrainingJob:
        return _job(seed=job.seed + 1) if handle.steps_done == 0 else job

    _patch_property(monkeypatch, FakeTrainingHandle, "job", job)


def _a_step_done_at_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_property(monkeypatch, FakeTrainingHandle, "steps_done", lambda _, done: done or 1)


def _progress_at_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_property(monkeypatch, FakeTrainingHandle, "progress", lambda _, p: p or 0.5)


def _a_data_record_of_another_split(monkeypatch: pytest.MonkeyPatch) -> None:
    def record(_: FakeTrainingHandle, record: DataRecord) -> DataRecord:
        other = record.source.model_copy(update={"split": "validation"})
        return record.model_copy(update={"source": other})

    _patch_property(monkeypatch, FakeTrainingHandle, "data_record", record)


def _a_checkpoint_saved_outside_its_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    labs: list[LabDir] = []

    def wrap_init(init: Callable[..., None]) -> Callable[..., None]:
        def remembered(runner: FakeRunner, lab: LabDir) -> None:
            labs.append(lab)
            init(runner, lab)

        return remembered

    def wrap(save: Callable[..., CheckpointRef]) -> Callable[..., CheckpointRef]:
        def saved(handle: FakeTrainingHandle) -> CheckpointRef:
            ref = save(handle)
            for path in ref.path(labs[-1]).iterdir():
                path.rename(path.parent.parent / f"{ref.step}-{path.name}")
            return ref

        return saved

    _patch_method(monkeypatch, FakeRunner, "__init__", wrap_init)
    _patch_method(monkeypatch, FakeTrainingHandle, "save", wrap)


def _reporting_lists(monkeypatch: pytest.MonkeyPatch, cls: type) -> None:
    """``cls.step`` reports its steps in a list, not a tuple."""

    def wrap(step: Callable[..., tuple[StepReport, ...]]) -> Callable[..., object]:
        def listed(handle: object, n: int) -> list[StepReport]:
            return list(step(handle, n))

        return listed

    _patch_method(monkeypatch, cls, "step", wrap)


def _steps_as_a_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _reporting_lists(monkeypatch, FakeTrainingHandle)


def _short_of_the_end_with_full_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    def done(handle: FakeTrainingHandle, done: int) -> int:
        return done - 1 if done == handle.job.steps else done

    _patch_property(monkeypatch, FakeTrainingHandle, "steps_done", done)


def _short_of_full_progress_at_the_end(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_property(monkeypatch, FakeTrainingHandle, "progress", lambda _, p: 0.99 if p == 1 else p)


def _relaunched_one_step_on(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrap(relaunch: Callable[..., FakeTrainingHandle]) -> Callable[..., FakeTrainingHandle]:
        def relaunched(
            runner: FakeRunner, job: TrainingJob, at: CheckpointRef
        ) -> FakeTrainingHandle:
            handle = relaunch(runner, job, at)
            handle.step(1)
            return handle

        return relaunched

    _patch_method(monkeypatch, FakeRunner, "relaunch", wrap)


def _relaunched_as_another_job(monkeypatch: pytest.MonkeyPatch) -> None:
    relaunched: list[FakeTrainingHandle] = []

    def wrap(relaunch: Callable[..., FakeTrainingHandle]) -> Callable[..., FakeTrainingHandle]:
        def marked(runner: FakeRunner, job: TrainingJob, at: CheckpointRef) -> FakeTrainingHandle:
            handle = relaunch(runner, job, at)
            relaunched.append(handle)
            return handle

        return marked

    _patch_method(monkeypatch, FakeRunner, "relaunch", wrap)

    def job(handle: FakeTrainingHandle, job: TrainingJob) -> TrainingJob:
        return _job(seed=job.seed + 1) if any(h is handle for h in relaunched) else job

    _patch_property(monkeypatch, FakeTrainingHandle, "job", job)


def _relaunched_after_a_failure_one_step_on(monkeypatch: pytest.MonkeyPatch) -> None:
    failed: set[RunId] = set()

    def wrap_fail(fail: Callable[..., None]) -> Callable[..., None]:
        def failing(runner: FakeRunner, run_id: RunId) -> None:
            failed.add(run_id)
            fail(runner, run_id)

        return failing

    def wrap(relaunch: Callable[..., FakeTrainingHandle]) -> Callable[..., FakeTrainingHandle]:
        def relaunched(
            runner: FakeRunner, job: TrainingJob, at: CheckpointRef
        ) -> FakeTrainingHandle:
            handle = relaunch(runner, job, at)
            if job.run_id in failed:
                handle.step(1)
            return handle

        return relaunched

    _patch_method(monkeypatch, FakeRunner, "fail", wrap_fail)
    _patch_method(monkeypatch, FakeRunner, "relaunch", wrap)


def _counting_the_failed_call(
    monkeypatch: pytest.MonkeyPatch, cls: type, name: str, counted: Callable[[tuple[int, ...]], int]
) -> None:
    """``cls.name`` counts ``counted(its arguments)`` more steps done once it fails on its own."""
    extra: list[tuple[object, int]] = []  # each handle that failed, and the steps it adds

    def wrap(call: Callable[..., Any]) -> Callable[..., Any]:
        def counting(handle: object, *args: int) -> object:
            try:
                return call(handle, *args)
            except RealJobFailed:
                extra.append((handle, counted(args)))
                raise

        return counting

    _patch_method(monkeypatch, cls, name, wrap)

    def done(handle: object, done: int) -> int:
        return done + sum(n for failed, n in extra if failed is handle)

    _patch_property(monkeypatch, cls, "steps_done", done)


def _a_failed_step_counts_its_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    _counting_the_failed_call(monkeypatch, FakeTrainingHandle, "step", lambda args: args[0])


def _a_failed_save_counts_a_step(monkeypatch: pytest.MonkeyPatch) -> None:
    _counting_the_failed_call(monkeypatch, FakeTrainingHandle, "save", lambda _: 1)


def _a_failed_eval_step_counts_its_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    _counting_the_failed_call(monkeypatch, FakeEvalHandle, "step", lambda args: args[0])


def _another_eval_at_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    def job(handle: FakeEvalHandle, job: EvalJob) -> EvalJob:
        return _eval(seed=job.seed + 1) if handle.steps_done == 0 else job

    _patch_property(monkeypatch, FakeEvalHandle, "job", job)


def _an_eval_batch_done_at_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_property(monkeypatch, FakeEvalHandle, "steps_done", lambda _, done: done or 1)


def _eval_progress_at_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_property(monkeypatch, FakeEvalHandle, "progress", lambda _, p: p or 0.5)


def _eval_steps_as_a_list(monkeypatch: pytest.MonkeyPatch) -> None:
    _reporting_lists(monkeypatch, FakeEvalHandle)


def _eval_steps_numbered_from_0(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrap(step: Callable[..., tuple[StepReport, ...]]) -> Callable[..., object]:
        def renumbered(handle: FakeEvalHandle, n: int) -> tuple[StepReport, ...]:
            return tuple(r.model_copy(update={"step": r.step - 1}) for r in step(handle, n))

        return renumbered

    _patch_method(monkeypatch, FakeEvalHandle, "step", wrap)


def _eval_data_of_another_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrap(result: Callable[..., EvalResult]) -> Callable[..., EvalResult]:
        def retokenized(handle: FakeEvalHandle) -> EvalResult:
            given = result(handle)
            data = tuple(r.model_copy(update={"tokenizer": HfModelId("gpt2")}) for r in given.data)
            return given.model_copy(update={"data": data})

        return retokenized

    _patch_method(monkeypatch, FakeEvalHandle, "result", wrap)


def _a_done_eval_alive_once_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrap(kill: Callable[..., None]) -> Callable[..., None]:
        def killed(handle: FakeEvalHandle) -> None:
            if handle.steps_done < handle.job.steps:
                kill(handle)

        return killed

    _patch_method(monkeypatch, FakeEvalHandle, "kill", wrap)


def _another_serving_job(monkeypatch: pytest.MonkeyPatch) -> None:
    def job(_: FakeServingHandle, job: ServingJob) -> ServingJob:
        return job.model_copy(update={"max_num_seqs": job.max_num_seqs + 1})

    _patch_property(monkeypatch, FakeServingHandle, "job", job)


def _a_cached_prompt_counted_again(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrap(submit: Callable[..., RequestResult]) -> Callable[..., RequestResult]:
        def counted(handle: FakeServingHandle, request: ServingRequest) -> RequestResult:
            result = submit(handle, request)
            cached = result.cached_prompt_tokens
            return result.model_copy(update={"prompt_tokens": result.prompt_tokens + cached})

        return counted

    _patch_method(monkeypatch, FakeServingHandle, "submit_request", wrap)


def _not_alive_at_launch(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_property(
        monkeypatch, FakeTrainingHandle, "alive", lambda h, alive: alive and h.steps_done > 0
    )


def _a_data_record_of_another_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    def record(_: FakeTrainingHandle, record: DataRecord) -> DataRecord:
        return record.model_copy(update={"tokenizer": HfModelId("gpt2")})

    _patch_property(monkeypatch, FakeTrainingHandle, "data_record", record)


def _not_alive_once_stepped_to_the_end(monkeypatch: pytest.MonkeyPatch) -> None:
    ended: list[FakeTrainingHandle] = []  # a handle relaunched at the end stays alive

    def wrap(step: Callable[..., tuple[StepReport, ...]]) -> Callable[..., object]:
        def stepped(handle: FakeTrainingHandle, n: int) -> tuple[StepReport, ...]:
            reports = step(handle, n)
            if handle.steps_done == handle.job.steps:
                ended.append(handle)
            return reports

        return stepped

    _patch_method(monkeypatch, FakeTrainingHandle, "step", wrap)

    def alive(handle: FakeTrainingHandle, alive: bool) -> bool:
        return alive and not any(h is handle for h in ended)

    _patch_property(monkeypatch, FakeTrainingHandle, "alive", alive)


def _relaunched_after_a_failure_not_alive_till_a_kill(monkeypatch: pytest.MonkeyPatch) -> None:
    """Not alive until the next kill, so a check after that kill does not see it."""
    failed: set[RunId] = set()
    relaunched: list[FakeTrainingHandle] = []

    def wrap_fail(fail: Callable[..., None]) -> Callable[..., None]:
        def failing(runner: FakeRunner, run_id: RunId) -> None:
            failed.add(run_id)
            fail(runner, run_id)

        return failing

    def wrap(relaunch: Callable[..., FakeTrainingHandle]) -> Callable[..., FakeTrainingHandle]:
        def marked(runner: FakeRunner, job: TrainingJob, at: CheckpointRef) -> FakeTrainingHandle:
            handle = relaunch(runner, job, at)
            if job.run_id in failed:
                relaunched.append(handle)
            return handle

        return marked

    def wrap_kill(kill: Callable[..., None]) -> Callable[..., None]:
        def killed(handle: FakeTrainingHandle) -> None:
            kill(handle)
            relaunched.clear()

        return killed

    _patch_method(monkeypatch, FakeRunner, "fail", wrap_fail)
    _patch_method(monkeypatch, FakeRunner, "relaunch", wrap)
    _patch_method(monkeypatch, FakeTrainingHandle, "kill", wrap_kill)

    def alive(handle: FakeTrainingHandle, alive: bool) -> bool:
        return alive and not any(h is handle for h in relaunched)

    _patch_property(monkeypatch, FakeTrainingHandle, "alive", alive)


def _a_done_eval_of_another_suite_once_killed(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrap(result: Callable[..., EvalResult]) -> Callable[..., EvalResult]:
        def resuited(handle: FakeEvalHandle) -> EvalResult:
            given = result(handle)
            return given if handle.alive else given.model_copy(update={"suite": "other"})

        return resuited

    _patch_method(monkeypatch, FakeEvalHandle, "result", wrap)


def _a_repeated_prompt_not_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    def wrap(submit: Callable[..., RequestResult]) -> Callable[..., RequestResult]:
        def uncached(handle: FakeServingHandle, request: ServingRequest) -> RequestResult:
            return submit(handle, request).model_copy(update={"cached_prompt_tokens": 0})

        return uncached

    _patch_method(monkeypatch, FakeServingHandle, "submit_request", wrap)


@pytest.mark.parametrize(
    ("breaks", "match"),
    [
        (_another_job_at_launch, "a launched job does not start at step 0"),
        (_a_step_done_at_launch, "a launched job does not start at step 0"),
        (_progress_at_launch, "a launched job does not start at step 0"),
        (_a_data_record_of_another_split, "not of the job's dataset and tokenizer"),
        (_a_checkpoint_saved_outside_its_folder, "not saved in its folder"),
        (_steps_as_a_list, "does not report 3 steps as a tuple"),
        (_short_of_the_end_with_full_progress, "a job run to its end is not done"),
        (_short_of_full_progress_at_the_end, "a job run to its end is not done"),
        (_relaunched_one_step_on, "does not resume at its checkpoint's step"),
        (_relaunched_as_another_job, "does not resume at its checkpoint's step"),
        (_relaunched_after_a_failure_one_step_on, "relaunched once failed does not resume"),
        (_a_failed_step_counts_its_steps, "counts steps of the call that failed"),
        (_a_failed_save_counts_a_step, "a job whose save failed is alive or counts other steps"),
        (_a_failed_eval_step_counts_its_batches, "counts batches of the call that failed"),
        (_another_eval_at_launch, "a launched eval does not start at step 0"),
        (_an_eval_batch_done_at_launch, "a launched eval does not start at step 0"),
        (_eval_progress_at_launch, "a launched eval does not start at step 0"),
        (_eval_steps_as_a_list, "does not report 4 eval steps as tuples"),
        (_eval_steps_numbered_from_0, "does not report eval step 1 as a StepReport"),
        (_eval_data_of_another_tokenizer, "datasets in order with the job's tokenizer"),
        (_a_done_eval_alive_once_killed, "a killed eval run to its end does not keep its result"),
        (_another_serving_job, "does not keep its job, alive"),
        (_a_cached_prompt_counted_again, "not read in part from the prefix cache"),
        (_not_alive_at_launch, "a launched job does not start at step 0"),
        (_a_data_record_of_another_tokenizer, "not of the job's dataset and tokenizer"),
        (_not_alive_once_stepped_to_the_end, "a job run to its end is not done and alive"),
        (
            _relaunched_after_a_failure_not_alive_till_a_kill,
            "relaunched once failed does not resume",
        ),
        (_a_done_eval_of_another_suite_once_killed, "killed eval run to its end does not keep"),
        (_a_repeated_prompt_not_cached, "not read in part from the prefix cache"),
    ],
)
def test_conformance_catches_a_runner_breaking_one_rule(
    monkeypatch: pytest.MonkeyPatch, breaks: Callable[[pytest.MonkeyPatch], None], match: str
) -> None:
    breaks(monkeypatch)
    with pytest.raises(AssertionError, match=match):
        check_runner(FakeRunner, FakeRunner.fail)
