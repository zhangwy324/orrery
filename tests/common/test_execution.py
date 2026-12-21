import pickle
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
    FakeRunner,
    FakeTrainingHandle,
    FinishReason,
    FrozenMap,
    HfDatasetId,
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
    return HuggingFaceModel(config={"max_position_embeddings": 1024, key: rope})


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
