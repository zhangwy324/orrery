from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from orrery.common import (
    CheckpointRef,
    DataRecord,
    DatasetSource,
    FakeRunner,
    FrozenMap,
    HfDatasetId,
    Hyperparameters,
    LabDir,
    LrSchedule,
    ParallelPlan,
    Provenance,
    RealJob,
    RunId,
    Runner,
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


def test_the_fake_runner_passes_conformance() -> None:
    check_runner(FakeRunner)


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
    ):
        check_round_trip(contract)


def test_a_real_job_is_a_training_job_by_kind() -> None:
    job = fixtures.tiny_dense_training_job()
    assert job.kind == "training"
    assert RealJob is TrainingJob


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
