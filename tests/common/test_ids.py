import pytest
from pydantic import BaseModel, ValidationError

from orrery.common import Contract, IdMinter, IdsIssued, JobId, RunId


def test_ids_are_minted_in_order_from_one() -> None:
    ids = IdMinter()
    assert [ids.job(), ids.job(), ids.job()] == [JobId(1), JobId(2), JobId(3)]
    assert [ids.run(), ids.run()] == [RunId("run-1"), RunId("run-2")]


def test_job_and_run_ids_are_counted_separately() -> None:
    ids = IdMinter()
    ids.job()
    ids.job()
    assert ids.run() == "run-1"
    assert ids.job() == 3


def test_two_minters_mint_the_same_ids() -> None:
    a, b = IdMinter(), IdMinter()
    assert [a.job(), a.run(), a.job()] == [b.job(), b.run(), b.job()]


def test_a_minter_resumes_from_what_it_issued() -> None:
    ids = IdMinter()
    for _ in range(4):
        ids.job()
    ids.run()
    issued = IdsIssued.model_validate_json(ids.issued.model_dump_json())
    resumed = IdMinter(issued)
    assert (resumed.job(), resumed.run()) == (ids.job(), ids.run())
    assert (resumed.issued.jobs, resumed.issued.runs) == (5, 2)


def test_a_new_minter_has_issued_nothing() -> None:
    assert IdMinter().issued == IdsIssued(jobs=0, runs=0)


@pytest.mark.parametrize(
    "issued", ['{"jobs": true}', '{"runs": "3"}', '{"jobs": 2.0}', '{"jobs": -1}']
)
def test_issued_counts_must_be_non_negative_integers(issued: str) -> None:
    with pytest.raises(ValidationError):
        IdsIssued.model_validate_json(issued)


@pytest.mark.parametrize("bad", ["../escape", "run-0", "run-", "run-1/x", "RUN-1", "run-01", ""])
def test_a_run_id_must_be_run_dash_a_positive_number(bad: str) -> None:
    with pytest.raises(ValueError, match="not a run ID"):
        RunId(bad)


@pytest.mark.parametrize("bad", [0, -3, True, 2.0, "2"])
def test_a_job_id_must_be_a_positive_int(bad: object) -> None:
    with pytest.raises(ValueError, match="not a job ID"):
        JobId(bad)  # pyright: ignore[reportArgumentType]


class _Job(Contract):
    job: JobId
    run: RunId


def test_ids_in_a_contract_round_trip_as_plain_json() -> None:
    job = _Job(job=JobId(7), run=RunId("run-3"))
    text = job.model_dump_json()
    assert text == '{"job":7,"run":"run-3"}'
    back = _Job.model_validate_json(text)
    assert back == job
    assert (type(back.job), type(back.run)) == (JobId, RunId)


@pytest.mark.parametrize(
    "text",
    [
        '{"job":0,"run":"run-3"}',
        '{"job":true,"run":"run-3"}',
        '{"job":"7","run":"run-3"}',
        '{"job":7.0,"run":"run-3"}',
        '{"job":7,"run":"run-03"}',
        '{"job":7,"run":3}',
    ],
)
def test_malformed_ids_in_a_contract_are_rejected(text: str) -> None:
    with pytest.raises(ValidationError):
        _Job.model_validate_json(text)


class _LaxJob(BaseModel):  # not a Contract: pydantic's default lax mode
    job: JobId
    run: RunId


@pytest.mark.parametrize("text", ['{"job":"7","run":"run-3"}', '{"job":7,"run":3}'])
def test_ids_stay_strict_inside_a_lax_model(text: str) -> None:
    with pytest.raises(ValidationError):
        _LaxJob.model_validate_json(text)


def test_ids_keep_their_types_in_a_python_dump() -> None:
    dumped = _Job(job=JobId(7), run=RunId("run-3")).model_dump()
    assert (type(dumped["job"]), type(dumped["run"])) == (JobId, RunId)


def test_a_job_id_takes_no_attributes() -> None:
    with pytest.raises(AttributeError):
        JobId(3).note = "x"  # pyright: ignore[reportAttributeAccessIssue]


def test_a_run_id_is_not_read_from_bytes_inside_a_lax_model() -> None:
    with pytest.raises(ValidationError):
        _LaxJob(job=JobId(7), run=b"run-3")  # pyright: ignore[reportArgumentType]
