import pytest
from pydantic import ValidationError

from orrery.common import IdMinter, IdsIssued, JobId, RunId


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
