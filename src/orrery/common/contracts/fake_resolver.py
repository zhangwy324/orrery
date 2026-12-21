"""A stand-in resolver: it knows the request fixtures and nothing else (T12-D8).

Box 4's resolver completes any request; until it exists, boxes 4 and 6 build against this
one, which returns each request fixture's canonical resolution (``fixtures.resolutions``)
under the run ID it is given.
"""

from orrery.common.contracts import fixtures
from orrery.common.contracts.execution import TrainingJob
from orrery.common.contracts.request import (
    Infeasible,
    JobRequest,
    ResolvedJob,
    ResolvedTrainingJob,
)
from orrery.common.core import RunId


class FakeResolver:
    """A ``Resolver`` that answers only the request fixtures, and refuses anything else.

    ``resolve`` raises ``ValueError`` for a request that is not a fixture.
    """

    def __init__(self) -> None:
        self._known = fixtures.resolutions()

    def resolve(self, request: JobRequest, run_id: RunId) -> ResolvedJob | Infeasible:
        for known, result in self._known:
            if known == request:
                return _with_run_id(result, run_id)
        raise ValueError("the fake resolver resolves only the request fixtures")


def _with_run_id(result: ResolvedJob | Infeasible, run_id: RunId) -> ResolvedJob | Infeasible:
    if isinstance(result, Infeasible) or result.proxy is None:
        return result
    proxy = TrainingJob.model_validate({**dict(result.proxy), "run_id": run_id})
    return ResolvedTrainingJob.model_validate({**dict(result), "proxy": proxy})
