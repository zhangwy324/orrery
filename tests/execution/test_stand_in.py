from orrery.common import check_runner
from orrery.execution import FakeRunner


def test_the_exported_runner_passes_conformance() -> None:
    check_runner(FakeRunner, FakeRunner.fail)
