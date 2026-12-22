from orrery.common import check_performance_model
from orrery.perf import FakePerformanceModel


def test_the_exported_performance_model_passes_conformance() -> None:
    check_performance_model(FakePerformanceModel())
