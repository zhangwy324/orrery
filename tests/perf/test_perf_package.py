import importlib


def test_perf_package_imports() -> None:
    module = importlib.import_module("orrery.perf")
    assert module.__name__ == "orrery.perf"
