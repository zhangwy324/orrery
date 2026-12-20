import importlib


def test_perf_package_imports() -> None:
    importlib.import_module("orrery.perf")
