import importlib


def test_results_package_imports() -> None:
    importlib.import_module("orrery.results")
