import importlib


def test_results_package_imports() -> None:
    module = importlib.import_module("orrery.results")
    assert module.__name__ == "orrery.results"
