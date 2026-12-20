import importlib


def test_execution_package_imports() -> None:
    module = importlib.import_module("orrery.execution")
    assert module.__name__ == "orrery.execution"
