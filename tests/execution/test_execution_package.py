import importlib


def test_execution_package_imports() -> None:
    importlib.import_module("orrery.execution")
