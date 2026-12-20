import importlib


def test_lab_package_imports() -> None:
    module = importlib.import_module("orrery.lab")
    assert module.__name__ == "orrery.lab"
