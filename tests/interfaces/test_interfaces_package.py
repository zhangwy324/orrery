import importlib


def test_interfaces_package_imports() -> None:
    module = importlib.import_module("orrery.interfaces")
    assert module.__name__ == "orrery.interfaces"
