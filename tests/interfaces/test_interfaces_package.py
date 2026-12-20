import importlib


def test_interfaces_package_imports() -> None:
    importlib.import_module("orrery.interfaces")
