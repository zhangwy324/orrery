import importlib


def test_common_package_imports() -> None:
    importlib.import_module("orrery.common")
