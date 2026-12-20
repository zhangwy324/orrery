import importlib


def test_common_package_imports() -> None:
    module = importlib.import_module("orrery.common")
    assert module.__name__ == "orrery.common"
