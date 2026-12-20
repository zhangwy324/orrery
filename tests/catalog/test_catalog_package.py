import importlib


def test_catalog_package_imports() -> None:
    module = importlib.import_module("orrery.catalog")
    assert module.__name__ == "orrery.catalog"
