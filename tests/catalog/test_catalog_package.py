import importlib


def test_catalog_package_imports() -> None:
    importlib.import_module("orrery.catalog")
