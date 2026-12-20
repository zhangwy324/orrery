"""Shared test configuration: skip tests marked ``gpu`` when no CUDA GPU is available."""

import importlib

import pytest


def cuda_available() -> bool:
    """Return whether torch imports and sees a CUDA device.

    A broken torch install on Windows often fails with ``OSError`` (a DLL load error).
    """
    try:
        torch = importlib.import_module("torch")
    except (ImportError, OSError):
        return False
    return bool(torch.cuda.is_available())


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    if cuda_available():
        return
    skip_gpu = pytest.mark.skip(reason="needs a CUDA GPU; none is available")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
