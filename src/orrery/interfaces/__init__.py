"""Interfaces: the command line and the Python SDK.

This package's root is its public API: other boxes import it, never the modules under it.
Today it holds ``main``, the ``orrery`` command; there is no SDK yet.
"""

from orrery.interfaces.cli import main

__all__ = ["main"]
