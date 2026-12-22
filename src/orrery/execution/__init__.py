"""Real execution: trains, evaluates and serves small proxy models on the local machine.

This package's root is its public API: other boxes import it, never the modules under it.
Today it exports a stand-in, the shared fake, until the real runner exists.
"""

from orrery.common import FakeRunner

__all__ = ["FakeRunner"]
