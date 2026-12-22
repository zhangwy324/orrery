"""Performance model: predicted step times, memory and run costs for jobs at full scale.

This package's root is its public API: other boxes import it, never the modules under it.
Today it exports a stand-in, the shared fake, until the real model exists.
"""

from orrery.common import FakePerformanceModel

__all__ = ["FakePerformanceModel"]
