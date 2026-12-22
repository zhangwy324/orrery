"""Lab simulation: turns partial requests into complete jobs and advances the simulated lab in time.

This package's root is its public API: other boxes import it, never the modules under it.
Today it completes requests, with ``PresetResolver``; there is no lab yet.
"""

from orrery.lab.resolver import PresetResolver

__all__ = ["PresetResolver"]
