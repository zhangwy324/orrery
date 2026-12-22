"""Catalog: the hardware, datacenters and model presets that exist, and the host's own profile.

This package's root is its public API: other boxes import it, never the modules under it.
Today its ``Catalog`` is a stand-in holding one preset and one calibration.
"""

from orrery.catalog.catalog import Catalog

__all__ = ["Catalog"]
