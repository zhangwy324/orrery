"""Common: the base package every box builds on, holding the types that cross box boundaries.

This package's root is its public API: other boxes import it, never the modules under it.
"""

from orrery.common.core import ConfigError, Contract, load_config

__all__ = ["ConfigError", "Contract", "load_config"]
