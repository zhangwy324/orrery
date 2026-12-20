"""Common's core: the vocabulary every contract is built from."""

from orrery.common.core.config import ConfigError, load_config
from orrery.common.core.contract import Contract

__all__ = ["ConfigError", "Contract", "load_config"]
