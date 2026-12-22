"""A stand-in catalogue: the shared fixtures' one preset and one calibration.

It answers through the calls the rest of the package builds on, until a real catalogue
reads its entries from data files behind the same ones.
"""

from collections.abc import Mapping

from orrery.common import Calibration, Preset, fixtures


class Catalog:
    """Presets by name, and calibrations by accelerator name.

    Names match exactly. An unknown one raises ``ValueError``, whose message lists the
    names the catalogue does have.
    """

    def __init__(self) -> None:
        preset = fixtures.large_dense_preset()
        calibration = fixtures.h100_calibration()
        self._presets = {preset.name: preset}
        self._calibrations = {calibration.accelerator: calibration}

    def preset(self, name: str) -> Preset:
        """The preset called ``name``. Raises ``ValueError`` if there is none."""
        return _entry(self._presets, name, "preset")

    def calibration(self, accelerator: str) -> Calibration:
        """The efficiency curves of the accelerator called ``accelerator``.

        For a cluster, that is ``cluster.node.accelerator.name``. Raises ``ValueError`` if
        the catalogue has no curves for it.
        """
        return _entry(self._calibrations, accelerator, "calibration for accelerator")


def _entry[T](entries: Mapping[str, T], name: str, what: str) -> T:
    if name not in entries:
        known = ", ".join(repr(known) for known in sorted(entries))
        raise ValueError(f"the catalogue has no {what} {name!r}; it has: {known}")
    return entries[name]
