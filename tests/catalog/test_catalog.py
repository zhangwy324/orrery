import pytest

from orrery.catalog import Catalog
from orrery.common import check_round_trip, fixtures


def test_catalog_gives_the_preset_by_name() -> None:
    preset = Catalog().preset("large-dense-multi-rack")

    assert preset == fixtures.large_dense_preset()
    check_round_trip(preset)


def test_catalog_gives_the_calibration_of_the_preset_clusters_accelerator() -> None:
    catalog = Catalog()
    accelerator = catalog.preset("large-dense-multi-rack").cluster.node.accelerator.name

    calibration = catalog.calibration(accelerator)

    assert calibration == fixtures.h100_calibration()
    assert calibration.accelerator == accelerator
    check_round_trip(calibration)


@pytest.mark.parametrize("name", ["llama-9", "Large-Dense-Multi-Rack", "large-dense", ""])
def test_unknown_preset_is_refused_naming_the_known_ones(name: str) -> None:
    with pytest.raises(ValueError) as error:
        Catalog().preset(name)

    assert str(error.value) == (
        f"the catalogue has no preset {name!r}; it has: 'large-dense-multi-rack'"
    )


def test_accelerator_without_a_calibration_is_refused_naming_the_known_ones() -> None:
    desktop = fixtures.desktop_cluster().node.accelerator.name

    with pytest.raises(ValueError) as error:
        Catalog().calibration(desktop)

    assert str(error.value) == (
        "the catalogue has no calibration for accelerator 'RTX-5060'; it has: 'H100-SXM5'"
    )
