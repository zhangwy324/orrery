"""Contracts holding JSON payloads are unhashable, and pyright says so too.

Pyright checks this file with reportUnnecessaryTypeIgnoreComment on, so each
``pyright: ignore[reportUnhashable]`` below fails the check once pyright stops
reporting that contract as unhashable.
"""

import pytest

from orrery.common import (
    FactoryModel,
    FactoryRef,
    FrozenMap,
    HuggingFaceModel,
    Provenance,
    RunId,
    RunRecord,
    SoftwareVersions,
    Unit,
    Value,
    fixtures,
)


def test_a_run_record_is_unhashable() -> None:
    config = Value(magnitude=1.0, unit=Unit.S, provenance=Provenance.ASSUMED)
    record = RunRecord.capture(RunId("run-1"), 0, config)
    with pytest.raises(TypeError, match="unhashable"):
        _ = {record}  # pyright: ignore[reportUnhashable]


@pytest.mark.parametrize("config", [5, None, "tiny"])
def test_a_run_record_with_a_scalar_config_is_unhashable_too(config: int | str | None) -> None:
    record = RunRecord.capture(RunId("run-1"), 0, config)  # nothing in it is a mapping
    with pytest.raises(TypeError, match="unhashable"):
        _ = {record}  # pyright: ignore[reportUnhashable]


def test_equal_software_versions_hash_equal() -> None:
    # No pyright ignore: pyright must agree they hash.
    a = SoftwareVersions(
        orrery="0", python="3.13", platform="x", packages=FrozenMap({"b": "2", "a": "1"})
    )
    b = SoftwareVersions(
        orrery="0", python="3.13", platform="x", packages=FrozenMap({"a": "1", "b": "2"})
    )
    other = a.model_copy(update={"packages": FrozenMap({"a": "1", "b": "3"})})
    assert hash(a) == hash(b)
    assert len({a, b, other}) == 2


def test_a_hugging_face_model_given_by_config_is_unhashable() -> None:
    model = HuggingFaceModel(config={"hidden_size": 64})
    with pytest.raises(TypeError, match="unhashable"):
        _ = {model}  # pyright: ignore[reportUnhashable]


def test_a_factory_model_is_unhashable() -> None:
    model = FactoryModel(factory=FactoryRef("models.tiny:build"), config={"d_model": 64})
    with pytest.raises(TypeError, match="unhashable"):
        _ = {model}  # pyright: ignore[reportUnhashable]


def test_a_preset_is_unhashable() -> None:
    preset = fixtures.large_dense_preset()  # its model is given by config
    with pytest.raises(TypeError, match="unhashable"):
        _ = {preset}  # pyright: ignore[reportUnhashable]
