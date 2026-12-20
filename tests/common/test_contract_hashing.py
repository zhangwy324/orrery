"""Contracts holding mappings are unhashable, and pyright says so too.

Pyright checks this file with reportUnnecessaryTypeIgnoreComment on, so each
``pyright: ignore[reportUnhashable]`` below fails the check once pyright stops
reporting that contract as unhashable.
"""

import pytest

from orrery.common import (
    FactoryModel,
    FactoryRef,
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


def test_software_versions_are_unhashable() -> None:
    versions = SoftwareVersions(orrery="0", python="3.13", platform="x", packages={})
    with pytest.raises(TypeError, match="unhashable"):
        _ = {versions}  # pyright: ignore[reportUnhashable]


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
