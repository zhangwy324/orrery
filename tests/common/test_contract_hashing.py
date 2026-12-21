"""Contracts holding JSON payloads hash, and pyright agrees.

Pyright checks this file with reportUnnecessaryTypeIgnoreComment on, and nothing here
carries a ``pyright: ignore``: each set below must type-check as well as run.
"""

import pytest

from orrery.common import (
    FactoryModel,
    FactoryRef,
    FrozenMap,
    HuggingFaceModel,
    Preset,
    Provenance,
    RunId,
    RunRecord,
    SoftwareVersions,
    Unit,
    Value,
    fixtures,
    freeze_json,
)


def test_equal_run_records_hash_equal_and_dedupe_in_a_set() -> None:
    config = Value(magnitude=1.0, unit=Unit.S, provenance=Provenance.ASSUMED)
    a = RunRecord.capture(RunId("run-1"), 0, config)
    b = RunRecord.capture(RunId("run-1"), 0, config)
    other = RunRecord.capture(RunId("run-1"), 1, config)
    assert hash(a) == hash(b)
    assert len({a, b, other}) == 2


@pytest.mark.parametrize("config", [5, None, "tiny", [1, [2, {"a": 3}]]])
def test_a_run_record_hashes_whatever_its_config_holds(config: object) -> None:
    record = RunRecord.capture(RunId("run-1"), 0, freeze_json(config))
    assert hash(record) == hash(RunRecord.model_validate_json(record.model_dump_json()))


def test_equal_software_versions_hash_equal() -> None:
    a = SoftwareVersions(
        orrery="0", python="3.13", platform="x", packages=FrozenMap({"b": "2", "a": "1"})
    )
    b = SoftwareVersions(
        orrery="0", python="3.13", platform="x", packages=FrozenMap({"a": "1", "b": "2"})
    )
    other = a.model_copy(update={"packages": FrozenMap({"a": "1", "b": "3"})})
    assert hash(a) == hash(b)
    assert len({a, b, other}) == 2


def test_hugging_face_models_given_by_config_hash_by_value_not_key_order() -> None:
    a = HuggingFaceModel(config=freeze_json({"hidden_size": 64, "model_type": "llama"}))
    b = HuggingFaceModel(config=freeze_json({"model_type": "llama", "hidden_size": 64}))
    other = HuggingFaceModel(config=freeze_json({"model_type": "llama", "hidden_size": 128}))
    assert a == b and hash(a) == hash(b)
    assert len({a, b, other}) == 2


def test_factory_models_hash_by_config() -> None:
    def factory(width: int) -> FactoryModel:
        ref = FactoryRef("models.tiny:build")
        return FactoryModel(factory=ref, config=freeze_json({"d_model": width}))

    assert hash(factory(64)) == hash(factory(64))
    assert len({factory(64), factory(64), factory(128)}) == 2


def test_presets_whose_model_is_given_by_config_hash() -> None:
    presets: set[Preset] = {fixtures.large_dense_preset(), fixtures.large_dense_preset()}
    assert len(presets) == 1
    assert fixtures.large_dense_preset() in presets


def test_model_versions_holding_a_run_record_hash() -> None:
    assert len({fixtures.tiny_dense_model_version(), fixtures.tiny_dense_model_version()}) == 1
