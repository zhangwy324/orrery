import importlib.metadata
import platform
from pathlib import Path

import pytest
from pydantic import ValidationError

from orrery.common import (
    Contract,
    HostProfile,
    IdMinter,
    LabDir,
    Provenance,
    Rng,
    RunId,
    RunRecord,
    Unit,
    Value,
    fixtures,
    load_config,
)


class TrainConfig(Contract):
    model: str
    tokens: int
    lr: float
    budget: Value
    out: Path = Path("out")  # not JSON: recorded as its JSON form, "out"


def _config() -> TrainConfig:
    budget = Value(magnitude=8.0, unit=Unit.H, provenance=Provenance.ASSUMED)
    return TrainConfig(model="tiny", tokens=1_000_000, lr=3e-4, budget=budget)


def test_capture_records_the_seed_config_and_software_versions() -> None:
    record = RunRecord.capture(RunId("run-1"), 42, _config())
    assert record.run_id == "run-1"
    assert record.seed == 42
    assert record.config == _config().model_dump(mode="json")
    assert isinstance(record.config, dict)
    assert record.config["out"] == "out"
    assert record.versions.orrery == importlib.metadata.version("orrery-lab")
    assert record.versions.python == platform.python_version()
    assert record.versions.platform == platform.platform()
    assert record.versions.packages["pydantic"] == importlib.metadata.version("pydantic")
    assert list(record.versions.packages) == sorted(record.versions.packages)


def test_capture_stores_the_host_profile_and_the_resolved_request_as_json() -> None:
    record = RunRecord.capture(
        RunId("run-1"),
        0,
        {"model": "tiny"},
        host_profile=fixtures.reference_host_profile(),
        resolved_request=_config(),
    )
    assert record.config == {"model": "tiny"}
    assert record.host_profile == fixtures.reference_host_profile()
    assert record.resolved_request == _config().model_dump(mode="json")


def test_capture_leaves_unknown_host_profile_and_request_empty() -> None:
    record = RunRecord.capture(RunId("run-1"), 0, {})
    assert (record.host_profile, record.resolved_request) == (None, None)


def test_record_round_trips_through_json() -> None:
    record = RunRecord.capture(
        RunId("run-3"), 7, _config(), host_profile=fixtures.reference_host_profile()
    )
    assert RunRecord.model_validate_json(record.model_dump_json()) == record


def test_record_rejects_a_config_that_is_not_json() -> None:
    with pytest.raises(ValidationError):
        RunRecord.capture(RunId("run-1"), 0, {"path": Path("x")})  # pyright: ignore[reportArgumentType]


def test_a_config_loaded_from_yaml_is_recorded_stored_and_read_back(tmp_path: Path) -> None:
    """The whole Common core together: a contract is written, validated, serialized, stored
    under its run's directory and read back equal."""
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        "model: tiny\ntokens: 1000000\nlr: 3.0e-4\n"
        "budget: {magnitude: 8, unit: h, provenance: assumed}\n",
        encoding="utf-8",
    )
    config = load_config(config_path, TrainConfig)
    assert config == _config()
    run_id = IdMinter().run()
    rng = Rng(42)
    record = RunRecord.capture(run_id, rng.seed, config)

    run_dir = LabDir(tmp_path / "lab").run(run_id)
    run_dir.path.mkdir(parents=True)
    run_dir.record.write_text(record.model_dump_json(indent=2), encoding="utf-8")

    back = RunRecord.model_validate_json(run_dir.record.read_text(encoding="utf-8"))
    assert back == record
    assert TrainConfig.from_json_data(back.config) == config
    assert Rng(back.seed).stream("data").random() == Rng(42).stream("data").random()


@pytest.mark.parametrize("seed", ['"5"', "5.0", "true"])
def test_record_rejects_a_seed_that_is_not_an_integer(seed: str) -> None:
    text = RunRecord.capture(RunId("run-1"), 5, {}).model_dump_json()
    with pytest.raises(ValidationError, match="seed"):
        RunRecord.model_validate_json(text.replace('"seed":5', f'"seed":{seed}'))


@pytest.mark.parametrize("run_id", ['"../x"', '"run-0"', "1"])
def test_record_rejects_a_malformed_run_id_when_read(run_id: str) -> None:
    text = RunRecord.capture(RunId("run-1"), 5, {}).model_dump_json()
    with pytest.raises(ValidationError, match="run_id"):
        RunRecord.model_validate_json(text.replace('"run_id":"run-1"', f'"run_id":{run_id}'))


def test_record_reads_its_run_id_as_a_run_id() -> None:
    text = RunRecord.capture(RunId("run-4"), 5, {}).model_dump_json()
    assert type(RunRecord.model_validate_json(text).run_id) is RunId


def test_two_captures_of_the_same_run_serialize_to_the_same_bytes() -> None:
    a = RunRecord.capture(
        RunId("run-2"), 9, _config(), host_profile=fixtures.reference_host_profile()
    )
    b = RunRecord.capture(
        RunId("run-2"), 9, _config(), host_profile=fixtures.reference_host_profile()
    )
    assert a.model_dump_json() == b.model_dump_json()


def test_a_stored_host_profile_reads_back_as_a_host_profile() -> None:
    record = RunRecord.capture(
        RunId("run-4"), 1, _config(), host_profile=fixtures.reference_host_profile()
    )
    back = RunRecord.model_validate_json(record.model_dump_json())
    assert isinstance(back.host_profile, HostProfile)
    assert back.host_profile == fixtures.reference_host_profile()


def test_a_record_refuses_a_host_profile_that_is_not_one() -> None:
    data = RunRecord.capture(RunId("run-5"), 1, _config()).model_dump(mode="json")
    data["host_profile"] = {"gpu": "RTX 5060"}
    with pytest.raises(ValidationError, match="host_profile"):
        RunRecord.from_json_data(data)
