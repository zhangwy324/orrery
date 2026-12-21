import importlib.metadata
import pickle
import platform
import sys
import warnings
from pathlib import Path

import pytest
from pydantic import ValidationError

from orrery.common import (
    Contract,
    FrozenMap,
    HostProfile,
    IdMinter,
    LabDir,
    Provenance,
    ResolvedTrainingJob,
    Rng,
    RunId,
    RunRecord,
    SoftwareVersions,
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
    assert isinstance(record.config, FrozenMap)
    assert record.config["out"] == "out"
    assert record.versions.orrery == importlib.metadata.version("orrery-lab")
    assert record.versions.python == platform.python_version()
    assert record.versions.platform == platform.platform()
    assert record.versions.packages["pydantic"] == importlib.metadata.version("pydantic")
    assert list(record.versions.packages) == sorted(record.versions.packages)


def _install(site: Path, folder: str, metadata: str) -> None:
    """A distribution's metadata on disk, as an installer leaves it."""
    dist_info = site / f"{folder}.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\n{metadata}", encoding="utf-8")


def test_capture_skips_a_distribution_whose_metadata_has_no_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(tmp_path, "half_removed-1.0", "Version: 9.9.1\n")  # no Name field
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        versions = SoftwareVersions.capture()
    assert "9.9.1" not in versions.packages.values()
    assert versions.packages["pydantic"] == importlib.metadata.version("pydantic")


def test_capture_skips_a_distribution_whose_metadata_has_no_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(tmp_path, "orrery_no_version_test", "Name: orrery-no-version-test\n")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        versions = SoftwareVersions.capture()
    assert "orrery-no-version-test" not in versions.packages
    assert versions.packages["pydantic"] == importlib.metadata.version("pydantic")


def test_capture_keeps_the_first_copy_of_a_package_on_the_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    _install(first, "orrery_shadow_test-1.0", "Name: orrery-shadow-test\nVersion: 1.0\n")
    _install(second, "orrery_shadow_test-2.0", "Name: orrery-shadow-test\nVersion: 2.0\n")
    monkeypatch.setattr(sys, "path", [str(first), str(second), *sys.path])
    assert SoftwareVersions.capture().packages["orrery-shadow-test"] == "1.0"


@pytest.mark.parametrize(
    "shadowed",
    ["orrery_shadow.test", "Orrery-Shadow-Test"],  # differs in case only, separators only
)
def test_capture_treats_names_that_normalize_alike_as_one_package(
    shadowed: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = tmp_path / "first", tmp_path / "second"
    _install(first, "orrery_shadow_test-1.0", "Name: Orrery_Shadow.Test\nVersion: 1.0\n")
    _install(second, "orrery_shadow_test-2.0", f"Name: {shadowed}\nVersion: 2.0\n")
    monkeypatch.setattr(sys, "path", [str(first), str(second), *sys.path])
    packages = SoftwareVersions.capture().packages
    assert packages["Orrery_Shadow.Test"] == "1.0"  # recorded as written, not normalized
    assert shadowed not in packages
    assert "orrery-shadow-test" not in packages


def test_capture_stores_the_host_profile_and_the_resolved_request() -> None:
    record = RunRecord.capture(
        RunId("run-1"),
        0,
        {"model": "tiny"},
        host_profile=fixtures.desktop_host_profile(),
        resolved_request=fixtures.proxied_training_resolution(),
    )
    assert record.config == {"model": "tiny"}
    assert record.host_profile == fixtures.desktop_host_profile()
    assert record.resolved_request == fixtures.proxied_training_resolution()


def test_a_stored_resolved_request_reads_back_as_a_resolved_job() -> None:
    resolved = fixtures.modeled_training_resolution()
    record = RunRecord.capture(RunId("run-1"), 0, {}, resolved_request=resolved)
    back = RunRecord.model_validate_json(record.model_dump_json())
    assert isinstance(back.resolved_request, ResolvedTrainingJob)
    assert back.resolved_request == resolved


def test_a_record_refuses_a_resolved_request_that_is_not_one() -> None:
    data = RunRecord.capture(RunId("run-5"), 1, _config()).model_dump(mode="json")
    data["resolved_request"] = {"model": "tiny"}
    with pytest.raises(ValidationError, match="resolved_request"):
        RunRecord.from_json_data(data)


def test_capture_leaves_unknown_host_profile_and_request_empty() -> None:
    record = RunRecord.capture(RunId("run-1"), 0, {})
    assert (record.host_profile, record.resolved_request) == (None, None)


def test_record_round_trips_through_json() -> None:
    record = RunRecord.capture(
        RunId("run-3"), 7, _config(), host_profile=fixtures.desktop_host_profile()
    )
    assert RunRecord.model_validate_json(record.model_dump_json()) == record


def test_record_round_trips_through_pickle() -> None:
    record = RunRecord.capture(
        RunId("run-3"), 7, _config(), host_profile=fixtures.desktop_host_profile()
    )
    back = pickle.loads(pickle.dumps(record))
    assert back == record
    assert type(back.versions.packages) is FrozenMap


# Software versions as a record stores them: packages as a JSON object sorted by name.
# The platform is the reference host's, Ubuntu 24.04 on WSL2.
_PLATFORM = "Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.39"
_STORED_VERSIONS = (
    f'{{"orrery":"0.1.0","python":"3.13.1","platform":"{_PLATFORM}",'
    '"packages":{"Pydantic":"2.0","numpy":"2.1","pyyaml":"6.0"}}'
)


def test_software_versions_read_and_write_packages_as_a_sorted_json_object() -> None:
    versions = SoftwareVersions.model_validate_json(_STORED_VERSIONS)
    assert versions.model_dump_json() == _STORED_VERSIONS
    built = SoftwareVersions(
        orrery="0.1.0",
        python="3.13.1",
        platform=_PLATFORM,
        packages=FrozenMap({"pyyaml": "6.0", "numpy": "2.1", "Pydantic": "2.0"}),
    )
    assert built == versions
    assert built.model_dump_json() == _STORED_VERSIONS


def test_software_versions_packages_cannot_be_changed_in_place() -> None:
    packages = SoftwareVersions.capture().packages
    with pytest.raises(TypeError):
        packages["pydantic"] = "0.0"  # pyright: ignore[reportIndexIssue]
    assert packages["pydantic"] == importlib.metadata.version("pydantic")


def test_software_versions_take_packages_as_a_frozen_map_not_a_dict() -> None:
    with pytest.raises(ValidationError, match="packages"):
        SoftwareVersions(
            orrery="0",
            python="3.13",
            platform="x",
            packages={"numpy": "2.1"},  # pyright: ignore[reportArgumentType]
        )


def test_software_versions_refuse_a_package_version_that_is_not_a_string() -> None:
    text = _STORED_VERSIONS.replace('"numpy":"2.1"', '"numpy":2.1')
    with pytest.raises(ValidationError, match="packages"):
        SoftwareVersions.model_validate_json(text)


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
        RunId("run-2"), 9, _config(), host_profile=fixtures.desktop_host_profile()
    )
    b = RunRecord.capture(
        RunId("run-2"), 9, _config(), host_profile=fixtures.desktop_host_profile()
    )
    assert a.model_dump_json() == b.model_dump_json()


def test_a_stored_host_profile_reads_back_as_a_host_profile() -> None:
    record = RunRecord.capture(
        RunId("run-4"), 1, _config(), host_profile=fixtures.desktop_host_profile()
    )
    back = RunRecord.model_validate_json(record.model_dump_json())
    assert isinstance(back.host_profile, HostProfile)
    assert back.host_profile == fixtures.desktop_host_profile()


def test_a_record_refuses_a_host_profile_that_is_not_one() -> None:
    data = RunRecord.capture(RunId("run-5"), 1, _config()).model_dump(mode="json")
    data["host_profile"] = {"gpu": "RTX 5060"}
    with pytest.raises(ValidationError, match="host_profile"):
        RunRecord.from_json_data(data)
