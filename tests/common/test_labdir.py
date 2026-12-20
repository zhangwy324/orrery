from pathlib import Path

import pytest

from orrery.common import IdMinter, LabDir, RunId


def test_a_run_lives_under_runs_by_its_id(tmp_path: Path) -> None:
    run = LabDir(tmp_path).run(RunId("run-12"))
    assert run.path == tmp_path / "runs" / "run-12"
    assert run.record == tmp_path / "runs" / "run-12" / "record.json"
    assert run.checkpoints == tmp_path / "runs" / "run-12" / "checkpoints"
    assert run.artifacts == tmp_path / "runs" / "run-12" / "artifacts"


def test_lab_dir_accepts_a_string_path(tmp_path: Path) -> None:
    assert LabDir(str(tmp_path)).runs == tmp_path / "runs"


def test_lab_dir_creates_nothing(tmp_path: Path) -> None:
    lab = LabDir(tmp_path / "lab")
    run = lab.run(IdMinter().run())
    _ = (run.record, run.checkpoints, run.artifacts, lab.runs)
    assert not (tmp_path / "lab").exists()


def test_lab_dir_takes_only_a_parsed_run_id(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="expected a RunId"):
        LabDir(tmp_path).run("../escape")  # pyright: ignore[reportArgumentType]
