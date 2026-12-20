import pickle
from pathlib import Path

import pytest

from orrery.common import ConfigError, Contract, load_config


class Node(Contract):
    gpus: int
    name: str


class Cluster(Contract):
    nodes: tuple[Node, ...]
    rack_size: int = 8


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cluster.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_load_config_validates_yaml_into_the_schema(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes:\n  - {gpus: 8, name: n0}\n  - {gpus: 4, name: n1}\n")
    assert load_config(path, Cluster) == Cluster(
        nodes=(Node(gpus=8, name="n0"), Node(gpus=4, name="n1"))
    )


def test_load_config_accepts_a_string_path_and_utf8_text(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes:\n  - {gpus: 8, name: nœud-π}\n")
    assert load_config(str(path), Cluster).nodes[0].name == "nœud-π"


def test_loaded_config_round_trips_through_json(tmp_path: Path) -> None:
    config = load_config(_write(tmp_path, "nodes: [{gpus: 8, name: n0}]\nrack_size: 4\n"), Cluster)
    assert Cluster.model_validate_json(config.model_dump_json()) == config


def test_load_config_names_the_location_of_each_invalid_field(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes:\n  - {gpus: many, name: n0}\n  - {name: n1}\n")
    with pytest.raises(ConfigError) as caught:
        load_config(path, Cluster)
    assert caught.value.path == path
    assert len(caught.value.problems) == 2
    assert caught.value.problems[0].startswith("nodes.0.gpus: ")
    assert caught.value.problems[1].startswith("nodes.1.gpus: ")
    assert str(path) in str(caught.value)


def test_load_config_rejects_unknown_keys(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes: []\nrack_sise: 4\n")
    with pytest.raises(ConfigError, match="rack_sise"):
        load_config(path, Cluster)


def test_load_config_rejects_a_repeated_key(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes: []\nrack_size: 4\nrack_size: 8\n")
    with pytest.raises(ConfigError, match="duplicate key 'rack_size'"):
        load_config(path, Cluster)


def test_load_config_rejects_a_repeated_key_in_a_nested_mapping(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes:\n  - {gpus: 8, gpus: 4, name: n0}\n")
    with pytest.raises(ConfigError, match="duplicate key 'gpus'"):
        load_config(path, Cluster)


def test_load_config_rejects_invalid_yaml(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(_write(tmp_path, "nodes: [\n"), Cluster)


@pytest.mark.parametrize(
    ("text", "found"), [("", "an empty file"), ("- 1\n- 2\n", "list"), ("3\n", "int")]
)
def test_load_config_requires_a_mapping_at_the_top_level(
    tmp_path: Path, text: str, found: str
) -> None:
    with pytest.raises(ConfigError, match=f"found {found}"):
        load_config(_write(tmp_path, text), Cluster)


def test_load_config_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path / "absent.yaml", Cluster)


def test_load_config_does_not_construct_arbitrary_python_objects(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes: !!python/object/apply:os.getcwd []\n")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(path, Cluster)


def test_load_config_supports_yaml_merge_keys(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "nodes:\n  - &n0 {gpus: 8, name: n0}\n  - {<<: *n0, name: n1}\n  - <<: *n0\n    gpus: 4\n",
    )
    assert load_config(path, Cluster).nodes == (
        Node(gpus=8, name="n0"),
        Node(gpus=8, name="n1"),
        Node(gpus=4, name="n0"),
    )


def test_load_config_rejects_text_that_is_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "cluster.yaml"
    path.write_text("nodes: []\n", encoding="utf-16")
    with pytest.raises(ConfigError, match="not UTF-8 text"):
        load_config(path, Cluster)


def test_load_config_accepts_a_utf8_byte_order_mark(tmp_path: Path) -> None:
    path = tmp_path / "cluster.yaml"
    path.write_text("nodes: []\n", encoding="utf-8-sig")
    assert load_config(path, Cluster) == Cluster(nodes=())


def test_load_config_rejects_an_unhashable_key(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="unhashable key"):
        load_config(_write(tmp_path, "? [1, 2]\n: x\n"), Cluster)


def test_config_error_survives_pickling(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        load_config(tmp_path / "absent.yaml", Cluster)
    back = pickle.loads(pickle.dumps(caught.value))
    assert (back.path, back.problems, str(back)) == (
        caught.value.path,
        caught.value.problems,
        str(caught.value),
    )


def test_load_config_rejects_a_repeated_key_in_a_mapping_merged_in_place(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes:\n  - <<: {gpus: 1, gpus: 2}\n    name: n0\n")
    with pytest.raises(ConfigError, match="duplicate key 'gpus'"):
        load_config(path, Cluster)


def test_load_config_rejects_two_merge_keys_in_one_mapping(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes:\n  - <<: {gpus: 1}\n    <<: {name: n0}\n")
    with pytest.raises(ConfigError, match="duplicate key '<<'"):
        load_config(path, Cluster)


def test_load_config_merges_a_list_of_mappings(tmp_path: Path) -> None:
    path = _write(tmp_path, "nodes:\n  - <<: [{gpus: 1}, {name: n0}]\n")
    assert load_config(path, Cluster).nodes == (Node(gpus=1, name="n0"),)


def test_load_config_reports_a_mapping_that_merges_itself_as_a_config_error(
    tmp_path: Path,
) -> None:
    with pytest.raises(ConfigError):
        load_config(_write(tmp_path, "nodes: &a {<<: *a}\n"), Cluster)
