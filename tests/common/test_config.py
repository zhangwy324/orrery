import math
import pickle
from pathlib import Path
from typing import Annotated, Literal, Self

import pytest
from pydantic import BaseModel, Field, model_validator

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


class Knobs(Contract):
    count: int = 0
    ratio: float = 0.0
    label: str = ""
    flag: bool = False


@pytest.mark.parametrize(
    "text",
    [
        "count: '8'\n",
        "count: yes\n",
        "count: true\n",
        "count: 5.0\n",
        "count: 010\n",
        "count: 1:30\n",
        "label: 5\n",
        "flag: yes\n",
        "flag: 1\n",
        "ratio: '0.5'\n",
    ],
)
def test_load_config_does_not_coerce(tmp_path: Path, text: str) -> None:
    field = text.split(":")[0]
    with pytest.raises(ConfigError) as caught:
        load_config(_write(tmp_path, text), Knobs)
    assert caught.value.problems[0].startswith(f"{field}: ")


@pytest.mark.parametrize(
    "text",
    [
        "count: !!int 010\n",
        "count: !!int 1:30\n",
        "count: !!int 0b101\n",
        "ratio: !!float 1:30\n",
        "flag: !!bool yes\n",
        'flag: !!bool "true\\n"\n',
        'count: !!int "12\\n"\n',
        "label: !!null yes\n",
        "ratio: 1e400\n",
    ],
)
def test_load_config_keeps_yaml_1_2_rules_for_explicit_tags_and_overflow(
    tmp_path: Path, text: str
) -> None:
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(_write(tmp_path, text), Knobs)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("count: !!int 12\n", Knobs(count=12)),
        ("count: !!int '8'\n", Knobs(count=8)),  # a tag the writer chose, valid YAML 1.2
        ("ratio: !!float 2.5\n", Knobs(ratio=2.5)),
    ],
)
def test_load_config_accepts_explicit_tags_on_yaml_1_2_text(
    tmp_path: Path, text: str, expected: Knobs
) -> None:
    assert load_config(_write(tmp_path, text), Knobs) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("label: yes\n", Knobs(label="yes")),
        ("label: 010\n", Knobs(label="010")),
        ("label: 1:30\n", Knobs(label="1:30")),
        ("label: 2026-12-20\n", Knobs(label="2026-12-20")),
        ("flag: true\ncount: -12\n", Knobs(flag=True, count=-12)),
        ("count: 0x1F\n", Knobs(count=31)),
        ("count: 0o17\n", Knobs(count=15)),
        ("ratio: 1e3\n", Knobs(ratio=1000.0)),
        ("ratio: 3\n", Knobs(ratio=3.0)),
        ("ratio: .5\n", Knobs(ratio=0.5)),
    ],
)
def test_load_config_resolves_plain_scalars_by_yaml_1_2(
    tmp_path: Path, text: str, expected: Knobs
) -> None:
    assert load_config(_write(tmp_path, text), Knobs) == expected


@pytest.mark.parametrize("text", ["label: ~\n", "label: null\n", "label:\n"])
def test_load_config_reads_null_as_null_not_a_string(tmp_path: Path, text: str) -> None:
    with pytest.raises(ConfigError, match="label"):
        load_config(_write(tmp_path, text), Knobs)


def test_load_config_reads_yaml_infinity_and_nan(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path, "ratio: .inf\n"), Knobs).ratio == math.inf
    assert load_config(_write(tmp_path, "ratio: -.inf\n"), Knobs).ratio == -math.inf
    assert math.isnan(load_config(_write(tmp_path, "ratio: .nan\n"), Knobs).ratio)


def test_load_config_does_not_read_a_signed_hex_number(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="count"):
        load_config(_write(tmp_path, "count: -0x1F\n"), Knobs)


def test_load_config_rejects_a_key_that_is_not_a_string(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="key 1 is not a string"):
        load_config(_write(tmp_path, "1: x\n"), Knobs)


@pytest.mark.parametrize("value", ["!!binary aGk=", "!!set {a}"])
def test_load_config_rejects_tagged_values_json_cannot_hold(tmp_path: Path, value: str) -> None:
    with pytest.raises(ConfigError, match=r"label: a \w+ value has no JSON form"):
        load_config(_write(tmp_path, f"label: {value}\n"), Knobs)


@pytest.mark.parametrize("tag", ["!!omap", "!!pairs"])
def test_load_config_rejects_yaml_1_1_lists_of_pairs(tmp_path: Path, tag: str) -> None:
    with pytest.raises(ConfigError, match=rf"invalid YAML: .*:{tag[2:]}'"):
        load_config(_write(tmp_path, f"label: {tag} [a: 1]\n"), Knobs)


@pytest.mark.parametrize("value", ["2026-12-20", "2026-13-45", "abc"])
def test_load_config_refuses_a_timestamp_tag_whatever_its_value(tmp_path: Path, value: str) -> None:
    path = _write(tmp_path, f"count: 1\nlabel: !!timestamp {value}\n")
    with pytest.raises(ConfigError) as caught:
        load_config(path, Knobs)
    message = str(caught.value)
    assert message.startswith(f"{path}: invalid YAML: ")
    assert "the tag 'tag:yaml.org,2002:timestamp'" in message
    assert "line 2, column 8" in message


@pytest.mark.parametrize(("value", "found"), [("abc", "scalar"), ("[a, b]", "sequence")])
def test_load_config_names_the_file_and_place_of_a_map_tag_on_something_else(
    tmp_path: Path, value: str, found: str
) -> None:
    path = _write(tmp_path, f"count: 1\nlabel: !!map {value}\n")
    with pytest.raises(ConfigError) as caught:
        load_config(path, Knobs)
    message = str(caught.value)
    assert message.startswith(f"{path}: invalid YAML: expected a mapping node, but found {found}\n")
    assert "line 2, column 8" in message


@pytest.mark.parametrize("code", ["00110000", "FFFFFFFF"])
def test_load_config_names_the_file_and_place_of_an_escape_code_for_no_character(
    tmp_path: Path, code: str
) -> None:
    path = _write(tmp_path, f'count: 1\nlabel: "a\\U{code}b"\n')
    with pytest.raises(ConfigError) as caught:
        load_config(path, Knobs)
    message = str(caught.value)
    assert message.startswith(f"{path}: invalid YAML: while scanning a double-quoted scalar\n")
    assert "line 2, column 8" in message  # the string
    assert f"escape code {code} is not a character (the last one is 0010FFFF)\n" in message
    assert "line 2, column 12" in message  # the code


@pytest.mark.parametrize(
    ("text", "start", "at"),
    [
        ("%YAML one\n---\nlabel: a\n", "line 1, column 1:", "line 1, column 7:"),
        ('count: 1\nlabel: "a\\q"\n', "line 2, column 8:", "line 2, column 11:"),
    ],
    ids=["version", "escape"],
)
def test_load_config_gives_where_a_malformed_version_or_escape_starts_and_fails(
    tmp_path: Path, text: str, start: str, at: str
) -> None:
    with pytest.raises(ConfigError, match="invalid YAML") as caught:
        load_config(_write(tmp_path, text), Knobs)
    assert start in str(caught.value)
    assert at in str(caught.value)


def test_load_config_reads_the_escape_code_of_the_last_character(tmp_path: Path) -> None:
    path = _write(tmp_path, 'label: "\\U0010FFFF"\n')
    assert load_config(path, Knobs) == Knobs(label="\U0010ffff")


@pytest.mark.parametrize(
    ("version", "column"),
    [("1." + "1" * 5000, 9), ("1" * 5000 + ".1", 7)],
    ids=["minor", "major"],
)
def test_load_config_names_the_file_of_a_yaml_version_that_is_too_long(
    tmp_path: Path, version: str, column: int
) -> None:
    path = _write(tmp_path, f"%YAML {version}\n---\nlabel: a\n")
    with pytest.raises(ConfigError) as caught:
        load_config(path, Knobs)
    message = str(caught.value)
    assert message.startswith(f"{path}: invalid YAML: while scanning a directive\n")
    assert "line 1, column 1:" in message
    assert "found a YAML version number that is too long\n" in message
    assert f"line 1, column {column}:" in message


def test_load_config_accepts_a_yaml_version_directive(tmp_path: Path) -> None:
    path = _write(tmp_path, "%YAML 1.2\n---\nlabel: a\n")
    assert load_config(path, Knobs) == Knobs(label="a")


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("nodes: [{}, {name: !!binary aGk=}]\n", "nodes.1.name: a bytes value has no JSON form"),
        ("nodes: [{1: x}]\n", "nodes.0: key 1 is not a string"),
        ("nodes: &a [{name: *a}]\n", "nodes.0.name: a value that contains itself"),
        ("1: x\n", "(top level): key 1 is not a string"),
    ],
)
def test_load_config_gives_the_dotted_location_of_data_json_cannot_hold(
    tmp_path: Path, text: str, problem: str
) -> None:
    with pytest.raises(ConfigError) as caught:
        load_config(_write(tmp_path, text), Cluster)
    assert caught.value.problems == [problem]


def test_load_config_lists_unknown_keys_in_file_order(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as caught:
        load_config(_write(tmp_path, "zeta: 1\nalpha: 2\nmid: 3\n"), Knobs)
    assert [p.split(":")[0] for p in caught.value.problems] == ["zeta", "alpha", "mid"]


class _Square(Contract):
    shape: Literal["square"]
    side: int


class _Circle(Contract):
    shape: Literal["circle"]
    radius: int


class _Drawing(Contract):
    shapes: tuple[Annotated[_Square | _Circle, Field(discriminator="shape")], ...]
    height: int = 1

    @model_validator(mode="after")
    def _drawn(self) -> Self:
        if self.height == 0:
            raise ValueError("a drawing has a height")
        return self


@pytest.mark.parametrize(
    ("text", "problems"),
    [
        ("shapes: []\nheight: 0\n", ["(top level): a drawing has a height"]),
        ("shapes: [{side: 1}]\n", ["shapes.0.shape: Field required"]),
        (
            "shapes: [{shape: oval}]\n",
            ["shapes.0.shape: Input should be one of 'square', 'circle'"],
        ),
        (
            "shapes: []\nheight: tall\nwidth: 1\n",
            [
                "height: Input should be a valid integer",
                "width: Extra inputs are not permitted",
            ],
        ),
    ],
)
def test_load_config_words_each_problem_without_its_librarys_terms(
    tmp_path: Path, text: str, problems: list[str]
) -> None:
    with pytest.raises(ConfigError) as caught:
        load_config(_write(tmp_path, text), _Drawing)
    assert caught.value.problems == problems


class _Limits(BaseModel):
    by_queue: dict[str, int]


def test_load_config_keeps_a_mapping_in_file_order(tmp_path: Path) -> None:
    limits = load_config(_write(tmp_path, "by_queue: {urgent: 1, batch: 2}\n"), _Limits)
    assert list(limits.by_queue) == ["urgent", "batch"]


def test_load_config_is_strict_for_a_schema_that_is_not(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"by_queue\.urgent: "):
        load_config(_write(tmp_path, "by_queue: {urgent: '1'}\n"), _Limits)


def test_load_config_rejects_a_value_that_contains_itself(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="contains itself"):
        load_config(_write(tmp_path, "label: &a [*a]\n"), Knobs)


_YAML11_BREAKS = [("\x85", "U+0085 (NEL)"), ("\u2028", "U+2028 (LS)"), ("\u2029", "U+2029 (PS)")]
_ESCAPES = [("\x85", "\\N"), ("\u2028", "\\L"), ("\u2029", "\\P")]


@pytest.mark.parametrize(("char", "named"), _YAML11_BREAKS)
@pytest.mark.parametrize(
    ("text", "where"),
    [
        ('count: 1\nlabel: "a{}b"\n', "line 2, column 10"),
        ("label: 'a{}b'\n", "line 1, column 10"),
        ("label: a{}b\n", "line 1, column 9"),
        ("label: a  # {}\n", "line 1, column 13"),
    ],
)
def test_load_config_refuses_a_character_yaml_1_1_reads_as_a_line_break(
    tmp_path: Path, char: str, named: str, text: str, where: str
) -> None:
    with pytest.raises(ConfigError) as caught:
        load_config(_write(tmp_path, text.format(char)), Knobs)
    assert caught.value.problems == [
        f"{where}: {named} would be read as a line break (remove it, or write the escape "
        f"{dict(_ESCAPES)[char]} in a double-quoted string)"
    ]


def _break_problem(where: str, char: str) -> str:
    return (
        f"{where}: {dict(_YAML11_BREAKS)[char]} would be read as a line break (remove it, or "
        f"write the escape {dict(_ESCAPES)[char]} in a double-quoted string)"
    )


def test_load_config_lists_every_line_break_character_in_file_order(tmp_path: Path) -> None:
    text = 'label: "a\u2029b\x85c"  # \u2028\ncount: 1\nnote: "\x85"\n'
    with pytest.raises(ConfigError) as caught:
        load_config(_write(tmp_path, text), Knobs)
    assert caught.value.problems == [
        _break_problem("line 1, column 10", "\u2029"),
        _break_problem("line 1, column 12", "\x85"),
        _break_problem("line 1, column 19", "\u2028"),
        _break_problem("line 3, column 8", "\x85"),
    ]


def test_load_config_separates_each_line_break_character_in_the_message(tmp_path: Path) -> None:
    path = _write(tmp_path, 'label: "\x85\u2029"\n')
    with pytest.raises(ConfigError) as caught:
        load_config(path, Knobs)
    first = _break_problem("line 1, column 9", "\x85")
    assert str(caught.value).split("; ") == [
        f"{path}: {first}",
        _break_problem("line 1, column 10", "\u2029"),
    ]


@pytest.mark.parametrize(("count", "rest"), [(10, None), (11, "and 1 more"), (13, "and 3 more")])
def test_load_config_lists_ten_line_break_characters_and_counts_the_rest(
    tmp_path: Path, count: int, rest: str | None
) -> None:
    text = "".join(f'k{i}: "\u2028"\n' for i in range(count))
    with pytest.raises(ConfigError) as caught:
        load_config(_write(tmp_path, text), Knobs)
    listed = [_break_problem(f"line {i + 1}, column 6", "\u2028") for i in range(10)]
    noun = "character" if rest == "and 1 more" else "characters"
    counted = [f"{rest} U+0085, U+2028 or U+2029 {noun}"] if rest else []
    assert caught.value.problems == listed + counted


@pytest.mark.parametrize("newline", ["\r\n", "\r"])
def test_load_config_counts_lines_and_columns_across_line_endings(
    tmp_path: Path, newline: str
) -> None:
    path = tmp_path / "cluster.yaml"
    path.write_bytes(f'count: 1{newline}label: "a\x85b"{newline}'.encode())
    with pytest.raises(ConfigError, match=r": line 2, column 10: U\+0085 \(NEL\)"):
        load_config(path, Knobs)


def test_load_config_does_not_count_a_byte_order_mark_as_a_column(tmp_path: Path) -> None:
    path = tmp_path / "cluster.yaml"
    path.write_bytes(b"\xef\xbb\xbf" + 'label: "a\x85b"\n'.encode())
    with pytest.raises(ConfigError, match=r": line 1, column 10: U\+0085 \(NEL\)"):
        load_config(path, Knobs)


@pytest.mark.parametrize(
    ("char", "escape"), [*_ESCAPES, ("\x85", "\\x85"), ("\u2028", "\\u2028"), ("\u2029", "\\u2029")]
)
def test_load_config_reads_line_break_characters_written_as_escapes(
    tmp_path: Path, char: str, escape: str
) -> None:
    assert load_config(_write(tmp_path, f'label: "a{escape}b"\n'), Knobs) == Knobs(
        label=f"a{char}b"
    )


@pytest.mark.parametrize(
    "number",
    ["9" * 4301, "-" + "9" * 4301, "9" * 5000, "0x" + "f" * 5000],
    ids=["4301-digits", "negative", "5000-digits", "hex"],
)
def test_load_config_names_the_file_and_line_of_an_integer_that_is_too_long(
    tmp_path: Path, number: str
) -> None:
    path = _write(tmp_path, f"label: a\ncount: {number}\n")
    with pytest.raises(ConfigError) as caught:
        load_config(path, Knobs)
    message = str(caught.value)
    assert message.startswith(f"{path}: invalid YAML: an integer has more than 4300 digits\n")
    assert "line 2, column 8" in message


@pytest.mark.parametrize("number", ["9" * 4300, "0x" + "f" * 3500], ids=["decimal", "hex"])
def test_load_config_reads_an_integer_within_the_length_limit(tmp_path: Path, number: str) -> None:
    assert load_config(_write(tmp_path, f"count: {number}\n"), Knobs).count == int(number, 0)


@pytest.mark.parametrize(
    "text",
    [
        "label: " + "[" * 2000 + "]" * 2000 + "\n",
        "label: " + "{a: " * 2000 + "1" + "}" * 2000 + "\n",
        "k0: &k0 [1]\n" + "".join(f"k{i}: &k{i} [*k{i - 1}]\n" for i in range(1, 2000)),
    ],
    ids=["lists", "mappings", "aliases"],
)
def test_load_config_names_a_file_that_is_nested_too_deeply(tmp_path: Path, text: str) -> None:
    path = _write(tmp_path, text)
    with pytest.raises(ConfigError) as caught:
        load_config(path, Knobs)
    assert str(caught.value) == f"{path}: nested too deeply"
