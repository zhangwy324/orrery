from pathlib import Path

import pytest

from orrery.common import (
    Provenance,
    TrainingJobRequest,
    TrainingTargetRequest,
    Unit,
    Value,
    fixtures,
)
from orrery.interfaces.batch_script import BatchScriptError, read_batch_script

PRESET = "target:\n  preset: large-dense-multi-rack\n"
JOB = "orrery job request.yaml"


@pytest.fixture(autouse=True)
def in_a_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    Path("request.yaml").write_text(PRESET, encoding="utf-8")


def _script(*lines: str, shebang: str = "#!/bin/bash") -> Path:
    path = Path("job.sh")
    path.write_bytes("\n".join([shebang, *lines, ""]).encode())
    return path


def _target(*lines: str) -> TrainingTargetRequest:
    return read_batch_script(_script(*lines)).target


def _refusal(*lines: str) -> str:
    with pytest.raises(BatchScriptError) as caught:
        read_batch_script(_script(*lines))
    return str(caught.value)


def _minutes(count: int) -> Value:
    return Value(magnitude=count, unit=Unit.MIN, provenance=Provenance.ASSUMED)


def _request_file(*target: str) -> None:
    text = "\n".join(["target:", *(f"  {line}" for line in target)])
    Path("request.yaml").write_text(text, encoding="utf-8")


def _time_limit(magnitude: float, unit: str) -> str:
    return f"time_limit: {{magnitude: {magnitude}, unit: {unit}, provenance: assumed}}"


def test_script_without_directives_gives_the_request_file_unchanged() -> None:
    assert read_batch_script(_script(JOB)) == TrainingJobRequest(
        target=TrainingTargetRequest(preset="large-dense-multi-rack")
    )


def test_directives_are_merged_into_the_request_file() -> None:
    Path("request.yaml").write_text(PRESET + "fidelity: real\nseed: 7\n", encoding="utf-8")
    script = _script(
        "#SBATCH --nodes=16", "#SBATCH --gpus-per-node=8", "#SBATCH --time=2-00:00:00", JOB
    )
    request = read_batch_script(str(script))
    assert request.target == TrainingTargetRequest(
        preset="large-dense-multi-rack",
        nodes=16,
        accelerators_per_node=8,
        time_limit=_minutes(2880),
    )
    assert (request.fidelity, request.seed) == ("real", 7)


@pytest.mark.parametrize(
    "line",
    [
        "#SBATCH --nodes=16 --gpus-per-node=8 --time=10",
        "#SBATCH --nodes 16 --gpus-per-node 8 --time 10",
        "#SBATCH -N16 --gpus-per-node=8 -t10",
        "#SBATCH -N 16 --gpus-per-node 8 -t 10",
        "#SBATCH--nodes=16\t--gpus-per-node='8' \"--time=10\"  ",
        "#SBATCH --nodes=16 --gpus-per-node=8 --time=10 # --nodes=2",
        "#SBATCH --nodes=16 --gpus-per-node=8 --time=10# --nodes=2",
        "#SBATCH\v--nodes=016\f\r--gpus-per-node=8 --time=10",
    ],
)
def test_directive_spellings_sbatch_accepts(line: str) -> None:
    target = _target(line, JOB)
    assert (target.nodes, target.accelerators_per_node) == (16, 8)
    assert target.time_limit == _minutes(10)


@pytest.mark.parametrize(
    "line",
    ["##SBATCH --nodes=2", "# SBATCH --nodes=2", " #SBATCH --nodes=2", "#sbatch --nodes=2"],
)
def test_lines_sbatch_takes_for_comments_set_nothing(line: str) -> None:
    assert _target(line, JOB).nodes is None


def test_directives_are_read_through_blank_lines_and_comments_up_to_the_command() -> None:
    target = _target(
        "", " \t", "# a comment", "  # an indented one", "#SBATCH", "#SBATCH --nodes=16",
        f"  {JOB}  # the job", "", "# done", "#SBATCH --nodes=2 --partition=x", "#SLURM x",
    )  # fmt: skip
    assert target.nodes == 16


def test_the_last_of_a_repeated_directive_counts() -> None:
    target = _target(
        "#SBATCH --nodes=2 -N4", "#SBATCH --time=5", "#SBATCH --nodes=16 --time=0", JOB
    )
    assert (target.nodes, target.time_limit) == (16, None)


@pytest.mark.parametrize(
    ("text", "minutes"),
    [
        ("90", 90),
        ("90:00", 90),
        ("1:30", 2),  # seconds are rounded up to the next minute
        ("0:01", 1),
        ("0:60", 1),
        ("24:00:00", 1440),
        ("01:02:03", 63),
        ("1-0", 1440),
        ("1-30", 54 * 60),
        ("2-03:04", 2 * 1440 + 3 * 60 + 4),
        ("2-03:04:05", 2 * 1440 + 3 * 60 + 5),
        ("1400-00:00:00", 1400 * 1440),
    ],
)
def test_every_sbatch_time_format(text: str, minutes: int) -> None:
    assert _target(f"#SBATCH --time={text}", JOB).time_limit == _minutes(minutes)


@pytest.mark.parametrize(
    "text", ["0", "0:00", "00:00:00", "0-0", "UNLIMITED", "unlimited", "Infinite", "-1"]
)
def test_time_of_zero_or_unlimited_means_no_limit(text: str) -> None:
    assert _target(f"#SBATCH --time {text}", JOB).time_limit is None


@pytest.mark.parametrize(
    "text",
    ["", "x", "1h", "1.5", "+5", "1:2:3:4", "1-2:3:4:5", "1-", "-5", "1:", "1-2-3", "٣", "1" * 10],
)
def test_other_times_are_refused(text: str) -> None:
    message = _refusal("#SBATCH --nodes=16", f"#SBATCH --time={text}", JOB)
    assert message.startswith("job.sh: line 3: --time takes minutes, ")
    assert message.endswith(f"not {text!r}")


@pytest.mark.parametrize("option", ["--nodes", "--gpus-per-node", "-N"])
@pytest.mark.parametrize(
    "text", ["0", "-4", "+4", "4-8", "1,2", "4k", "a100:8", "8.0", "x", "٤", "1000000000"]
)
def test_counts_are_one_positive_whole_number(option: str, text: str) -> None:
    message = _refusal(f"#SBATCH {option} {text}", JOB)
    assert message.startswith(f"job.sh: line 2: {option} takes one whole number from 1 to 9")
    assert f"not {text!r}" in message


def test_the_largest_count_is_read() -> None:
    assert _target("#SBATCH --nodes=999999999", JOB).nodes == 999_999_999


@pytest.mark.parametrize(
    "word",
    ["--partition=gpu", "-p", "--nodelist=n1", "--node=4", "--nodes-x=4", "--", "4", "hetjob", ":"],
)
def test_unknown_directives_are_refused_by_name(word: str) -> None:
    message = _refusal("#SBATCH --nodes=16", f"#SBATCH --time=5 {word}", JOB)
    assert message.startswith(f"job.sh: line 3: {word!r} is not supported: ")


@pytest.mark.parametrize("option", ["--nodes", "--gpus-per-node", "--time", "-N", "-t"])
def test_directive_without_a_value_is_refused(option: str) -> None:
    message = _refusal(f"#SBATCH {option}", "#SBATCH 4", JOB)
    assert message == f"job.sh: line 2: {option} needs a value on the same line"


def test_directive_with_an_unclosed_quote_is_refused() -> None:
    message = _refusal("#SBATCH --nodes='4", JOB)
    assert message == "job.sh: line 2: No closing quotation in #SBATCH --nodes='4"


@pytest.mark.parametrize("line", ["#SLURM --nodes=4", "#PBS -l nodes=4", "#BSUB -n 4"])
def test_directives_sbatch_would_translate_are_refused(line: str) -> None:
    message = _refusal(line, JOB)
    assert message == f"job.sh: line 2: only #SBATCH directives are supported, found {line!r}"


@pytest.mark.parametrize("line", ["#PBS -l nodes=4", "#BSUB -n 4"])
def test_directives_sbatch_would_translate_below_the_command_are_refused(line: str) -> None:
    message = _refusal(JOB, line)
    assert message == f"job.sh: line 3: only #SBATCH directives are supported, found {line!r}"


@pytest.mark.parametrize("quote", ["'", '"'])
def test_quoted_path_may_hold_special_characters(quote: str) -> None:
    Path("my (new) #1.yaml").write_text(PRESET, encoding="utf-8")
    assert _target(f"orrery  job\t{quote}my (new) #1.yaml{quote}").preset is not None


def test_hash_inside_a_path_is_part_of_it() -> None:
    Path("run#1.yaml").write_text("target: {nodes: 3}", encoding="utf-8")
    assert _target("orrery job run#1.yaml").nodes == 3


def test_absolute_path_is_read(tmp_path: Path) -> None:
    path = tmp_path / "elsewhere" / "request.yaml"
    path.parent.mkdir()
    path.write_text("target: {nodes: 3}", encoding="utf-8")
    assert _target(f"orrery job '{path}'").nodes == 3
    assert _target(f"orrery job '{path.as_posix()}'").nodes == 3


def test_relative_path_starts_from_the_current_directory_not_the_scripts(tmp_path: Path) -> None:
    folder = tmp_path / "scripts"
    folder.mkdir()
    (folder / "request.yaml").write_text("target: {nodes: 3}", encoding="utf-8")
    script = _script(JOB).rename(folder / "job.sh")
    assert read_batch_script(script).target.preset == "large-dense-multi-rack"


@pytest.mark.parametrize(
    "line",
    [
        "orrery job",
        "orrery job request.yaml other.yaml",
        "orrery job --wait",
        "orrery job ''",
        "orrery plan request.yaml",
        "srun orrery job request.yaml",
        "module load cuda",
        "\u00a0orrery job request.yaml",  # not white space to a shell, so part of the word
        "orrery \u00a0job request.yaml",
    ],
)
def test_other_commands_are_refused(line: str) -> None:
    message = _refusal("", line)
    assert message == (
        "job.sh: line 3: the only command a script may hold is `orrery job <request.yaml>`, "
        f"found {line!r}"
    )


@pytest.mark.parametrize(
    ("line", "unread"),
    [
        ("orrery job $REQUEST", "$REQUEST"),
        ('orrery job "$REQUEST"', '"$REQUEST"'),
        ('orrery job "`x`"', '"`x`"'),
        ("orrery job ~/request.yaml", "~/request.yaml"),
        ("orrery job request.yaml; ls", "; ls"),
        ("orrery job request.yaml && ls", "&& ls"),
        ("orrery job request.yaml > log", "> log"),
        ("orrery job *.yaml", "*.yaml"),
        ("orrery job configs\\request.yaml", "\\request.yaml"),
        ('orrery job "configs\\request.yaml"', '"configs\\request.yaml"'),
        ("orrery job \\", "\\"),
        ("orrery job 'request.yaml", "'request.yaml"),
    ],
)
def test_what_needs_a_shell_is_refused(line: str, unread: str) -> None:
    assert _refusal(line).startswith(f"job.sh: line 2: cannot read {unread!r}: ")


@pytest.mark.parametrize("character", "\r\v\f\\$`|&;<>()*?[]{}~")
def test_characters_a_shell_acts_on_and_odd_white_space_are_refused_unquoted(
    character: str,
) -> None:
    message = _refusal(f"orrery job a{character}b.yaml")
    assert message.startswith(f"job.sh: line 2: cannot read {character + 'b.yaml'!r}: ")


def test_second_command_is_refused() -> None:
    message = _refusal(JOB, "", JOB)
    assert message.startswith("job.sh: line 4: a second command: ")


def test_script_without_a_command_is_refused() -> None:
    message = _refusal("#SBATCH --nodes=16", "# orrery job request.yaml")
    assert message.startswith("job.sh: no command: ")


@pytest.mark.parametrize("first", ["", " #!/bin/bash", "#SBATCH --nodes=16", JOB])
def test_script_without_a_shebang_is_refused(first: str) -> None:
    with pytest.raises(BatchScriptError, match=r"^job\.sh: line 1: .* starts with #! "):
        read_batch_script(_script(JOB, shebang=first))


def test_windows_line_ends_and_byte_order_mark_are_accepted() -> None:
    script = Path("job.sh")
    text = f"#!/bin/bash\r\n#SBATCH --nodes=16\r\n\r\n{JOB}\r\n"
    script.write_bytes(b"\xef\xbb\xbf" + text.encode())
    Path("request.yaml").write_bytes(b"\xef\xbb\xbf" + PRESET.replace("\n", "\r\n").encode())
    assert read_batch_script(script).target == TrainingTargetRequest(
        preset="large-dense-multi-rack", nodes=16
    )
    script.write_bytes(text.replace(JOB, "ls").encode())
    with pytest.raises(BatchScriptError, match=r"^job\.sh: line 4: .* found 'ls'$"):
        read_batch_script(script)


def test_only_a_line_feed_ends_a_line() -> None:
    assert _target("# one\u2028#SBATCH --nodes=2\x0b#SBATCH --nodes=2", JOB).nodes is None


def test_unreadable_scripts_are_refused(tmp_path: Path) -> None:
    with pytest.raises(BatchScriptError, match=r"^none\.sh: cannot read: No such file"):
        read_batch_script("none.sh")
    script = Path("job.sh")
    script.write_bytes(b"#!/bin/sh\n\xff")
    with pytest.raises(BatchScriptError, match=r"^job\.sh: not UTF-8 text: .* at byte 10$"):
        read_batch_script(script)
    assert _refusal("# a\0b", JOB) == "job.sh: line 2: holds a NUL character"


def test_request_file_problems_name_the_command_line_and_the_file(tmp_path: Path) -> None:
    message = _refusal("#SBATCH --nodes=16", "orrery job none.yaml")
    assert message.startswith(f"job.sh: line 3: {tmp_path / 'none.yaml'}: cannot read: ")
    _request_file("nodes: many")
    message = _refusal("#SBATCH --nodes=16", JOB)
    assert message.startswith(f"job.sh: line 3: {tmp_path / 'request.yaml'}: target.nodes: ")


def test_equal_values_agree_and_the_request_file_keeps_its_own() -> None:
    _request_file("nodes: 16", "accelerators_per_node: 8", _time_limit(1, "d"))
    target = _target("#SBATCH --nodes=16 --gpus-per-node=8 --time=24:00:00", JOB)
    assert target == TrainingTargetRequest(
        nodes=16,
        accelerators_per_node=8,
        time_limit=Value(magnitude=1, unit=Unit.D, provenance=Provenance.ASSUMED),
    )


@pytest.mark.parametrize(
    ("magnitude", "unit", "text"),
    [(90, "s", "1:30"), (0.7, "h", "42"), (1.1, "d", "26:24:00")],
)
def test_durations_agree_before_rounding_to_minutes(magnitude: float, unit: str, text: str) -> None:
    _request_file(_time_limit(magnitude, unit))
    limit = _target(f"#SBATCH --time={text}", JOB).time_limit
    assert limit is not None
    assert (limit.magnitude, limit.unit) == (magnitude, unit)


@pytest.mark.parametrize(
    ("setting", "directive", "ours", "theirs"),
    [
        ("nodes: 8", "--nodes=16", "16", "target.nodes (8)"),
        ("nodes: 8", "-N 16", "16", "target.nodes (8)"),
        ("accelerators_per_node: 4", "--gpus-per-node=8", "8", "target.accelerators_per_node (4)"),
        (_time_limit(2, "d"), "--time=24:00:00", "1.0 d", "target.time_limit (2.0 d)"),
        (_time_limit(2, "min"), "--time=1:30", "1.5 min", "target.time_limit (2.0 min)"),
        (_time_limit(2, "d"), "--time=0", "no limit", "target.time_limit (2.0 d)"),
    ],
)
def test_different_values_are_refused_naming_both(
    tmp_path: Path, setting: str, directive: str, ours: str, theirs: str
) -> None:
    _request_file(setting)
    message = _refusal("", f"#SBATCH {directive}", JOB)
    assert message == (
        f"job.sh: line 3: {directive} ({ours}) disagrees with {theirs} in "
        f"{tmp_path / 'request.yaml'}: make them the same, or remove one"
    )


def test_directive_that_does_not_fit_the_requests_cluster_is_refused(tmp_path: Path) -> None:
    cluster = fixtures.multi_rack_cluster()
    _request_file(f"cluster: {cluster.model_dump_json()}")
    too_many = cluster.node_count + 1
    message = _refusal("#SBATCH --gpus-per-node=1", f"#SBATCH --nodes={too_many}", JOB)
    assert message == (
        f"job.sh: line 3: --nodes={too_many} does not fit {tmp_path / 'request.yaml'}: "
        f"{too_many} nodes asked of a cluster of {cluster.node_count}"
    )
