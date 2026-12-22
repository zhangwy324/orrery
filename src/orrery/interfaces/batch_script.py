"""Reading a Slurm-style batch script into a training job request.

The script is parsed, never run by a shell. What it accepts means what it means to Slurm's
``sbatch``; what it does not support, it refuses rather than ignores::

    #!/bin/bash
    #SBATCH --nodes=16
    #SBATCH --gpus-per-node=8
    #SBATCH --time=2-00:00:00
    orrery job request.yaml
"""

import math
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from orrery.common import (
    ConfigError,
    Contract,
    Provenance,
    TrainingJobRequest,
    TrainingTargetRequest,
    Unit,
    Value,
    convert,
    load_config,
)


class BatchScriptError(ValueError):
    """A batch script that cannot be read or is refused. Its text is written for the user."""


def read_batch_script(script: str | Path) -> TrainingJobRequest:
    """The request a batch script makes: its request file, with its directives merged in.

    Like ``sbatch``, it needs a ``#!`` first line, and reads the ``#SBATCH`` lines above the
    first command; below it they are comments, as is any line where ``#SBATCH`` is not at the
    very start. A directive given twice takes its last value. The directives are
    ``--nodes`` (``-N``), ``--gpus-per-node`` and ``--time`` (``-t``), which set the target's
    ``nodes``, ``accelerators_per_node`` and ``time_limit``. A time is rounded up to a whole
    minute; zero or ``UNLIMITED`` means no limit, which leaves ``time_limit`` unset, since no
    partition has a limit of its own yet.

    The one command is ``orrery job <request.yaml>``. A relative path starts from the current
    directory, where ``sbatch`` would run the script, not from the script's own. The file is
    a ``TrainingJobRequest``. It may set what a directive sets only to the same value (for a
    time, the same duration as the directive before rounding), and is then kept as it is.

    Unlike ``sbatch``, it accepts Windows line ends and a UTF-8 byte order mark.

    Raises ``BatchScriptError``, naming the script and, where one is at fault, the line.
    """
    script = Path(script)
    lines = _read_lines(script)
    directives: dict[str, _Directive] = {}
    command: tuple[int, Path] | None = None
    number = 0
    try:
        for number, line in enumerate(lines, start=1):
            if command is None and line.startswith(_DIRECTIVE):
                for directive in _parse_directives(number, line.removeprefix(_DIRECTIVE)):
                    directives[directive.field] = directive
            elif line.startswith(_TRANSLATED) or (command is None and line.startswith(_OLD_NAME)):
                raise _Refused(f"only {_DIRECTIVE} directives are supported, found {line!r}")
            elif words := _split_command(line):
                if command is not None:
                    raise _Refused(f"a second command: a script holds one, {_COMMAND}")
                command = number, _request_path(words, line)
        if command is None:
            raise BatchScriptError(f"{script}: no command: a script needs one, {_COMMAND}")
        number, path = command
        request = load_config(path, TrainingJobRequest)
        target = request.target
        for directive in directives.values():
            number = directive.line
            target = _merge(target, directive, path)
    except (_Refused, ConfigError) as e:
        raise BatchScriptError(f"{script}: line {number}: {e}") from e
    return _with(request, "target", target)


_COMMAND = "`orrery job <request.yaml>`"
_DIRECTIVE = "#SBATCH"
_OLD_NAME = "#SLURM"  # sbatch still reads it, as it does #SBATCH
_TRANSLATED = ("#PBS", "#BSUB")  # sbatch reads these below the command too
_SPACE = " \t\r\v\f"  # what sbatch takes for white space, so not Unicode's
_BLANK = " \t"  # what separates a shell's words


class _Refused(ValueError):
    """What is wrong with the line being read."""


def _read_lines(script: Path) -> list[str]:
    try:
        text = script.read_bytes().decode("utf-8-sig")
    except OSError as e:
        raise BatchScriptError(f"{script}: cannot read: {e.strerror or e}") from e
    except UnicodeDecodeError as e:
        raise BatchScriptError(f"{script}: not UTF-8 text: {e.reason} at byte {e.start}") from e
    # Only \n ends a line: str.splitlines() also breaks at characters sbatch reads through.
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    for number, line in enumerate(lines, start=1):
        if "\0" in line:
            raise BatchScriptError(f"{script}: line {number}: holds a NUL character")
    if not lines[0].startswith("#!"):
        raise BatchScriptError(
            f"{script}: line 1: a batch script starts with #! and an interpreter, "
            "such as #!/bin/bash"
        )
    return lines


@dataclass(frozen=True)
class _Directive:
    line: int
    text: str
    """The option as the script writes it."""
    field: str
    """The ``TrainingTargetRequest`` field it sets."""
    value: int | None
    """A count, or a time in seconds before rounding; None for no time limit."""


def _parse_directives(number: int, text: str) -> list[_Directive]:
    """The options on one ``#SBATCH`` line, whose text after that word is ``text``."""
    lexer = shlex.shlex(text, posix=True)  # quotes and # comments, as sbatch reads them
    lexer.whitespace = _SPACE
    lexer.whitespace_split = True
    try:
        words = list(lexer)
    except ValueError as e:
        raise _Refused(f"{e} in {_DIRECTIVE}{text}") from e
    directives: list[_Directive] = []
    rest = iter(words)
    for word in rest:
        if word.startswith("--"):
            name, attached, value = word.partition("=")
        else:
            name, value = word[:2], word[2:]
            attached = value
        if name not in _OPTIONS:
            raise _Refused(
                f"{word!r} is not supported: a script may set only --nodes, --gpus-per-node "
                "and --time"
            )
        written = word
        if not attached:
            following = next(rest, None)
            if following is None:
                raise _Refused(f"{name} needs a value on the same line")
            value = following
            written = f"{word} {value}"
        field, parse = _OPTIONS[name]
        directives.append(_Directive(number, written, field, parse(name, value)))
    return directives


def _parse_count(name: str, text: str) -> int:
    if not re.fullmatch(r"0*[1-9][0-9]{0,8}", text):
        raise _Refused(
            f"{name} takes one whole number from 1 to 999999999, not {text!r} (ranges, lists, "
            "suffixes and GPU types are not supported)"
        )
    return int(text)


# Each of sbatch's formats, with a group for every part it has. No part has an upper limit
# but its length: 90:00 is 90 minutes, and 1-30 is 54 hours.
_TIME_FORMATS = tuple(
    re.compile(pattern.replace("N", "[0-9]{1,9}"))
    for pattern in (
        r"(?P<minutes>N)(:(?P<seconds>N))?",
        r"(?P<hours>N):(?P<minutes>N):(?P<seconds>N)",
        r"(?P<days>N)-(?P<hours>N)(:(?P<minutes>N)(:(?P<seconds>N))?)?",
    )
)
_SECONDS_PER = {"days": 86400, "hours": 3600, "minutes": 60, "seconds": 1}


def _parse_time(name: str, text: str) -> int | None:
    """The seconds ``text`` gives, or None for no limit."""
    if text.upper() in ("UNLIMITED", "INFINITE", "-1"):
        return None
    for time_format in _TIME_FORMATS:
        if found := time_format.fullmatch(text):
            parts = found.groupdict(default="0")
            return sum(int(count) * _SECONDS_PER[part] for part, count in parts.items()) or None
    raise _Refused(
        f"{name} takes minutes, minutes:seconds, hours:minutes:seconds, days-hours, "
        f"days-hours:minutes, days-hours:minutes:seconds or UNLIMITED, not {text!r}"
    )


_OPTIONS: dict[str, tuple[str, Callable[[str, str], int | None]]] = {
    "--nodes": ("nodes", _parse_count),
    "-N": ("nodes", _parse_count),
    "--gpus-per-node": ("accelerators_per_node", _parse_count),
    "--time": ("time_limit", _parse_time),
    "-t": ("time_limit", _parse_time),
}


# A word that means the same to a shell as it does here: quoted parts, and characters that
# no shell expands or acts on.
_WORD = re.compile(r"""(?:'[^']*'|"[^"\\$`]*"|[^ \t\r\v\f'"\\$`|&;<>()*?\[\]{}~])+""")
_QUOTED = re.compile(r"""'([^']*)'|"([^"]*)\"""")


def _split_command(line: str) -> list[str]:
    """The words of a command line; none if it is blank or a comment."""
    words: list[str] = []
    rest = line.strip(_BLANK)
    while rest and not rest.startswith("#"):
        found = _WORD.match(rest)
        end = found.end() if found else 0
        if end < len(rest) and rest[end] not in _BLANK:
            raise _Refused(
                f"cannot read {rest[end:]!r}: the script is not run by a shell, so put a path "
                "with special characters in single quotes, and write \\ as / or in single quotes"
            )
        words.append(_QUOTED.sub(lambda quoted: quoted[1] or quoted[2] or "", rest[:end]))
        rest = rest[end:].lstrip(_BLANK)
    return words


def _request_path(words: list[str], line: str) -> Path:
    match words:
        case ["orrery", "job", path] if path and not path.startswith("-"):
            return Path(path).absolute()  # so that an error shows where it was looked for
        case _:
            raise _Refused(f"the only command a script may hold is {_COMMAND}, found {line!r}")


def _merge(
    target: TrainingTargetRequest, directive: _Directive, path: Path
) -> TrainingTargetRequest:
    """``target``, from the request file at ``path``, with ``directive`` applied."""
    wanted = directive.value
    current: int | Value | None = getattr(target, directive.field)
    if current is None:
        if wanted is None:
            return target
        value = wanted if directive.field != "time_limit" else _whole_minutes(wanted)
        try:
            return _with(target, directive.field, value)
        except ValidationError as e:
            problem = e.errors()[0]["msg"].removeprefix("Value error, ")
            raise _Refused(f"{directive.text} does not fit {path}: {problem}") from e
    if isinstance(current, Value):
        seconds = convert(current.magnitude, current.unit, Unit.S)
        agrees = wanted is not None and math.isclose(seconds, wanted)
        theirs = f"{current.magnitude} {current.unit}"
        ours = "no limit"
        if wanted is not None:
            ours = f"{convert(wanted, Unit.S, current.unit)} {current.unit}"
    else:
        agrees, theirs, ours = current == wanted, str(current), str(wanted)
    if agrees:
        return target
    raise _Refused(
        f"{directive.text} ({ours}) disagrees with target.{directive.field} ({theirs}) in "
        f"{path}: make them the same, or remove one"
    )


def _with[C: Contract](contract: C, field: str, value: object) -> C:
    """``contract`` with one field set, checked again as a whole."""
    fields = {name: getattr(contract, name) for name in contract.model_fields_set}
    return type(contract).model_validate({**fields, field: value})


def _whole_minutes(seconds: int) -> Value:
    return Value(magnitude=math.ceil(seconds / 60), unit=Unit.MIN, provenance=Provenance.ASSUMED)
