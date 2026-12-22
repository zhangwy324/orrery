"""Loading YAML config files into strictly parsed schemas."""

import json
import math
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any, NoReturn, cast

import yaml
from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorDetails
from yaml.scanner import ScannerError

from orrery.common.core.frozenjson import NotJsonError, freeze_json


class ConfigError(ValueError):
    """A config or result file that cannot be read, parsed or validated.

    ``problems`` says what is wrong in words for the person whose file it is.
    """

    def __init__(self, path: Path, problems: list[str]) -> None:
        self.path = path
        self.problems = problems
        super().__init__(f"{path}: " + "; ".join(problems))

    @classmethod
    def unreadable(cls, path: Path, error: OSError | UnicodeDecodeError) -> "ConfigError":
        """The error for a file that ``error`` stopped from being read as UTF-8 text."""
        if isinstance(error, UnicodeDecodeError):
            return cls(path, [f"not UTF-8 text: {error.reason} at byte {error.start}"])
        return cls(path, [f"cannot read: {error.strerror or error}"])

    @classmethod
    def invalid(cls, path: Path, error: ValidationError, line: int | None = None) -> "ConfigError":
        """The error for data in ``path`` that failed its schema: one problem per field.

        Each names the field by its dotted location. In a file with one JSON value per
        line, ``line`` is the number of the line that failed, and each names that too.
        """
        problems = _merge_enum_unions(error.errors())
        return cls(path, [_describe(problem, line) for problem in problems])

    def __reduce__(self) -> tuple[type["ConfigError"], tuple[Path, list[str]]]:
        return (ConfigError, (self.path, self.problems))


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML's safe loader, with YAML 1.2 core-schema scalars and no repeated keys.

    A key repeated in one mapping is an error. Merge keys (``<<: *anchor``) still work, and
    a key written out overrides a merged one. Plain scalars resolve by the YAML 1.2 core
    schema, not PyYAML's YAML 1.1 rules: only ``true`` and ``false`` are booleans (``yes``,
    ``on`` are strings), there are no sexagesimal numbers (``1:30`` is a string) or
    timestamps, and ``1e3`` is a float. A decimal with a leading zero (``010``: 8 in YAML
    1.1, 10 in 1.2) stays a string, so a numeric field rejects it rather than guess.
    """

    yaml_implicit_resolvers: dict[Any, Any] = {}  # noqa: RUF012  (PyYAML's own class table)

    # PyYAML's scanner lets int() and chr() raise a bare ValueError in these two methods.

    def scan_yaml_directive_number(self, start_mark: yaml.Mark) -> int:
        try:
            return super().scan_yaml_directive_number(start_mark)  # pyright: ignore[reportUnknownMemberType]
        except ValueError as e:
            raise ScannerError(
                "while scanning a directive",
                start_mark,
                "found a YAML version number that is too long",
                self.get_mark(),
            ) from e

    def scan_flow_scalar_non_spaces(self, double: bool, start_mark: yaml.Mark) -> list[str]:
        try:
            return super().scan_flow_scalar_non_spaces(double, start_mark)  # pyright: ignore[reportUnknownMemberType]
        except ValueError as e:
            code = str(self.prefix(8))  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            raise ScannerError(
                "while scanning a double-quoted scalar",
                start_mark,
                f"escape code {code} is not a character (the last one is 0010FFFF)",
                self.get_mark(),
            ) from e


_MERGE_TAG = "tag:yaml.org,2002:merge"


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.Node) -> dict[Any, Any]:
    if isinstance(node, yaml.MappingNode):  # construct_mapping refuses a !!map tag on another node
        _check_keys(loader, node, set())
    return loader.construct_mapping(node)  # pyright: ignore[reportArgumentType]


def _check_keys(loader: yaml.SafeLoader, node: yaml.MappingNode, visited: set[int]) -> None:
    """Raise if ``node`` repeats a key, or a mapping merged into it in place does."""
    if id(node) in visited:  # a mapping that merges itself through an alias
        return
    visited.add(id(node))
    seen: set[Any] = set()
    merges = 0
    for key_node, value_node in node.value:
        if key_node.tag == _MERGE_TAG:
            merges += 1
            if merges > 1:
                _key_error(node, key_node, "found duplicate key '<<'")
            # A mapping written in place after << is flattened without its own constructor.
            merged = value_node.value if isinstance(value_node, yaml.SequenceNode) else [value_node]
            for item in merged:
                if isinstance(item, yaml.MappingNode):
                    _check_keys(loader, item, visited)
            continue
        key = loader.construct_object(key_node)  # pyright: ignore[reportUnknownMemberType]
        try:
            repeated = key in seen
            seen.add(key)
        except TypeError:
            _key_error(node, key_node, f"found an unhashable key {key!r}")
        if repeated:
            _key_error(node, key_node, f"found duplicate key {key!r}")


def _key_error(node: yaml.Node, key_node: yaml.Node, problem: str) -> NoReturn:
    raise yaml.constructor.ConstructorError(
        "while constructing a mapping", node.start_mark, problem, key_node.start_mark
    )


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)

# YAML 1.2 core schema (https://yaml.org/spec/1.2.2/#1032-tag-resolution), except that a
# decimal with a leading zero is not a number. The int resolver is added before the float
# one, so a plain integer resolves as an int.
_IMPLICIT: list[tuple[str, str, list[str]]] = [
    ("bool", r"true|True|TRUE|false|False|FALSE", list("tTfF")),
    ("int", r"[-+]?(?:0|[1-9][0-9]*)|0o[0-7]+|0x[0-9a-fA-F]+", list("-+0123456789")),
    (
        "float",
        r"[-+]?(?:\.[0-9]+|(?:0|[1-9][0-9]*)(?:\.[0-9]*)?)(?:[eE][-+]?[0-9]+)?"
        r"|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN)",
        list("-+0123456789."),
    ),
    ("null", r"~|null|Null|NULL|", ["~", "n", "N", ""]),
    ("merge", r"<<", ["<"]),
]
_SCALAR: dict[str, re.Pattern[str]] = {}
for _kind, _pattern, _first in _IMPLICIT:
    _SCALAR[_kind] = re.compile(f"^(?:{_pattern})$")
    _UniqueKeyLoader.add_implicit_resolver(  # pyright: ignore[reportUnknownMemberType]
        f"tag:yaml.org,2002:{_kind}", _SCALAR[_kind], _first
    )


def _yaml12_scalar(kind: str) -> Any:
    """A constructor for ``!!<kind>`` that accepts only YAML 1.2 core-schema text.

    Plain scalars reach it only when they match; this stops an explicit tag (``!!int 010``,
    ``!!bool yes``, ``!!null yes``) from bringing PyYAML's YAML 1.1 rules back. A float
    literal too large to represent (``1e400``) is an error rather than infinity; write
    ``.inf`` for that. So is an integer with more decimal digits than Python converts
    (``sys.get_int_max_str_digits``), however it is written.
    """
    construct = getattr(yaml.SafeLoader, f"construct_yaml_{kind}")

    def _construct(loader: yaml.SafeLoader, node: yaml.ScalarNode) -> Any:
        text = str(node.value)
        if not _SCALAR[kind].fullmatch(text):
            raise yaml.constructor.ConstructorError(
                None, None, f"{text!r} is not a YAML 1.2 {kind}", node.start_mark
            )
        try:
            value = construct(loader, node)
            str(value)  # int() reads hex and octal of any length; json.dumps could not write it
        except ValueError as e:
            limit = sys.get_int_max_str_digits()
            raise yaml.constructor.ConstructorError(
                None, None, f"an integer has more than {limit} digits", node.start_mark
            ) from e
        if kind == "float" and math.isinf(value) and "inf" not in text.lower():
            raise yaml.constructor.ConstructorError(
                None, None, f"{text!r} is too large for a float", node.start_mark
            )
        return value

    return _construct


for _kind in ("bool", "int", "float", "null"):
    _UniqueKeyLoader.add_constructor(f"tag:yaml.org,2002:{_kind}", _yaml12_scalar(_kind))

# These YAML 1.1 types are not in the YAML 1.2 core schema, so they are refused like any unknown
# tag. PyYAML builds the first two as lists of tuples, which freeze_json would take for lists of
# lists, and fails with a bare ValueError or AttributeError on a timestamp that is not a date.
for _kind in ("omap", "pairs", "timestamp"):
    _UniqueKeyLoader.add_constructor(
        f"tag:yaml.org,2002:{_kind}",
        yaml.SafeLoader.construct_undefined,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
    )


def load_config[S: BaseModel](path: str | Path, schema: type[S]) -> S:
    """Read the YAML file at ``path`` and parse it strictly as ``schema``.

    The document is parsed as JSON data would be, in strict mode:
    sequences give tuples, strings give enums, and nothing is coerced, so ``gpus: "8"``,
    ``gpus: yes`` and ``gpus: 010`` are errors. Plain scalars follow YAML 1.2.

    Raises ``ConfigError`` naming the file and each problem: a missing or unreadable file,
    text that is not UTF-8, a raw U+0085, U+2028 or U+2029 (YAML 1.1 line breaks, which
    PyYAML would read as breaks even inside a quoted string; write ``\\N``, ``\\L`` or
    ``\\P`` instead; each is listed in file order, up to ten, then the rest are counted),
    invalid YAML or an unsupported tag (``!!timestamp`` included), a repeated or unhashable
    key, an integer of more than 4300 decimal digits (Python's default limit), nesting deeper
    than about 200 levels, a document that is not a mapping, data JSON cannot hold (a
    non-string key, an explicitly tagged binary or set, a value that contains itself), or
    fields that fail the schema (each given by its dotted location).
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise ConfigError.unreadable(path, e) from e
    if breaks := [found.start() for found in _YAML11_BREAK.finditer(text)]:
        problems = [_describe_break(text, at) for at in breaks[:_MAX_BREAKS_LISTED]]
        if (rest := len(breaks) - _MAX_BREAKS_LISTED) > 0:
            problems.append(
                f"and {rest} more U+0085, U+2028 or U+2029 character{'s' if rest > 1 else ''}"
            )
        raise ConfigError(path, problems)
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)
        if not isinstance(data, dict):
            found = "an empty file" if data is None else type(data).__name__
            raise ConfigError(path, [f"expected a mapping at the top level, found {found}"])
        # Only a check: the frozen form sorts keys, and mappings and problems keep file order.
        freeze_json(cast("object", data))
        text = json.dumps(data)  # .inf and .nan are written as Infinity and NaN
    except yaml.YAMLError as e:
        raise ConfigError(path, [f"invalid YAML: {e}"]) from e
    except NotJsonError as e:
        raise ConfigError(path, [f"{_dotted(e.where)}: {e.problem}"]) from e
    except RecursionError as e:
        raise ConfigError(path, ["nested too deeply"]) from e
    try:
        return schema.model_validate_json(text, strict=True)
    except ValidationError as e:
        raise ConfigError.invalid(path, e) from e


# Line breaks in YAML 1.1 only. PyYAML breaks lines at them even inside a quoted string or a
# comment, so text holding one would load changed; the escapes \N, \L and \P still work.
_YAML11_BREAKS = {"\x85": ("NEL", "\\N"), "\u2028": ("LS", "\\L"), "\u2029": ("PS", "\\P")}
_YAML11_BREAK = re.compile(f"[{''.join(_YAML11_BREAKS)}]")
_MAX_BREAKS_LISTED = 10  # past this many, the rest are counted rather than listed


def _describe_break(text: str, at: int) -> str:
    char = text[at]
    name, escape = _YAML11_BREAKS[char]
    line = text.count("\n", 0, at) + 1
    line_start = text.rfind("\n", 0, at) + 1
    if line_start == 0 and text.startswith("\ufeff"):  # a byte order mark is not a column
        line_start = 1
    return (
        f"line {line}, column {at - line_start + 1}: U+{ord(char):04X} ({name}) would be read "
        f"as a line break (remove it, or write the escape {escape} in a double-quoted string)"
    )


_ENUM_MEMBER = re.compile(r"(?:str-|int-|float-)?enum\[\w+\]")


def _merge_enum_unions(errors: list[ErrorDetails]) -> list[ErrorDetails]:
    """``errors``, with those for one field that may hold any of several enums made one.

    For such a field pydantic gives an error per enum, at a location that ends in its name.
    """
    merged: list[ErrorDetails] = []
    for error in errors:
        loc, ctx = error["loc"], error.get("ctx", {})
        if error["type"] == "enum" and loc and _ENUM_MEMBER.fullmatch(str(loc[-1])):
            expected = ctx["expected"]
            if merged and merged[-1]["loc"] == loc[:-1]:  # the same field, for another enum
                expected = f"{merged.pop().get('ctx', {})['expected']} or {expected}"
            error["loc"] = loc[:-1]
            error["ctx"] = {"expected": expected}
            error["msg"] = f"Input should be {expected}"
        merged.append(error)
    return merged


def _describe(error: ErrorDetails, line: int | None) -> str:
    kind, loc, ctx = error["type"], error["loc"], error.get("ctx", {})
    problem = error["msg"].removeprefix("Value error, ")  # pydantic's mark for a ValueError
    if kind in ("union_tag_invalid", "union_tag_not_found"):
        # Pydantic explains its discriminators here. Say it as for any other field.
        loc = (*loc, ctx["discriminator"].strip("'"))
        found = kind == "union_tag_invalid"
        problem = f"Input should be one of {ctx['expected_tags']}" if found else "Field required"
    where = [] if line is None else [f"line {line}"]
    if kind == "json_invalid":  # text that has no fields yet
        if line is not None:  # it was parsed alone, so pydantic calls it line 1
            problem = problem.replace(" at line 1 column ", " at column ")
    elif loc or line is None:
        where.append(_dotted(loc))
    return ": ".join([*where, problem])


def _dotted(where: Iterable[str | int]) -> str:
    # A key that would not print on one line is given as its repr.
    return ".".join(p if (p := str(part)).isprintable() else repr(p) for part in where) or (
        "(top level)"
    )
