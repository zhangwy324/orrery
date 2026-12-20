"""Loading YAML config files into validated schemas."""

from pathlib import Path
from typing import Any, NoReturn

import yaml
from pydantic import BaseModel, ValidationError
from pydantic_core import ErrorDetails


class ConfigError(ValueError):
    """A config file that cannot be read, parsed or validated."""

    def __init__(self, path: Path, problems: list[str]) -> None:
        self.path = path
        self.problems = problems
        super().__init__(f"{path}: " + "; ".join(problems))

    def __reduce__(self) -> tuple[type["ConfigError"], tuple[Path, list[str]]]:
        return (ConfigError, (self.path, self.problems))


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML's safe loader, except that a key repeated in one mapping is an error.

    Merge keys (``<<: *anchor``) still work, and a key written out overrides a merged one.
    """


_MERGE_TAG = "tag:yaml.org,2002:merge"


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode) -> dict[Any, Any]:
    _check_keys(loader, node, set())
    return loader.construct_mapping(node)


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


def load_config[S: BaseModel](path: str | Path, schema: type[S]) -> S:
    """Read the YAML file at ``path`` and validate it as ``schema``.

    Raises ``ConfigError`` naming the file and each problem: a missing or unreadable file,
    text that is not UTF-8, invalid YAML, a repeated or unhashable key, a document that is
    not a mapping, or fields that fail the schema (each given by its dotted location).
    """
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise ConfigError(path, [f"cannot read: {e.strerror or e}"]) from e
    except UnicodeDecodeError as e:
        raise ConfigError(path, [f"not UTF-8 text: {e.reason} at byte {e.start}"]) from e
    try:
        data = yaml.load(text, Loader=_UniqueKeyLoader)
    except yaml.YAMLError as e:
        raise ConfigError(path, [f"invalid YAML: {e}"]) from e
    if not isinstance(data, dict):
        found = "an empty file" if data is None else type(data).__name__
        raise ConfigError(path, [f"expected a mapping at the top level, found {found}"])
    try:
        return schema.model_validate(data)
    except ValidationError as e:
        raise ConfigError(path, [_describe(error) for error in e.errors()]) from e


def _describe(error: ErrorDetails) -> str:
    where = ".".join(str(part) for part in error["loc"]) or "(top level)"
    return f"{where}: {error['msg']}"
