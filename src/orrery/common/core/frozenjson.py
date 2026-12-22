"""JSON data that cannot change after it is made: tuples for arrays, FrozenMaps for objects."""

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, cast

from pydantic import GetCoreSchemaHandler, JsonValue
from pydantic_core import core_schema

from orrery.common.core.frozenmap import FrozenMap

type _Frozen = bool | int | float | str | tuple[_Frozen, ...] | FrozenMap[_Frozen] | None

_SCALARS = (bool, int, float, str)


class NotJsonError(ValueError):
    """Data that is not JSON: the keys and indexes leading to it, and what is wrong there."""

    def __init__(self, where: tuple[str | int, ...], problem: str) -> None:
        super().__init__(where, problem)
        self.where = where
        self.problem = problem

    def __str__(self) -> str:
        steps = (f"[{step}]" if isinstance(step, int) else f".{step}" for step in self.where)
        return f"(top level){''.join(steps)}: {self.problem}"


def _freeze(data: object, where: tuple[str | int, ...], open_: set[int]) -> _Frozen:
    if data is None or type(data) in _SCALARS:
        return cast("_Frozen", data)
    if isinstance(data, list | tuple | dict | FrozenMap):
        ident = id(cast("object", data))
        if ident in open_:
            raise NotJsonError(where, "a value that contains itself")
        open_.add(ident)
        try:
            if isinstance(data, list | tuple):
                items = cast("Sequence[object]", data)
                return tuple(_freeze(v, (*where, i), open_) for i, v in enumerate(items))
            pairs = cast("Mapping[object, object]", data)
            out: dict[str, _Frozen] = {}
            for key, value in pairs.items():
                if type(key) is not str:
                    raise NotJsonError(where, f"key {key!r} is not a string")
                out[key] = _freeze(value, (*where, key), open_)
            return FrozenMap(out)
        finally:
            open_.discard(ident)
    raise NotJsonError(where, f"a {type(data).__name__} value has no JSON form")


def freeze_json(data: object) -> "FrozenJson":
    """``data``, JSON data or its frozen form, as ``FrozenJson``: tuples and ``FrozenMap``s.

    Raises ``ValueError`` for anything else (see ``FrozenJson``), naming where it is. A
    ``Contract`` field typed ``FrozenJson`` does this itself; call it where pyright wants
    the frozen form, such as a constructor given a ``dict`` literal (T32-D4).
    """
    return _freeze(data, (), set())


def thaw_json(data: _Frozen) -> JsonValue:
    """``data`` as plain JSON data: lists for its tuples, dicts for its ``FrozenMap``s."""
    if isinstance(data, tuple):
        return [thaw_json(v) for v in data]
    if isinstance(data, FrozenMap):
        return {k: thaw_json(v) for k, v in data.items()}
    return data


class _FrozenJsonSchema:
    """Parses JSON data into its frozen form and writes it back as JSON (T32-D2)."""

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        json_value = handler.generate_schema(JsonValue)
        return core_schema.json_or_python_schema(
            json_schema=core_schema.no_info_after_validator_function(freeze_json, json_value),
            python_schema=core_schema.no_info_plain_validator_function(freeze_json),
            serialization=core_schema.plain_serializer_function_ser_schema(
                thaw_json, return_schema=json_value
            ),
        )


FrozenJson = Annotated[_Frozen, _FrozenJsonSchema]
"""A JSON payload, such as a model's config, that cannot change and hashes.

Arrays are tuples and objects are ``FrozenMap``s, so object keys are kept sorted: payloads
with the same values serialize to the same bytes whatever order their keys were given in
(T32-D1). Equality and hashing are Python's, so ``True``, ``1`` and ``1.0`` compare (and
hash) equal though they serialize apart, and a NaN is not equal to itself.
As a ``Contract`` field it takes plain JSON data in Python (``dict``, ``list``, ``str``,
``int``, ``float``, ``bool``, ``None``, nested) or its frozen form, and parses it into the
frozen form (T32-D2); pyright, seeing only the frozen form, wants ``freeze_json`` around
a ``dict`` or ``list`` (T32-D4). Nothing else is accepted, not even a subclass of a JSON scalar
(``True`` stays a bool, an enum member is refused), and mapping keys must be strings. In
JSON it is any JSON value, written back as one; NaN and the infinities are kept, as
``Contract`` writes them.
"""
