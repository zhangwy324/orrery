"""The base class of every type that crosses a box boundary."""

import collections.abc
import enum
import json
import typing
from collections.abc import Callable
from typing import Annotated, Any, Self, dataclass_transform

import typing_extensions
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
    StringConstraints,
    TypeAdapter,
)

from orrery.common.core.frozenjson import FrozenJson, thaw_json
from orrery.common.core.frozenmap import FrozenMap

# Pyright reads dataclass behaviour, frozen included, from the metaclass and from class
# keywords, never from model_config, so it took Contracts as mutable and unhashable. This
# metaclass, seen only by pyright, tells it every Contract subclass is frozen: instances
# hash, and reassigning a field is a type error. At runtime Contract keeps pydantic's own
# metaclass, which gives each subclass a hash over its own fields (T21-D1).
if typing.TYPE_CHECKING:
    _PydanticMeta = type(BaseModel)

    # Pydantic's transform with frozen_default added, and only the field specifiers a
    # Contract uses (pydantic's also lists one used inside BaseModel itself).
    @dataclass_transform(
        kw_only_default=True, frozen_default=True, field_specifiers=(Field, PrivateAttr)
    )
    class _ContractMeta(_PydanticMeta): ...
else:
    _ContractMeta = type(BaseModel)


def _non_blank(value: str) -> str:
    if value.isspace():
        raise ValueError("must not be only whitespace")
    return value


NonBlank = Annotated[str, StringConstraints(min_length=1, strict=True), AfterValidator(_non_blank)]
"""A contract field's name or source: a string that is neither empty nor only whitespace.

Whitespace is what ``str.isspace()`` says it is: spaces, tabs and line breaks, the
Unicode spaces (no-break, ideographic and the rest) and NEL, LS and PS. Leading and
trailing whitespace is kept as given. It parses strictly on its own, outside a Contract
too: only a ``str`` is accepted (not ``bytes``). The field's type is still ``str``.
"""


class Contract(BaseModel, metaclass=_ContractMeta):
    """A frozen, strictly parsed record that round-trips through JSON.

    Subclasses declare fields with type annotations. Construction parses them strictly
    (ARCHITECTURE P9): nothing is coerced, so ``"8"`` is not 8, ``True`` is not 1 and
    ``5.0`` is not 5 (an int is still a float). In Python, enums must be given as members
    and ``FrozenMap`` fields as a ``FrozenMap``; a nested contract may be given as an
    instance or as a dict, which is parsed by the same strict rules (pyright accepts only
    an instance in a constructor call). JSON gives them as strings and objects, which
    ``model_validate_json()`` and ``from_json_data()`` parse. An instance of a nested
    contract's declared type is kept as given; an instance of a subclass is parsed again
    as the declared type, like a dict of its fields: extra fields are refused, and without
    any it becomes an instance of the declared type, which is what its JSON reads back as.
    Unknown fields are rejected, and fields cannot be reassigned (pyright reports it too).
    Instances hash over their fields, so equal contracts hash equal and can go in sets.
    ``model_dump_json()`` writes an instance and ``model_validate_json()`` reads it back
    to an equal one. Infinities and NaN are written as ``Infinity`` and ``NaN``, which
    Python and pydantic read back but strict JSON parsers do not (NaN, as always, is not
    equal to itself). U+0085, U+2028 and U+2029 are written as ``\\u`` escapes, never raw,
    so the JSON also loads through ``load_config`` (T38-D1). ``model_copy(update=...)`` and
    ``model_construct()`` skip parsing, so none of this holds for what they build: use the
    constructor instead.

    Fields have immutable types, checked when a subclass is defined: tuples rather than
    lists, so an instance cannot change in place and stays hashable; no sets, whose JSON
    order varies between processes, so the same contract would not serialize to the same
    bytes (NFR-1); a ``FrozenMap`` rather than a ``dict``. A field typed ``list``, ``set``,
    ``frozenset``, ``dict``, any other mapping, an iterator, any other iterable but a tuple,
    ``str``, ``bytes`` or ``FrozenMap``, a pydantic model that is not a Contract, or
    ``JsonValue`` raises ``TypeError`` at import. A contract whose fields pass this check
    hashes (a field typed ``Any`` or ``object`` is not checked).

    A JSON payload, such as a model's config, is a ``FrozenJson`` field (T32-D2).

    The check runs at definition and again once pydantic completes the model (for forward
    references). When it fails on completion, the ``TypeError`` is raised on first use;
    pydantic has already marked the model complete, so code that catches the error could
    still use the class. Nothing should catch it.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        revalidate_instances="subclass-instances",
        ser_json_inf_nan="constants",
    )

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        cls._check_field_types()

    @classmethod
    def __pydantic_on_complete__(cls) -> None:
        # Again once forward references are resolved, which may be after definition.
        super().__pydantic_on_complete__()
        cls._check_field_types()

    # Not mutated: pydantic calls it while defining Contract itself, before mutmut can route it.
    @classmethod
    def _check_field_types(cls) -> None:  # pragma: no mutate block
        for name, field in cls.model_fields.items():
            found = _part(field.annotation, _is_mutable)
            if found is not None:
                raise TypeError(
                    f"{cls.__name__}.{name} has the mutable type {found}: use a tuple, "
                    "a FrozenMap, or FrozenJson for a JSON payload"
                )

    if not typing.TYPE_CHECKING:  # pyright keeps BaseModel's signature

        def model_dump_json(self, *args, **kwargs):
            """Pydantic's JSON, with U+0085, U+2028 and U+2029 escaped (T38-D1)."""
            return escape_json_line_breaks(super().model_dump_json(*args, **kwargs))

    @classmethod
    def from_json_data(cls, data: JsonValue | FrozenJson) -> Self:
        """Parse ``data``, already-decoded JSON such as a stored record's config, strictly.

        The same rules as ``model_validate_json()``: objects for nested contracts, strings
        for enums, arrays for tuples. ``data`` must itself be JSON data or its frozen form
        (``FrozenJson``): a mapping key that is not a string, or a value with no JSON form,
        raises ``ValidationError`` rather than being converted.
        """
        return cls.model_validate_json(json.dumps(thaw_json(_JSON.validate_python(data))))


_JSON: TypeAdapter[FrozenJson] = TypeAdapter(FrozenJson)

# YAML 1.1 line breaks, which PyYAML reads as breaks even inside a quoted string, so
# load_config refuses them raw (T23-D1). JSON holds them raw only inside strings, where
# the escape means the same character (T38-D1).
_LINE_BREAK_ESCAPES = str.maketrans({"\x85": "\\u0085", "\u2028": "\\u2028", "\u2029": "\\u2029"})


def escape_json_line_breaks(text: str) -> str:
    """``text``, JSON, with each raw U+0085, U+2028 and U+2029 written as its ``\\u`` escape.

    The JSON means the same, and reads back through ``load_config``; JSON without them is
    returned unchanged. ``Contract.model_dump_json()`` applies it; JSON written another way,
    such as a ``TypeAdapter``'s ``dump_json``, must apply it too (T38-D2).
    """
    return text.translate(_LINE_BREAK_ESCAPES)


# Anything iterable holds other values: lists, sets, frozensets (whose JSON order varies
# between processes), dicts, deques, abstract collections, iterators, and models that are
# not Contracts. Strings, bytes, tuples, FrozenMaps, enum members (a Flag is iterable) and
# Contracts are iterable but immutable.
_MUTABLE = (collections.abc.Iterable,)
_IMMUTABLE = (str, bytes, tuple, FrozenMap, enum.Enum, Contract)
_ALIASES = (typing.TypeAliasType, typing_extensions.TypeAliasType)
# Their arguments describe a class or a signature, not values a field holds.
_NOT_HOLDERS = (type, collections.abc.Callable)  # pyright: ignore[reportUnknownMemberType]


def _is_mutable(base: type) -> bool:
    return issubclass(base, _MUTABLE) and not issubclass(base, _IMMUTABLE)


def _part(
    annotation: Any, matches: Callable[[type], bool], aliases: frozenset[int] = frozenset()
) -> str | None:
    """The first type inside ``annotation`` that ``matches``, named for an error, or None.

    Unions, ``Annotated``, tuples, type aliases (recursive ones included) and ``NewType``s
    are searched. A forward reference not yet resolved is skipped here and checked once
    the model is complete.
    """
    if isinstance(annotation, _ALIASES):
        if id(annotation) in aliases:  # a recursive alias, already being searched
            return None
        return _part(annotation.__value__, matches, aliases | {id(annotation)})
    if isinstance(annotation, typing.NewType):
        return _part(annotation.__supertype__, matches, aliases)
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _part(typing.get_args(annotation)[0], matches, aliases)
    if isinstance(origin, _ALIASES):  # a generic alias, such as GA[int] for type GA[T] = ...
        found = _part(origin, matches, aliases)
        if found is not None:
            return str(annotation)
    if origin in _NOT_HOLDERS:
        return None
    base = origin if origin is not None else annotation
    if isinstance(base, type) and matches(base):
        return str(annotation)
    for arg in typing.get_args(annotation):
        found = _part(arg, matches, aliases)
        if found is not None:
            return found
    return None
