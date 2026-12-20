"""The base class of every type that crosses a box boundary."""

import collections
import collections.abc
import json
import typing
from typing import Any, ClassVar, Self

import typing_extensions
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter


class Contract(BaseModel):
    """A frozen, strictly parsed record that round-trips through JSON.

    Subclasses declare fields with type annotations. Construction parses them strictly
    (ARCHITECTURE P9): nothing is coerced, so ``"8"`` is not 8, ``True`` is not 1 and
    ``5.0`` is not 5 (an int is still a float). In Python, nested contracts and enums must
    be given as instances; JSON gives them as objects and strings, which
    ``model_validate_json()`` and ``from_json_data()`` parse. Unknown fields are rejected,
    and fields cannot be reassigned. ``model_dump_json()`` writes an instance and
    ``model_validate_json()`` reads it back to an equal one. Infinities and NaN are written
    as ``Infinity`` and ``NaN``, which Python and pydantic read back but strict JSON parsers
    do not (NaN, as always, is not equal to itself).

    Fields have immutable types, checked when a subclass is defined: tuples rather than
    lists, so an instance cannot change in place and stays hashable; no sets, whose JSON
    order varies between processes, so the same contract would not serialize to the same
    bytes (NFR-1); no mappings. A field typed ``list``, ``set``, ``frozenset``, ``dict``,
    a mutable or abstract collection, or ``JsonValue`` raises ``TypeError`` at import.

    The one exception is a field named in ``mutable_fields``, which a subclass sets with a
    comment saying why the field is safe: either a mapping it keeps sorted and hashes
    itself (``Derivation.inputs``), or a JSON payload stored as given (``RunRecord.config``).
    Such a field makes the contract unhashable unless the subclass defines ``__hash__``,
    and must not be changed in place.
    """

    mutable_fields: ClassVar[frozenset[str]] = frozenset()

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        ser_json_inf_nan="constants",
    )

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        unknown = cls.mutable_fields - set(cls.model_fields)
        if unknown:
            raise TypeError(f"{cls.__name__}.mutable_fields names no field: {sorted(unknown)}")
        for name, field in cls.model_fields.items():
            if name in cls.mutable_fields:
                continue
            found = _mutable_part(field.annotation, set())
            if found is not None:
                raise TypeError(
                    f"{cls.__name__}.{name} has the mutable type {found}: use a tuple, "
                    "or list the field in mutable_fields with the reason it is safe"
                )

    @classmethod
    def from_json_data(cls, data: JsonValue) -> Self:
        """Parse ``data``, already-decoded JSON such as a stored record's field, strictly.

        The same rules as ``model_validate_json()``: objects for nested contracts, strings
        for enums, arrays for tuples. ``data`` must itself be JSON data: a mapping key that
        is not a string, or a tuple, raises ``ValidationError`` rather than being converted.
        """
        return cls.model_validate_json(json.dumps(_JSON.validate_python(data, strict=True)))


_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)


_MUTABLE: tuple[type, ...] = (
    list,
    set,
    frozenset,  # immutable, but its JSON order varies between processes
    dict,
    collections.deque,
    collections.abc.MutableSequence,
    collections.abc.Sequence,  # pydantic keeps a list given for a Sequence
    collections.abc.Set,
    collections.abc.Mapping,
)
_IMMUTABLE = (str, bytes, tuple)  # Sequences, but immutable
_ALIASES = (typing.TypeAliasType, typing_extensions.TypeAliasType)


def _mutable_part(annotation: Any, seen: set[int]) -> str | None:
    """The first mutable type inside ``annotation``, named for an error, or None.

    Unions, ``Annotated``, tuples and type aliases are searched; a forward reference that
    is still a string cannot be, and is skipped.
    """
    if id(annotation) in seen:  # a recursive alias such as JsonValue
        return None
    seen.add(id(annotation))
    if isinstance(annotation, _ALIASES):
        return _mutable_part(annotation.__value__, seen)
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _mutable_part(typing.get_args(annotation)[0], seen)
    base = origin if origin is not None else annotation
    if isinstance(base, type) and issubclass(base, _MUTABLE) and not issubclass(base, _IMMUTABLE):
        return str(annotation)
    for arg in typing.get_args(annotation):
        found = _mutable_part(arg, seen)
        if found is not None:
            return found
    return None
