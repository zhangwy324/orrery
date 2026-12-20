"""The base class of every type that crosses a box boundary."""

import collections.abc
import enum
import inspect
import json
import typing
from typing import Any, ClassVar, Self, dataclass_transform

import typing_extensions
from pydantic import BaseModel, ConfigDict, Field, JsonValue, PrivateAttr, TypeAdapter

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


class Contract(BaseModel, metaclass=_ContractMeta):
    """A frozen, strictly parsed record that round-trips through JSON.

    Subclasses declare fields with type annotations. Construction parses them strictly
    (ARCHITECTURE P9): nothing is coerced, so ``"8"`` is not 8, ``True`` is not 1 and
    ``5.0`` is not 5 (an int is still a float). In Python, nested contracts and enums must
    be given as instances; JSON gives them as objects and strings, which
    ``model_validate_json()`` and ``from_json_data()`` parse. Unknown fields are rejected,
    and fields cannot be reassigned (pyright reports it too). Instances hash over their
    fields, so equal contracts hash equal and can go in sets. ``model_dump_json()`` writes
    an instance and ``model_validate_json()`` reads it back to an equal one. Infinities and
    NaN are written as ``Infinity`` and ``NaN``, which Python and pydantic read back but
    strict JSON parsers do not (NaN, as always, is not equal to itself).

    Fields have immutable types, checked when a subclass is defined: tuples rather than
    lists, so an instance cannot change in place and stays hashable; no sets, whose JSON
    order varies between processes, so the same contract would not serialize to the same
    bytes (NFR-1); no mappings. A field typed ``list``, ``set``, ``frozenset``, ``dict``,
    an iterator, any other iterable but a tuple, ``str`` or ``bytes``, a pydantic model that
    is not a Contract, or ``JsonValue`` raises ``TypeError`` at import.

    The one exception is a field named in ``mutable_fields``, a frozenset the subclass sets
    with a comment saying why the field is safe: a mapping it keeps sorted and hashes
    itself (``Derivation.inputs``), a mapping sorted when captured
    (``SoftwareVersions.packages``), or a JSON payload stored as given
    (``RunRecord.config``).
    Such a field must not be changed in place, and makes the contract unhashable unless
    it defines ``__hash__`` (or inherits one a class defined). Without one, the class must
    declare ``__hash__: ClassVar[None]``, which tells pyright it is unhashable and changes
    nothing at runtime; a class with ``mutable_fields`` and neither raises ``TypeError``.
    A field holding another contract is accepted even if that contract has
    ``mutable_fields``: the exception, and its reason, carry over (a ``Value`` holds a
    ``Derivation``, whose ``inputs`` are one).

    The check runs at definition and again once pydantic completes the model (for forward
    references). When it fails on completion, the ``TypeError`` is raised on first use;
    pydantic has already marked the model complete, so code that catches the error could
    still use the class. Nothing should catch it.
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
        cls._check_field_types()

    @classmethod
    def __pydantic_on_complete__(cls) -> None:
        # Again once forward references are resolved, which may be after definition.
        super().__pydantic_on_complete__()
        cls._check_field_types()

    @classmethod
    def _check_field_types(cls) -> None:
        if not isinstance(cls.mutable_fields, frozenset):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"{cls.__name__}.mutable_fields must be a frozenset of field names")
        unknown = cls.mutable_fields - set(cls.model_fields)
        if unknown:
            raise TypeError(f"{cls.__name__}.mutable_fields names no field: {sorted(unknown)}")
        for name, field in cls.model_fields.items():
            if name in cls.mutable_fields:
                continue
            found = _mutable_part(field.annotation, frozenset())
            if found is not None:
                raise TypeError(
                    f"{cls.__name__}.{name} has the mutable type {found}: use a tuple, "
                    "or list the field in mutable_fields with the reason it is safe"
                )
        if cls.mutable_fields and not _hash_declared(cls):
            raise TypeError(
                f"{cls.__name__} has mutable_fields but no __hash__: define one, or declare "
                "__hash__: ClassVar[None] so pyright knows it is unhashable"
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


def _hash_declared(cls: type[Contract]) -> bool:
    """Whether pyright and Python agree on ``cls``'s hash (T21-D3).

    Pyright gives every Contract subclass a hash unless the class itself declares
    ``__hash__``, so an unhashable one must say so. A ``__hash__`` that a class defined
    (inherited or not), or ``None``, is honest; pydantic's generated one (named
    ``hash_func``) hashes the mutable fields too, and raises.
    """
    if "__hash__" in inspect.get_annotations(cls):
        return True
    hash_func = cls.__hash__
    return hash_func is None or hash_func.__qualname__.endswith(".__hash__")


# Anything iterable holds other values: lists, sets, frozensets (whose JSON order varies
# between processes), dicts, deques, abstract collections, iterators, and models that are
# not Contracts. Strings, bytes, tuples, enum members (a Flag is iterable) and
# Contracts are iterable but immutable. A Contract field is accepted even when that
# contract has mutable_fields: its own check, and its reasons, cover them.
_MUTABLE = (collections.abc.Iterable,)
_IMMUTABLE = (str, bytes, tuple, enum.Enum, Contract)
_ALIASES = (typing.TypeAliasType, typing_extensions.TypeAliasType)
# Their arguments describe a class or a signature, not values a field holds.
_NOT_HOLDERS = (type, collections.abc.Callable)  # pyright: ignore[reportUnknownMemberType]


def _mutable_part(annotation: Any, aliases: frozenset[int]) -> str | None:
    """The first mutable type inside ``annotation``, named for an error, or None.

    Unions, ``Annotated``, tuples, type aliases (recursive ones included) and ``NewType``s
    are searched. A forward reference not yet resolved is skipped here and checked once
    the model is complete.
    """
    if isinstance(annotation, _ALIASES):
        if id(annotation) in aliases:  # a recursive alias, already being searched
            return None
        return _mutable_part(annotation.__value__, aliases | {id(annotation)})
    if isinstance(annotation, typing.NewType):
        return _mutable_part(annotation.__supertype__, aliases)
    origin = typing.get_origin(annotation)
    if origin is typing.Annotated:
        return _mutable_part(typing.get_args(annotation)[0], aliases)
    if isinstance(origin, _ALIASES):  # a generic alias, such as GA[int] for type GA[T] = ...
        found = _mutable_part(origin, aliases)
        if found is not None:
            return str(annotation)
    if origin in _NOT_HOLDERS:
        return None
    base = origin if origin is not None else annotation
    if isinstance(base, type) and issubclass(base, _MUTABLE) and not issubclass(base, _IMMUTABLE):
        return str(annotation)
    for arg in typing.get_args(annotation):
        found = _mutable_part(arg, aliases)
        if found is not None:
            return found
    return None
