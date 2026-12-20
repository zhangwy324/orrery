"""A read-only mapping that hashes, pickles and serializes as a JSON object."""

from collections.abc import Iterator, Mapping
from typing import Any, Final, Self, final

from pydantic import GetCoreSchemaHandler
from pydantic_core import core_schema


@final
class FrozenMap[V](Mapping[str, V]):
    """A mapping from names to values that cannot change after it is made.

    ``FrozenMap({"b": 2, "a": 1})`` keeps its items sorted by name, so equal maps iterate,
    and serialize, in the same order. It has no methods that change it, hashes over its
    items (so its values must hash), compares equal to any mapping with the same items,
    and pickles (every protocol; so it crosses processes and deep-copies). It is
    covariant, like ``Mapping``: a ``FrozenMap[int]`` is a ``FrozenMap[float]``. As a
    ``Contract`` field it is written as a JSON object and read back from one; in Python the
    field takes a ``FrozenMap``, not a ``dict`` (nothing is coerced, ARCHITECTURE P9), and
    its values are parsed by the field's value type, which the field must name
    (``FrozenMap[int]``; a bare ``FrozenMap`` raises ``TypeError`` when the model is built).
    It is final: a subclass fixing the value type would not work as a field type. Pydantic
    writes a field's default into a validation-mode JSON schema through the default's bare
    class, so there a ``FrozenMap()`` default warns and is left out (a serialization-mode
    schema writes it as ``{}``); a field defaulting to an empty map declares
    ``Field(default_factory=FrozenMap, json_schema_extra={"default": {}})``.

    Read-only as far as its public API goes, as a frozen pydantic model is: private routes
    (``_items``, calling ``__init__`` again, ``object.__setattr__``) can still change it,
    and nothing should take them.
    """

    __slots__ = ("_items",)

    _items: Final[Mapping[str, V]]

    def __init__(self, items: Mapping[str, V] | None = None) -> None:
        pairs = () if items is None else items.items()
        self._items = dict(sorted(pairs, key=lambda item: item[0]))

    def __getitem__(self, key: str) -> V:
        return self._items[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __hash__(self) -> int:
        return hash(tuple(self._items.items()))

    def __repr__(self) -> str:
        return f"FrozenMap({dict(self._items)!r})"

    def __reduce__(self) -> tuple[type[Self], tuple[Mapping[str, V]]]:
        # Slots alone pickle only with protocol 2 and later.
        return (type(self), (dict(self._items),))

    @classmethod
    def __get_pydantic_core_schema__(
        cls, source: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        args: tuple[Any, ...] = getattr(source, "__args__", ())
        if not args:
            # Its values would go unparsed, and might not hash.
            raise TypeError("a FrozenMap field must name its value type: FrozenMap[int]")
        value_type: Any = args[0]
        items = handler.generate_schema(dict[str, value_type])
        freeze = core_schema.no_info_after_validator_function(cls, items)
        from_python = core_schema.chain_schema(
            [
                core_schema.is_instance_schema(cls),
                core_schema.no_info_plain_validator_function(dict),
                freeze,
            ]
        )
        return core_schema.json_or_python_schema(
            json_schema=freeze,
            python_schema=from_python,
            serialization=core_schema.plain_serializer_function_ser_schema(
                dict, return_schema=items
            ),
        )
