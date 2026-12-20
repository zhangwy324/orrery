"""The base class of every type that crosses a box boundary."""

import json
from typing import Self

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

    Give fields immutable types: tuples rather than lists, so an instance cannot change in
    place and stays hashable. Avoid sets: their JSON order varies between processes, so
    the same contract would not serialize to the same bytes (NFR-1). A field that needs a
    mapping, such as ``dict[str, X]``, makes the contract unhashable unless the subclass
    defines ``__hash__``.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        ser_json_inf_nan="constants",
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
