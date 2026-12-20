"""The base class of every type that crosses a box boundary."""

from pydantic import BaseModel, ConfigDict


class Contract(BaseModel):
    """A frozen, validated record that round-trips through JSON.

    Subclasses declare fields with type annotations. Construction validates them, unknown
    fields are rejected, and fields cannot be reassigned. ``model_dump_json()`` writes an
    instance and ``model_validate_json()`` reads it back to an equal one. Infinities and
    NaN are written as ``Infinity`` and ``NaN``, which Python and pydantic read back but
    strict JSON parsers do not (NaN, as always, is not equal to itself).

    Give fields immutable types: tuples rather than lists, so an instance cannot change in
    place and stays hashable. Avoid sets: their JSON order varies between processes, so
    the same contract would not serialize to the same bytes (NFR-1). A field that needs a
    mapping, such as ``dict[str, X]``, makes the contract unhashable unless the subclass
    defines ``__hash__``.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        ser_json_inf_nan="constants",
    )
