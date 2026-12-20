"""The base class of every type that crosses a box boundary."""

from pydantic import BaseModel, ConfigDict


class Contract(BaseModel):
    """A frozen, validated record that round-trips through JSON.

    Subclasses declare fields with type annotations. Construction validates them, unknown
    fields are rejected, and instances cannot be changed. ``model_dump_json()`` writes an
    instance and ``model_validate_json()`` reads it back to an equal one; infinities and
    NaN are written as JSON's ``Infinity`` and ``NaN`` so they survive the trip.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        ser_json_inf_nan="constants",
    )
