"""The short way to write a time or a token count that a user chooses: ``24 h``."""

import math
import re
from functools import partial
from typing import Annotated, cast

from pydantic import BeforeValidator, ValidationInfo

from orrery.common.core.frozenjson import FrozenJson
from orrery.common.core.units import Dimension, Unit
from orrery.common.core.value import Provenance, Value

_SHORT = re.compile(r"([-+]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][-+]?[0-9]+)?) *([A-Za-z]+)")


def _parse(
    dimension: Dimension, what: str, example: str, given: object, info: ValidationInfo
) -> object:
    """``given``, for a field that holds ``what``, a ``dimension``, with text parsed."""
    if isinstance(given, dict) and info.mode == "json":
        # What a validator returns is parsed as Python data, where a band is not an array.
        return Value.from_json_data(cast("FrozenJson", given))
    if not isinstance(given, str | int | float):
        return cast("object", given)  # the full form, which Value parses
    units = {unit.value: unit for unit in Unit if unit.dimension is dimension}
    found = _SHORT.fullmatch(given) if isinstance(given, str) else None
    if found is None or found[2] not in units:
        raise ValueError(
            f"write {what} as a number and its unit ({', '.join(units)}), such as {example}, "
            f"not {given!r}"
        )
    magnitude = float(found[1])
    if not math.isfinite(magnitude):
        raise ValueError(f"{given!r} is too large")
    return Value(magnitude=magnitude, unit=units[found[2]], provenance=Provenance.ASSUMED)


TimeValue = Annotated[
    Value,
    BeforeValidator(
        partial(_parse, Dimension.TIME, "a time", "24 h"), json_schema_input_type=Value | str
    ),
]
"""A ``Value`` that may be given as text, a number and a unit of time: ``24 h`` or ``1.5d``.

The text means a ``Value`` of that magnitude and unit marked Assumed, as user input is, with
no band or derivation. The field holds and writes the ``Value``, never the text. A number
with no unit is refused. The full form is parsed as any ``Value``, so a field still checks
what it measures.
"""

TokensValue = Annotated[
    Value,
    BeforeValidator(
        partial(_parse, Dimension.TOKENS, "a token count", "1.5e13 tokens"),
        json_schema_input_type=Value | str,
    ),
]
"""A ``Value`` that may be given as text, as ``TimeValue`` is: ``1.5e13 tokens``."""


def short_form(value: Value) -> str | None:
    """The text a ``TimeValue`` or ``TokensValue`` field parses to ``value``.

    None if the text would lose something: a provenance other than Assumed, a band or a
    derivation. ``value`` must be a time or a token count.
    """
    if value != Value(magnitude=value.magnitude, unit=value.unit, provenance=Provenance.ASSUMED):
        return None
    number = f"{value.magnitude:g}"
    if float(number) != value.magnitude:  # it takes more than %g's six digits
        number = str(value.magnitude).removesuffix(".0")
    number = re.sub(r"e\+?(-?)0*", r"e\1", number)  # 1e6, not Python's 1e+06
    return f"{number} {value.unit}"
