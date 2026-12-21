"""The lab's virtual time: what every metric sample and tracked step is stamped with."""

import math
from typing import Any, Self

from pydantic import GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema


class VirtualTime(float):
    """A moment on the lab's virtual clock: seconds since the lab started (T10-D4).

    ``VirtualTime(90.5)``; anything but a finite, non-negative ``int`` or ``float``
    (``True``, ``"3"``, ``-1``, ``inf``, ``nan``) raises ``ValueError``, so a
    ``VirtualTime`` is always well formed. It is a ``float``: times compare and subtract as
    numbers (the result of arithmetic is a plain ``float``). In JSON it is a plain number.
    Only box 4's clock decides what time it is (T10-D5); other boxes are handed times.
    """

    __slots__ = ()

    def __new__(cls, seconds: float) -> Self:
        if isinstance(seconds, bool) or not isinstance(seconds, int | float):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise ValueError(f"not a virtual time: {seconds!r}")
        try:
            as_float = float(seconds)
        except OverflowError:  # an int too large for a float
            as_float = math.inf
        if not math.isfinite(as_float) or as_float < 0:
            raise ValueError(f"a virtual time is finite and non-negative, not {seconds!r}")
        # + 0.0 turns -0.0 into 0.0, so equal times write the same JSON (NFR-1).
        return super().__new__(cls, as_float + 0.0)

    def __repr__(self) -> str:
        return f"VirtualTime({float(self)!r})"

    @classmethod
    def __get_pydantic_core_schema__(cls, source: Any, handler: GetCoreSchemaHandler) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls,
            core_schema.float_schema(strict=True, allow_inf_nan=False),
            serialization=core_schema.plain_serializer_function_ser_schema(float, when_used="json"),
        )
