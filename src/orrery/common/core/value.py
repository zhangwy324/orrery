"""Every reported number: a magnitude with its unit, provenance, band and derivation."""

import math
from enum import StrEnum
from typing import Self

from pydantic import (
    Field,
    PrivateAttr,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

from orrery.common.core.contract import Contract, NonBlank
from orrery.common.core.frozenmap import FrozenMap
from orrery.common.core.units import Unit, convert


class Provenance(StrEnum):
    """Where a number came from (PRD §4.5)."""

    MEASURED = "measured"
    """Observed on the host."""
    MODELED = "modeled"
    """Produced by the performance or simulation models."""
    EXTRAPOLATED = "extrapolated"
    """Projected via scaling laws or sampling."""
    ASSUMED = "assumed"
    """Taken directly from a catalogue value or user input."""


MAX_DERIVATION_DEPTH = 32
"""How deeply derivations may nest. A deeper one could be written to JSON but not read back."""

_INPUT_NAME: TypeAdapter[str] = TypeAdapter(NonBlank)


class Derivation(Contract):
    """How a Value was produced: a formula over named input Values, and its source.

    ``formula`` is written for a reader, in terms of the input names
    (``"compute + communication + bubble"``). ``source`` names what the number rests on
    when that is not another Value: a citation, a calibration run, a catalogue entry.
    ``inputs`` is a ``FrozenMap``, sorted by name, so equal derivations serialize to the
    same bytes, and read-only; each input's name is ``NonBlank``, and a blank one is reported
    at its key, ``("inputs", name, "[key]")``, once the values parse. Derivations nest at
    most ``MAX_DERIVATION_DEPTH`` deep.
    """

    formula: NonBlank
    # The names are checked below; JSON Schema can state only their minimum length.
    # The schema states the default itself: pydantic cannot write a FrozenMap default.
    inputs: FrozenMap["Value"] = Field(
        default_factory=FrozenMap,
        json_schema_extra={"propertyNames": {"minLength": 1}, "default": {}},
    )
    source: NonBlank | None = None
    _depth: int = PrivateAttr(default=1)

    @field_validator("inputs")
    @classmethod
    def _named_inputs(cls, inputs: FrozenMap["Value"]) -> FrozenMap["Value"]:
        # Raised as a ValidationError, each error is located at its key, as pydantic
        # locates a bad dict key: ("inputs", name, "[key]").
        errors: list[InitErrorDetails] = []
        for name in inputs:
            try:
                _INPUT_NAME.validate_python(name)
            except ValidationError:
                blank = PydanticCustomError(
                    "blank_input_name", "input name {name} is blank", {"name": repr(name)}
                )
                errors.append({"type": blank, "loc": (name, "[key]"), "input": name})
        if errors:
            raise ValidationError.from_exception_data(cls.__name__, errors)
        return inputs

    @model_validator(mode="after")
    def _limit_depth(self) -> Self:
        below = [v.derivation._depth for v in self.inputs.values() if v.derivation is not None]
        # Pydantic lets a frozen model set a private attribute; pyright sees it as frozen.
        self._depth = 1 + max(below, default=0)  # pyright: ignore[reportAttributeAccessIssue]
        if self._depth > MAX_DERIVATION_DEPTH:
            raise ValueError(f"derivations nest more than {MAX_DERIVATION_DEPTH} deep")
        return self


class Value(Contract):
    """A number Orrery reports, never a bare float (ARCHITECTURE P5).

    ``Value(magnitude=3.2, unit=Unit.S, provenance=Provenance.MODELED, band=(2.9, 3.6))``.
    The magnitude and band are finite, the band contains the magnitude, and the unit is a
    ``Unit`` (in JSON, its symbol: ``"unit": "s"``). A Value has no arithmetic: a producer
    that combines Values builds the result and its ``Derivation`` explicitly.
    """

    magnitude: float = Field(allow_inf_nan=False)
    unit: Unit
    provenance: Provenance
    band: tuple[float, float] | None = None
    derivation: Derivation | None = None

    @field_validator("band")
    @classmethod
    def _finite_band(cls, band: tuple[float, float] | None) -> tuple[float, float] | None:
        if band is not None and not all(math.isfinite(edge) for edge in band):
            raise ValueError("band edges must be finite")
        return band

    @model_validator(mode="after")
    def _band_contains_magnitude(self) -> Self:
        if self.band is not None:
            low, high = self.band
            if not low <= self.magnitude <= high:
                raise ValueError(
                    f"band ({low}, {high}) does not contain the magnitude {self.magnitude}"
                )
        return self

    def to(self, unit: Unit) -> "Value":
        """This Value in ``unit``, which must measure the same dimension.

        Provenance and derivation are kept; the magnitude and band are converted. Raises
        ``UnitError`` for another dimension, and ``ValidationError`` if the converted
        magnitude overflows to infinity.
        """
        band = None
        if self.band is not None:
            band = (convert(self.band[0], self.unit, unit), convert(self.band[1], self.unit, unit))
        return Value(
            magnitude=convert(self.magnitude, self.unit, unit),
            unit=unit,
            provenance=self.provenance,
            band=band,
            derivation=self.derivation,
        )
