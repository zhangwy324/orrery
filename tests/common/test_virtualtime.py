import math
from typing import Any

import pytest
from pydantic import ValidationError

from orrery.common import Contract, VirtualTime


class _Stamped(Contract):
    t: VirtualTime


def test_a_virtual_time_is_seconds_that_compare_as_numbers() -> None:
    assert VirtualTime(0) == 0.0
    assert VirtualTime(90.5) > VirtualTime(3)
    assert VirtualTime(90.5) - VirtualTime(0.5) == 90.0
    assert isinstance(VirtualTime(3), float)
    assert repr(VirtualTime(3)) == "VirtualTime(3.0)"


@pytest.mark.parametrize("bad", [-1, -0.001, math.inf, math.nan, True, "3", None, 10**400])
def test_a_virtual_time_is_finite_and_non_negative(bad: Any) -> None:
    with pytest.raises(ValueError):
        VirtualTime(bad)


def test_a_virtual_time_field_reads_back_as_a_virtual_time() -> None:
    stamped = _Stamped(t=VirtualTime(12.25))
    text = stamped.model_dump_json()
    assert text == '{"t":12.25}'
    back = _Stamped.model_validate_json(text)
    assert back == stamped
    assert type(back.t) is VirtualTime


@pytest.mark.parametrize("text", ['{"t": -1}', '{"t": "3"}', '{"t": true}', '{"t": NaN}'])
def test_a_virtual_time_field_refuses_what_is_not_a_time(text: str) -> None:
    with pytest.raises(ValidationError):
        _Stamped.model_validate_json(text)


def test_negative_zero_is_the_lab_start_and_writes_as_zero() -> None:
    assert _Stamped(t=VirtualTime(-0.0)).model_dump_json() == '{"t":0.0}'
    assert _Stamped.model_validate_json('{"t": -0.0}').model_dump_json() == '{"t":0.0}'


def test_a_virtual_time_field_parses_an_integer_number_of_seconds() -> None:
    assert type(_Stamped.model_validate_json('{"t": 7}').t) is VirtualTime
