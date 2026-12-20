import random

import pytest

from orrery.common import Rng


def test_same_seed_and_name_give_the_same_draws() -> None:
    a, b = Rng(42).stream("failures"), Rng(42).stream("failures")
    assert [a.random() for _ in range(5)] == [b.random() for _ in range(5)]


def test_a_stream_does_not_depend_on_other_streams_or_their_order() -> None:
    first = Rng(7)
    first.stream("failures").random()
    failures_first = first.stream("traffic").random()
    second = Rng(7)
    traffic_alone = second.stream("traffic").random()
    assert failures_first == traffic_alone


def test_asking_for_a_stream_again_continues_it() -> None:
    rng = Rng(7)
    first = rng.stream("traffic").random()
    second = rng.stream("traffic").random()
    fresh = Rng(7).stream("traffic")
    assert [fresh.random(), fresh.random()] == [first, second]


def test_different_names_give_different_streams() -> None:
    rng = Rng(7)
    assert rng.seed_for("traffic") != rng.seed_for("failures")
    assert rng.stream("traffic").random() != rng.stream("failures").random()


def test_different_seeds_give_different_streams() -> None:
    assert Rng(1).seed_for("traffic") != Rng(2).seed_for("traffic")


def test_stream_seeds_and_first_draws_are_pinned() -> None:
    # Pinned: changing how stream seeds are derived changes every simulated result.
    assert Rng(0).seed_for("failures") == 2386842002685877643
    assert Rng(0).stream("failures").random() == 0.7082960547937598
    assert Rng(0).seed_for("é") == 13320945080215889025


def test_the_stream_seed_reproduces_the_stream() -> None:
    rng = Rng(3)
    assert random.Random(rng.seed_for("x")).random() == rng.stream("x").random()


def test_the_seed_must_be_an_int() -> None:
    with pytest.raises(TypeError, match="seed must be an int"):
        Rng(True)
    with pytest.raises(TypeError, match="seed must be an int"):
        Rng(1.5)  # pyright: ignore[reportArgumentType]
    assert Rng(5).seed == 5
