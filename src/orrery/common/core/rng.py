"""Named, seeded random streams: all of Orrery's randomness comes from here (P7, NFR-1)."""

import hashlib
import json
import random


class Rng:
    """A root seed and the named streams drawn from it.

    Each stream is a ``random.Random`` seeded from the root seed and the stream's name
    alone, so a stream's draws do not depend on which other streams exist, or on the
    order they were created in. Asking for the same name again returns the same stream,
    continuing where it left off, and is shared: never reseed it. Code that uses numpy
    seeds its own generator with ``seed_for(name)``.

    Python keeps ``random()`` the same across versions for a given seed; other methods
    (``choice``, ``shuffle``, ``gauss``, ...) may change between Python versions, which
    every ``RunRecord`` records.
    """

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):  # pyright: ignore[reportUnnecessaryIsInstance]
            raise TypeError(f"seed must be an int, not {type(seed).__name__}")
        self._seed = seed
        self._streams: dict[str, random.Random] = {}

    @property
    def seed(self) -> int:
        return self._seed

    def seed_for(self, name: str) -> int:
        """The 64-bit seed of the stream called ``name``: stable across runs and platforms."""
        key = json.dumps([self._seed, name]).encode("utf-8")
        return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")

    def stream(self, name: str) -> random.Random:
        """The stream called ``name``, created on first use."""
        if name not in self._streams:
            self._streams[name] = random.Random(self.seed_for(name))
        return self._streams[name]
