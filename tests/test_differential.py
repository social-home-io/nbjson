# SPDX-License-Identifier: MPL-2.0
"""Byte-for-byte comparison with orjson/meteorjson on random inputs."""

import math
import random
import struct

import pytest

import ndjson

ref = None
for _name in ("meteorjson", "orjson"):
    try:
        ref = __import__(_name)
        break
    except ImportError:
        pass

pytestmark = pytest.mark.skipif(ref is None, reason="needs orjson or meteorjson")

OPTS = [
    0,
    ndjson.OPT_INDENT_2,
    ndjson.OPT_SORT_KEYS,
    ndjson.OPT_NON_STR_KEYS,
    ndjson.OPT_INDENT_2 | ndjson.OPT_SORT_KEYS | ndjson.OPT_APPEND_NEWLINE,
]


def rand_float(rng):
    kind = rng.random()
    if kind < 0.4:
        bits = rng.getrandbits(64)
        f = struct.unpack("<d", struct.pack("<Q", bits))[0]
        return 0.0 if math.isnan(f) else f
    if kind < 0.7:
        return rng.uniform(-1e6, 1e6)
    return float(f"{rng.randint(1, 9999)}e{rng.randint(-25, 25)}")


def rand_str(rng):
    alphabet = ["a", "Z", "0", " ", '"', "\\", "\n", "\t", "\x00", "\x1f", "\x7f",
                "é", "€", "𝄞", "日本", "/", " "]
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 20)))


def rand_value(rng, depth=0):
    r = rng.random()
    if depth > 4 or r < 0.5:
        return rng.choice([
            None, True, False,
            rng.randint(-(2**63), 2**64 - 1),
            rng.randint(-1000, 1000),
            rand_float(rng),
            rand_str(rng),
        ])
    if r < 0.75:
        return [rand_value(rng, depth + 1) for _ in range(rng.randint(0, 6))]
    return {rand_str(rng): rand_value(rng, depth + 1) for _ in range(rng.randint(0, 6))}


@pytest.mark.parametrize("seed", range(40))
def test_dumps_matches_reference(seed):
    rng = random.Random(seed)
    for _ in range(200):
        value = rand_value(rng)
        for opt in OPTS:
            assert ndjson.dumps(value, option=opt) == ref.dumps(value, option=opt)


@pytest.mark.parametrize("seed", range(20))
def test_floats_match_reference(seed):
    rng = random.Random(seed)
    for _ in range(5000):
        f = rand_float(rng)
        assert ndjson.dumps(f) == ref.dumps(f), repr(f)


@pytest.mark.parametrize("seed", range(20))
def test_loads_matches_reference(seed):
    rng = random.Random(seed)
    for _ in range(200):
        doc = ref.dumps(rand_value(rng))
        assert ndjson.loads(doc) == ref.loads(doc)
        # truncated / corrupted input raises the same way
        cut = doc[: rng.randint(0, len(doc))]
        mutated = bytearray(doc)
        if mutated:
            mutated[rng.randrange(len(mutated))] = rng.randrange(256)
        for bad in (cut, bytes(mutated)):
            try:
                expected = ("ok", ref.loads(bad))
            except ref.JSONDecodeError as exc:
                expected = ("err", exc.msg, exc.pos)
            try:
                got = ("ok", ndjson.loads(bad))
            except ndjson.JSONDecodeError as exc:
                got = ("err", exc.msg, exc.pos)
            if expected[0] == "ok" and got[0] == "ok":
                a, b = expected[1], got[1]
                assert a == b or (a != a and b != b)
            else:
                assert got[0] == expected[0], (bad, expected, got)
