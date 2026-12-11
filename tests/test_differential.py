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


# Strings long enough for the 16-byte blocks of the escaper, with every tail
# length, and with characters to escape at every offset.
ESCAPED = ['"', "\\", "\n", "\x00", "\x1f", "\x7f", "é", "€", "𝄞"]


def test_dumps_str_every_length_and_offset():
    for length in range(0, 70):
        plain = ("abcdefghij" * 7)[:length]
        for opt in (0, ndjson.OPT_INDENT_2):
            assert ndjson.dumps(plain, option=opt) == ref.dumps(plain, option=opt)
            assert ndjson.dumps({plain: plain}, option=opt) == ref.dumps(
                {plain: plain}, option=opt
            )
        for pos in range(length):
            for ch in ESCAPED:
                s = plain[:pos] + ch + plain[pos + 1 :]
                assert ndjson.dumps(s) == ref.dumps(s), repr(s)
                assert ndjson.dumps({s: [s]}) == ref.dumps({s: [s]}), repr(s)


@pytest.mark.parametrize("seed", range(10))
def test_dumps_long_random_strings(seed):
    rng = random.Random(seed)
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789 " * 4 + '"\\\n\t\x01é€𝄞'
    for _ in range(300):
        s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 300)))
        assert ndjson.dumps(s) == ref.dumps(s)
        assert ndjson.loads(ndjson.dumps(s)) == s


def test_dumps_int_every_digit_count():
    values = {0, 2**63 - 1, -(2**63), 2**64 - 1}
    for digits in range(1, 21):
        for v in (10**digits, 10**digits - 1, 10**digits + 1, 10**digits // 3):
            if v < 2**64:
                values.add(v)
            if -v >= -(2**63):
                values.add(-v)
    rng = random.Random(7)
    for _ in range(5000):
        values.add(rng.randrange(10 ** rng.randint(1, 19)))
    for v in sorted(values):
        assert ndjson.dumps(v) == ref.dumps(v), v
        assert ndjson.dumps({v: v}, option=ndjson.OPT_NON_STR_KEYS) == ref.dumps(
            {v: v}, option=ref.OPT_NON_STR_KEYS
        ), v


def test_dumps_float_format_boundaries():
    values = []
    for edge in (1e-4, 1e-5, 1e15, 1e16, 1e17, 2.0**53, 1.0, 0.0, 123456.0):
        lo = hi = edge
        for _ in range(50):
            values += [lo, hi, -lo, -hi]
            lo = math.nextafter(lo, -math.inf)
            hi = math.nextafter(hi, math.inf)
    rng = random.Random(11)
    for _ in range(5000):
        values.append(float(rng.randint(-(10**17), 10**17)))
        values.append(rng.randint(-(10**9), 10**9) / 1000)
        values.append(rng.uniform(0, 2e-4))
        values.append(rng.uniform(9e15, 2e16))
    for f in values:
        assert ndjson.dumps(f) == ref.dumps(f), repr(f)
        assert ndjson.dumps({f: 0}, option=ndjson.OPT_NON_STR_KEYS) == ref.dumps(
            {f: 0}, option=ref.OPT_NON_STR_KEYS
        ), repr(f)


def test_dumps_numpy_floats_match_reference():
    numpy = pytest.importorskip("numpy")
    rng = numpy.random.default_rng(3)
    edges = [1e-4, 1e-5, 1e6, 1e7, 1e8, 16777216.0, 1.0, 0.0, 0.1, 1e15, 1e16]
    for dtype in (numpy.float64, numpy.float32, numpy.float16):
        parts = [
            rng.random(500) * 1000,
            rng.standard_normal(500) * 1e-5,
            rng.integers(-(10**8), 10**8, 500).astype(numpy.float64),
            numpy.array(edges),
            -numpy.array(edges),
            numpy.frombuffer(rng.bytes(8 * 500), dtype=numpy.float64),
        ]
        with numpy.errstate(over="ignore", invalid="ignore"):
            arr = numpy.concatenate(parts).astype(dtype)
            near = numpy.concatenate(
                [numpy.nextafter(arr[-2200:], dtype(numpy.inf)),
                 numpy.nextafter(arr[-2200:], dtype(-numpy.inf))]
            )
        for a in (arr, near, arr.reshape(2, -1)):
            for opt in (0, ndjson.OPT_INDENT_2):
                assert ndjson.dumps(
                    a, option=opt | ndjson.OPT_SERIALIZE_NUMPY
                ) == ref.dumps(a, option=opt | ref.OPT_SERIALIZE_NUMPY)
        for x in arr[:200]:
            assert ndjson.dumps(
                x, option=ndjson.OPT_SERIALIZE_NUMPY
            ) == ref.dumps(x, option=ref.OPT_SERIALIZE_NUMPY)


def test_dumps_output_size_around_buffer_limits():
    # The writer starts in a small inline buffer and moves to the heap.
    for size in list(range(1000, 1050)) + list(range(4040, 4110)) + [8191, 70000]:
        for value in ("x" * size, [1] * (size // 2), ["ab"] * (size // 5),
                      {"k" * size: None}, [0.5] * (size // 4)):
            for opt in (0, ndjson.OPT_APPEND_NEWLINE, ndjson.OPT_INDENT_2):
                assert ndjson.dumps(value, option=opt) == ref.dumps(value, option=opt)


def test_dumps_nested_empty_and_scalars_in_containers():
    values = [[], {}, [[]], [{}], {"a": []}, {"a": {}}, [[], {}, [[], [{}]]],
              (), ((),), [None, True, False, 1, -1, 1.5, "s", [], {}],
              {"a": None, "b": True, "c": False, "d": 1, "e": 1.5, "f": "s"}]
    for value in values:
        for opt in OPTS:
            assert ndjson.dumps(value, option=opt) == ref.dumps(value, option=opt)
    # the depth limit applies to empty containers too
    for depth in range(250, 258):
        for leaf in ([], {}, 1):
            nested = leaf
            for _ in range(depth):
                nested = [nested]
            results = []
            for lib in (ndjson, ref):
                try:
                    results.append(lib.dumps(nested))
                except lib.JSONEncodeError as exc:
                    results.append(str(exc))
            assert results[0] == results[1], (depth, leaf)


@pytest.mark.parametrize("seed", range(10))
def test_loads_non_ascii_strings(seed):
    # str equality compares the storage kind first, so `==` against strings
    # Python built itself also proves ours are stored canonically.
    rng = random.Random(seed)
    pools = [
        "abc xyz",                       # ASCII
        "abc éèüöÿ\x80",                 # Latin-1 only
        "abc é€日本語のテキスト\u0100\uffff",  # BMP
        "abc é日本𝄞😀\U0010ffff",          # astral
    ]
    for _ in range(400):
        pool = rng.choice(pools)
        strings = [
            "".join(rng.choice(pool) for _ in range(rng.randint(0, 40)))
            for _ in range(rng.randint(1, 8))
        ]
        value = {s: [s, s[::-1]] for s in strings}
        for doc in (ref.dumps(value), __import__("json").dumps(value).encode()):
            for got in (ndjson.loads(doc), ndjson.loads(doc.decode())):
                assert got == value == ref.loads(doc), doc
                assert list(got) == list(value)
                for key, (first, second) in got.items():
                    assert hash(key) == hash(first) == hash(second[::-1])
                    assert value[key] == [first, second]
                    assert key.isascii() == first.isascii() == all(
                        ord(c) < 128 for c in key
                    )


def test_loads_container_shapes():
    rng = random.Random(5)
    for width in list(range(0, 40)) + [100, 1000]:
        obj = {f"key{i}": i for i in range(width)}
        doc = ref.dumps(obj)
        assert ndjson.loads(doc) == obj and list(ndjson.loads(doc)) == list(obj)
        # duplicate keys: the last one wins, order is that of first sight
        dup = b"{" + b",".join(
            b'"k%d":%d' % (rng.randrange(max(1, width // 2)), i) for i in range(width)
        ) + b"}"
        assert list(ndjson.loads(dup).items()) == list(ref.loads(dup).items())
        arr = [[[]] * (i % 3) for i in range(width)] + [{}] * (width % 5)
        assert ndjson.loads(ref.dumps(arr)) == arr
    for depth in (1, 31, 32, 33, 34, 100, 1000, 1023, 1024, 1025, 2000):
        for doc in (b"[" * depth + b"]" * depth,
                    b'{"a":' * depth + b"1" + b"}" * depth,
                    b'[{"a":' * depth + b"[]" + b"}]" * depth):
            results = []
            for lib in (ndjson, ref):
                try:
                    results.append(lib.loads(doc))
                except lib.JSONDecodeError as exc:
                    results.append((exc.msg, exc.pos))
            assert results[0] == results[1], (depth, doc[:8])


def test_dumps_datetime_from_raw_state():
    # datetime accepts pickle state without range checks; every field must
    # still be written from its value, never looked up out of range.
    import datetime

    values = []
    rng = random.Random(13)
    for _ in range(300):
        year = rng.choice([1, 9, 99, 999, 1000, 9999, 10000, 65535, 2026])
        rest = [rng.choice([0, 1, 9, 59, 60, 99, 100, 200, 255]) for _ in range(4)]
        us = rng.choice([0, 1, 999999, 1000000, 16777215, 123456])
        head = [year >> 8, year & 0xFF, rng.randint(1, 12)]
        tail = [us >> 16, (us >> 8) & 0xFF, us & 0xFF]
        values.append(datetime.datetime(bytes(head + rest + tail)))
        values.append(datetime.date(bytes(head + rest[:1])))
        values.append(datetime.time(bytes([rng.randint(0, 23)] + rest[2:] + tail)))
    for value in values:
        for opt in (0, ndjson.OPT_OMIT_MICROSECONDS, ndjson.OPT_NAIVE_UTC):
            assert ndjson.dumps(value, option=opt) == ref.dumps(value, option=opt)
            opt |= ndjson.OPT_NON_STR_KEYS
            assert ndjson.dumps({value: 1}, option=opt) == ref.dumps(
                {value: 1}, option=opt
            )
