# SPDX-License-Identifier: MPL-2.0
"""Compare ndjson with orjson and meteorjson.

    python bench/bench.py [--quick]

Uses orjson's standard fixtures (data/*.json.xz) plus small payloads that
look like what a web app sends every request. Reports the median of
several repeats; lower is better.
"""

import dataclasses
import datetime
import importlib
import importlib.util
import lzma
import statistics
import sys
import timeit
import uuid
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
LIBS = [m for m in ("ndjson", "orjson", "meteorjson") if importlib.util.find_spec(m)]
mods = {name: importlib.import_module(name) for name in LIBS}


def fixture(name):
    return lzma.decompress((DATA / f"{name}.json.xz").read_bytes())


@dataclasses.dataclass
class Member:
    id: int
    name: str
    joined: datetime.datetime
    roles: list
    uid: uuid.UUID


def small_payload():
    return {
        "type": "post",
        "id": "4f9c0b9e-3d7c-4b66-9a6c-0d4b6e1c2a11",
        "author": {"id": 42, "name": "Ada", "avatar": None},
        "text": "Hello from the household — café \U0001f600",
        "reactions": {"like": 3, "love": 1},
        "tags": ["family", "trip", "2026"],
        "score": 12.5,
        "pinned": False,
    }


def time_it(fn, number, repeat):
    return statistics.median(timeit.repeat(fn, number=number, repeat=repeat)) / number


def main():
    quick = "--quick" in sys.argv
    repeat = 5 if quick else 11
    cases = []
    for name in ("twitter", "github", "citm_catalog", "canada"):
        raw = fixture(name)
        obj = mods[LIBS[0]].loads(raw)
        cases.append((f"loads {name}.json", lambda m, raw=raw: m.loads(raw), 20))
        cases.append((f"dumps {name}.json", lambda m, obj=obj: m.dumps(obj), 20))
    sp = small_payload()
    sp_raw = mods[LIBS[0]].dumps(sp)
    cases.append(("dumps small dict", lambda m: m.dumps(sp), 100_000))
    cases.append(("loads small dict", lambda m: m.loads(sp_raw), 100_000))
    members = [
        Member(i, f"user{i}", datetime.datetime(2026, 1, 1, 12, 0, i % 60,
               tzinfo=datetime.timezone.utc), ["member"], uuid.UUID(int=i))
        for i in range(100)
    ]
    cases.append(("dumps 100 dataclasses", lambda m: m.dumps(members), 2_000))
    cases.append(("dumps sorted+indent twitter",
                  lambda m, obj=mods[LIBS[0]].loads(fixture("twitter")):
                  m.dumps(obj, option=m.OPT_SORT_KEYS | m.OPT_INDENT_2), 20))
    try:
        import numpy

        arr = numpy.random.default_rng(1).random((512, 512))
        cases.append(("dumps numpy 512x512 f64",
                      lambda m: m.dumps(arr, option=m.OPT_SERIALIZE_NUMPY), 3))
    except ImportError:
        pass

    if quick:
        cases = [(n, f, max(1, k // 10)) for n, f, k in cases]

    header = f"{'case':32}" + "".join(f"{lib:>14}" for lib in LIBS)
    header += "   ndjson/orjson"
    print(header)
    print("-" * len(header))
    ratios = []
    for name, fn, number in cases:
        row = {}
        for lib in LIBS:
            m = mods[lib]
            fn(m)  # warm up
            row[lib] = time_it(lambda: fn(m), number, repeat)
        line = f"{name:32}" + "".join(f"{row[lib] * 1e6:12.2f}us" for lib in LIBS)
        if "orjson" in row:
            r = row["ndjson"] / row["orjson"]
            ratios.append(r)
            line += f"   {r:8.2f}x"
        print(line, flush=True)
    if ratios:
        geo = statistics.geometric_mean(ratios)
        print(f"\ngeometric mean ndjson/orjson: {geo:.2f}x (lower is faster)")


if __name__ == "__main__":
    main()
