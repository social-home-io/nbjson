# nbjson

A fast, correct JSON library for Python, written in C++ with
[nanobind](https://github.com/wjakob/nanobind). It is a drop-in
replacement for [orjson](https://github.com/ijl/orjson): same API, same
options, same output byte for byte, same exceptions and messages.

It includes all fixes of
[meteorjson](https://github.com/trailofbits/meteorjson), Trail of Bits'
patched fork of orjson 3.13.0 (out-of-bounds writes when serializing numpy
arrays, unchecked output-size arithmetic, reference-lifetime errors,
colliding dict-key hashes, stack exhaustion on deeply nested input, …), and
parses with the latest upstream [yyjson](https://github.com/ibireme/yyjson).

```python
import nbjson

nbjson.dumps({"a": [1, 2.5, None]}, option=nbjson.OPT_INDENT_2 | nbjson.OPT_SORT_KEYS)
nbjson.loads(b'{"a": [1, 2.5, null]}')
```

Migrating from orjson is a rename: `import nbjson as orjson`.

## Features

Everything orjson 3.13 does:

- `dumps(obj, /, default=None, option=None) -> bytes` and
  `loads(bytes | bytearray | memoryview | str)`
- native `dataclass`, `datetime` / `date` / `time` (RFC 3339; zoneinfo,
  pytz, pendulum, dateutil), `enum`, `uuid.UUID`, `numpy` arrays and
  scalars, subclasses of `str` / `int` / `dict` / `list`, `nbjson.Fragment`
  for pre-serialized JSON
- every `OPT_*` flag: `APPEND_NEWLINE`, `INDENT_2`, `NAIVE_UTC`,
  `NON_STR_KEYS`, `OMIT_MICROSECONDS`, `PASSTHROUGH_DATACLASS`,
  `PASSTHROUGH_DATETIME`, `PASSTHROUGH_SUBCLASS`, `SERIALIZE_NUMPY`,
  `SORT_KEYS`, `STRICT_INTEGER`, `UTC_Z`
- `JSONEncodeError` (a `TypeError`) and `JSONDecodeError` (a
  `json.JSONDecodeError` / `ValueError`) with orjson's messages and
  positions

See orjson's documentation for the details of each option; nbjson behaves
the same.

## Compatibility testing

`tests/` is meteorjson's full test suite (orjson's suite plus the
meteorjson security regressions), run against nbjson unchanged apart from
the module name. `tests/test_differential.py` additionally compares
`dumps` output and `loads` results/errors byte for byte with
orjson/meteorjson on random documents.

## Performance

<!-- BENCH -->

Run it yourself: `python bench/bench.py` (needs `orjson`, `meteorjson`
and `numpy` installed; run outside the source tree).

## Building

```sh
pip install .                # wheel via scikit-build-core + CMake + nanobind
python -m pytest tests -n 4  # with pytest-xdist; tests need faker, pytz, numpy…
```

Python 3.12+ (CPython). Requires a C++20 compiler.

## License

MPL-2.0, see `LICENSE`. Ported from orjson and meteorjson; vendors yyjson
and zmij (both MIT). See `NOTICE`.
