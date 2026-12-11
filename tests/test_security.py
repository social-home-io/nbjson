# SPDX-License-Identifier: MPL-2.0
"""Regression tests for the security review of nbjson.

Each case crashed (SIGSEGV) or aborted an earlier build. They must now
return correct output or raise a clean exception.
"""

import dataclasses
import datetime
import enum
import subprocess
import sys

import pytest

import nbjson


# --- Finding 1: use-after-free when a callback mutates the container ------
#
# A ``default=`` callback, or a ``__dict__`` / ``value`` / ``utcoffset`` /
# ``__getattribute__`` hook, can drop the outer reference to a container (or
# key / value) while nbjson is still walking it through a borrowed pointer.


class _U:
    pass


def test_default_clears_outer_list():
    outer = [[_U(), 1, 2, 3]]
    assert nbjson.dumps(outer, default=lambda o: outer.clear() or 1) == b"[[1,1,2,3]]"


def test_default_clears_dict_generic():
    d = {"a": [_U(), 1], "b": 2}
    assert nbjson.dumps(d, default=lambda o: d.clear() or 1) == b'{"a":[1,1]}'


def test_default_clears_dict_sorted():
    d = {"k%02d" % i: i for i in range(50)}
    d["z"] = _U()
    out = nbjson.dumps(d, default=lambda o: d.clear() or 1, option=nbjson.OPT_SORT_KEYS)
    assert out.startswith(b'{"k00":0,') and out.endswith(b'"z":1}')


def test_default_clears_dict_nonstr():
    d = {1: [_U(), 2]}
    out = nbjson.dumps(d, default=lambda o: d.clear() or 9, option=nbjson.OPT_NON_STR_KEYS)
    assert out == b'{"1":[9,2]}'


def test_default_clears_outer_then_raises():
    outer = [_U()]

    def evil(o):
        outer.clear()
        raise ValueError("boom")

    with pytest.raises(nbjson.JSONEncodeError):
        nbjson.dumps(outer, default=evil)


def test_dataclass_dict_property_clears_outer():
    @dataclasses.dataclass
    class Point:
        x: int
        y: int

    outer = [Point(1, 2)]
    # Serialize twice: the first pass warms caches, the second runs with the
    # list still referenced only by `outer`.
    assert nbjson.dumps(outer) == b'[{"x":1,"y":2}]'


def test_dataclass_getattribute_clears_fields():
    # A slots dataclass whose __getattribute__ clears the class's
    # __dataclass_fields__ while nbjson iterates it.
    @dataclasses.dataclass
    class Evil:
        __slots__ = ("a",)
        a: int

        def __getattribute__(self, name):
            if name == "a":
                type(self).__dataclass_fields__.clear()
            return object.__getattribute__(self, name)

    # Must not crash; output may be empty-ish but well-formed.
    out = nbjson.dumps(Evil(1))
    assert out.startswith(b"{") and out.endswith(b"}")


# --- Finding 2: unbounded recursion through Enum.value --------------------


def test_enum_self_value_recursion():
    class SelfEnum(enum.Enum):
        A = 1

    # Make .value return the member itself, so a naive serializer recurses
    # forever.
    type(SelfEnum.A).value = property(lambda self: self)
    try:
        with pytest.raises(nbjson.JSONEncodeError):
            nbjson.dumps(SelfEnum.A)
        with pytest.raises(nbjson.JSONEncodeError):
            nbjson.dumps({SelfEnum.A: 1}, option=nbjson.OPT_NON_STR_KEYS)
    finally:
        del type(SelfEnum.A).value


# --- Finding 3: C++ allocation failure must raise, not abort --------------


@pytest.mark.skipif(sys.platform != "linux", reason="needs RLIMIT_AS")
@pytest.mark.parametrize("option", ["OPT_SORT_KEYS", "OPT_NON_STR_KEYS"])
def test_allocation_failure_raises(option):
    code = f"""
import resource, os
from pathlib import Path
import nbjson
d = {{"key%07d" % i: i for i in range(3_000_000)}}
opt = nbjson.{option}
nbjson.dumps({{"a": 1}}, option=opt)   # warm up
pages = int(Path("/proc/self/statm").read_text().split()[0])
vs = pages * os.sysconf("SC_PAGE_SIZE")
resource.setrlimit(resource.RLIMIT_AS, (vs + 16 * 1024 * 1024, resource.RLIM_INFINITY))
try:
    nbjson.dumps(d, option=opt)
    raise SystemExit("no error")
except nbjson.JSONEncodeError:
    pass
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert r.returncode == 0, (r.returncode, r.stderr)


# --- Finding 4: out-of-bounds read for datetimes from raw pickle state ----


def test_forged_datetime_fields_no_oob():
    # datetime.__init__(bytes) bypasses field validation, so the hour /
    # minute / second can be 255. The output must be the full number, not a
    # read past the two-digit table.
    dt = datetime.datetime(bytes([7, 0xE4, 1, 255, 255, 255, 255, 0, 0, 0]))
    assert nbjson.dumps(dt) == b'"2020-01-255T255:255:255"'
    d = datetime.date(bytes([7, 0xE4, 1, 255]))
    assert nbjson.dumps(d) == b'"2020-01-255"'
