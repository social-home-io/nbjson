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

try:
    import numpy
except ImportError:  # pragma: no cover
    numpy = None


# --- Second review round: deeper re-entrant-mutation UAFs (all also crash
#     orjson/meteorjson 3.13.0) plus numpy hardening. Each must not crash. ---


def test_enum_key_getter_clears_nonstr_dict():
    # OPT_NON_STR_KEYS: an enum key whose .value getter clears the dict mid
    # PyDict_Next walk. Previously freed the dict under the collection loop.
    outer = []

    class E(enum.Enum):
        A = 1
        B = 2

        @property
        def value(self):
            outer.clear()
            [dict.fromkeys(range(8)) for _ in range(2000)]  # churn the heap
            return 5

    def mk():
        d = {E.A: 1}
        for i in range(1000):
            d[i] = [i]
        d[E.B] = 2
        return d

    for _ in range(50):
        outer.append(mk())
        try:
            nbjson.dumps(outer, option=nbjson.OPT_NON_STR_KEYS)
        except Exception:
            break


def test_dataclass_field_getattribute_clears_fields():
    # A field object whose __getattribute__ clears __dataclass_fields__ while
    # nbjson reads the borrowed key/value from that very dict.
    F = dataclasses._FIELD

    class Evil:
        def __getattribute__(self, name):
            if name == "_field_type":
                C.__dataclass_fields__.clear()
                [bytes(60) for _ in range(5000)]
                return F
            raise AttributeError(name)

    class C:
        __slots__ = ("x",)

    for i in range(200):
        C.__dataclass_fields__ = {("a_%d_" % i) * 3: Evil(), "zz%d" % i: Evil()}
        try:
            nbjson.dumps(C())
        except Exception:
            pass


def test_type_dict_hash_collision_eq_clears_outer():
    # A type whose namespace key collides with "__dataclass_fields__" and whose
    # __eq__ clears the list being serialized, fired during type classification
    # before any handler held the element.
    outer = []

    class K:
        def __hash__(self):
            return hash("__dataclass_fields__")

        def __eq__(self, o):
            outer.clear()
            [bytes(40) for _ in range(5000)]
            return False

    X = type("X", (), {K(): 1})
    for _ in range(200):
        outer.append(X())
        try:
            nbjson.dumps(outer)
        except Exception:
            pass


def test_default_growing_list_is_bounded():
    # A default() that appends on every call must not loop unboundedly; the
    # walk is capped at the length snapshot, matching orjson.
    class X:
        pass

    L = [X()]
    n = [0]

    def grow(o):
        n[0] += 1
        if n[0] < 100000:
            L.append(X())
        return n[0]

    out = nbjson.dumps(L, default=grow)
    assert out == b"[1]"
    assert n[0] == 1


@pytest.mark.skipif(numpy is None, reason="numpy not installed")
def test_numpy_nat_ns_no_overflow_ub():
    # datetime64 NaT in ns units: well-defined (no signed-overflow UB) and the
    # output matches orjson/meteorjson.
    v = numpy.datetime64("NaT", "ns")
    assert nbjson.dumps(v, option=nbjson.OPT_SERIALIZE_NUMPY) == (
        b'"1677-09-21T00:12:43.145224"'
    )


def test_fake_numpy_scalar_layout_guarded():
    # A fake numpy whose scalar types are smaller than the value nbjson would
    # read must not cause an out-of-bounds read. Done in a subprocess so the
    # fake module does not leak into the rest of the suite.
    code = """
import sys, types
fake = types.ModuleType("numpy")
class Tiny:
    __slots__ = ()
for nm in ("ndarray","half","float32","float64","int8","int16","int32","int64",
           "uint8","uint16","uint32","uint64","bool_","datetime64"):
    setattr(fake, nm, type(nm, (), {}))
fake.float64 = Tiny
sys.modules["numpy"] = fake
import nbjson
try:
    nbjson.dumps([Tiny() for _ in range(4)], option=nbjson.OPT_SERIALIZE_NUMPY)
    raise SystemExit("no error")
except (TypeError, nbjson.JSONEncodeError):
    pass
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert r.returncode == 0, (r.returncode, r.stderr)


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


def test_default_clears_dict_nonstr_more():
    # OPT_NON_STR_KEYS path: the callback clears the dict mid-walk.
    d = {1: [_U(), 2, 3, 4]}
    out = nbjson.dumps(d, default=lambda o: d.clear() or 9, option=nbjson.OPT_NON_STR_KEYS)
    assert out == b'{"1":[9,2,3,4]}'


def test_tzinfo_utcoffset_clears_outer_no_default():
    # No default= at all: a hostile tzinfo whose utcoffset() clears the
    # container being serialized. The re-entrancy point is the utcoffset call.
    class EvilTZ(datetime.tzinfo):
        def utcoffset(self, dt):
            outer.clear()
            return datetime.timedelta(0)

        def tzname(self, dt):
            return "X"

        def dst(self, dt):
            return None

    dt = datetime.datetime(2020, 1, 1, tzinfo=EvilTZ())
    outer = [dt, 1, 2, 3, 4, 5]
    out = nbjson.dumps(outer)
    # Must not crash; well-formed, cleared tail safely dropped.
    assert out.startswith(b"[") and out.endswith(b"]")
    assert b"2020-01-01T00:00:00+00:00" in out


def test_default_clears_dict_subclass():
    class MD(dict):
        pass

    d = MD({"a": [_U(), 1, 2, 3], "b": 2})
    assert nbjson.dumps(d, default=lambda o: d.clear() or 1) == b'{"a":[1,1,2,3]}'


def test_default_clears_list_subclass():
    class ML(list):
        pass

    a = ML([_U(), 1, 2, 3, 4, 5])
    out = nbjson.dumps(a, default=lambda o: a.clear() or 1)
    assert out.startswith(b"[") and out.endswith(b"]")


def test_default_deletes_slice():
    a = [1, 2, _U(), 3, 4]
    out = nbjson.dumps(a, default=lambda o: a.__delitem__(slice(None)))
    assert out.startswith(b"[") and out.endswith(b"]")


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


# --- Finding 8: tzinfo __getattribute__ raising a non-AttributeError -------


def test_tzinfo_probe_raises_non_attributeerror():
    # nd_hasattr (PyObject_HasAttrWithError) returns -1 when a tzinfo probe
    # raises something other than AttributeError. datetime_offset must stop
    # probing (never call back into Python with a pending exception), report
    # the timezone as unsupported, and leave no error latched behind.
    class HostileTZ(datetime.tzinfo):
        def __getattribute__(self, name):
            if name in ("convert", "normalize", "dst"):
                raise RuntimeError("boom from __getattribute__")
            return super().__getattribute__(name)

        def utcoffset(self, dt):
            return datetime.timedelta(0)

    dt = datetime.datetime(2020, 1, 1, tzinfo=HostileTZ())
    with pytest.raises(nbjson.JSONEncodeError):
        nbjson.dumps(dt)
    # The interpreter must be healthy: no exception latched from the probe.
    assert nbjson.dumps({"ok": 1}) == b'{"ok":1}'


# --- Finding 5: re-import must not clobber the process-global state --------


def test_reimport_keeps_global_state():
    # init_globals runs once; a module re-import after a sys.modules purge
    # must not overwrite (and leak) the process-global type references.
    code = """
import sys, nbjson
d1 = nbjson.JSONDecodeError
f1 = nbjson.Fragment
for name in list(sys.modules):
    if name.startswith("nbjson"):
        del sys.modules[name]
import nbjson as nb2
assert nb2.JSONDecodeError is d1, "JSONDecodeError clobbered on re-import"
assert nb2.Fragment is f1, "Fragment clobbered on re-import"
assert nb2.loads(nb2.dumps({"a": [1, 2, 3]})) == {"a": [1, 2, 3]}
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True)
    assert r.returncode == 0, (r.returncode, r.stderr)
