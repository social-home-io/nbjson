# SPDX-License-Identifier: MPL-2.0
# Copyright ijl (2018-2026)

import collections
import json

import pytest

import ndjson

from .util import SUPPORTS_FROZENDICT


class SubStr(str):
    pass


class SubInt(int):
    pass


class SubDict(dict):
    pass


class SubList(list):
    pass


class SubFloat(float):
    pass


class SubTuple(tuple):
    pass


class TestSubclass:
    def test_subclass_str(self):
        assert ndjson.dumps(SubStr("zxc")) == b'"zxc"'

    def test_subclass_str_invalid(self):
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(SubStr("\ud800"))

    def test_subclass_int(self):
        assert ndjson.dumps(SubInt(1)) == b"1"

    def test_subclass_int_64(self):
        for val in (9223372036854775807, -9223372036854775807):
            assert ndjson.dumps(SubInt(val)) == str(val).encode("utf-8")

    def test_subclass_int_53(self):
        for val in (9007199254740992, -9007199254740992):
            with pytest.raises(ndjson.JSONEncodeError):
                ndjson.dumps(SubInt(val), option=ndjson.OPT_STRICT_INTEGER)

    def test_subclass_dict(self):
        assert ndjson.dumps(SubDict({"a": "b"})) == b'{"a":"b"}'

    @pytest.mark.skipif(SUPPORTS_FROZENDICT is False, reason="python3.15")
    def test_subclass_frozendict(self):
        """
        frozendict subclasses are not supported

        As of 3.15b2, these do not have Py_TPFLAGS_DICT_SUBCLASS and there
        is no equivalent such as Py_TPFLAGS_FROZENDICT_SUBCLASS.
        """

        class SubFrozenDict(frozendict):  # type: ignore[name-defined]
            pass

        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(SubFrozenDict({"a": "b"}))

    def test_subclass_list(self):
        assert ndjson.dumps(SubList(["a", "b"])) == b'["a","b"]'
        ref = [True] * 512
        assert ndjson.loads(ndjson.dumps(SubList(ref))) == ref

    def test_subclass_float(self):
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(SubFloat(1.1))
        assert json.dumps(SubFloat(1.1)) == "1.1"

    def test_subclass_tuple(self):
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(SubTuple((1, 2)))
        assert json.dumps(SubTuple((1, 2))) == "[1, 2]"

    def test_namedtuple(self):
        Point = collections.namedtuple("Point", ["x", "y"])
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(Point(1, 2))

    def test_subclass_circular_dict(self):
        obj = SubDict({})
        obj["obj"] = obj
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(obj)

    def test_subclass_circular_list(self):
        obj = SubList([])
        obj.append(obj)
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(obj)

    def test_subclass_circular_nested(self):
        obj = SubDict({})
        obj["list"] = SubList([{"obj": obj}])
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(obj)


class TestSubclassPassthrough:
    def test_subclass_str(self):
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(SubStr("zxc"), option=ndjson.OPT_PASSTHROUGH_SUBCLASS)

    def test_subclass_int(self):
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(SubInt(1), option=ndjson.OPT_PASSTHROUGH_SUBCLASS)

    def test_subclass_dict(self):
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(
                SubDict({"a": "b"}), option=ndjson.OPT_PASSTHROUGH_SUBCLASS
            )

    def test_subclass_list(self):
        with pytest.raises(ndjson.JSONEncodeError):
            ndjson.dumps(
                SubList(["a", "b"]), option=ndjson.OPT_PASSTHROUGH_SUBCLASS
            )
