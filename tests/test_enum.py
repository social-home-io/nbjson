# SPDX-License-Identifier: MPL-2.0
# Copyright ijl (2020-2025)

import datetime
import enum
import subprocess
import sys
import weakref

import pytest

import ndjson


class StrEnum(str, enum.Enum):
    AAA = "aaa"


class IntEnum(int, enum.Enum):
    ONE = 1


class IntEnumEnum(enum.IntEnum):
    ONE = 1


class IntFlagEnum(enum.IntFlag):
    ONE = 1


class FlagEnum(enum.Flag):
    ONE = 1


class AutoEnum(enum.auto):
    A = "a"


class FloatEnum(float, enum.Enum):
    ONE = 1.1


class Custom:
    def __init__(self, val):
        self.val = val


def default(obj):
    if isinstance(obj, Custom):
        return obj.val
    raise TypeError


class UnspecifiedEnum(enum.Enum):
    A = "a"
    B = 1
    C = FloatEnum.ONE
    D = {"d": IntEnum.ONE}  # noqa: RUF012
    E = Custom("c")
    F = datetime.datetime(1970, 1, 1)


class TestEnum:
    @pytest.mark.parametrize("as_key", [False, True])
    def test_value_getter_error_does_not_crash(self, as_key):
        script = f"""
from enum import Enum
import ndjson

class Item(Enum):
    VALUE = 1

    @property
    def value(self):
        raise ValueError("value unavailable")

member = Item.VALUE
if {as_key!r}:
    ndjson.dumps({{member: 1}}, option=ndjson.OPT_NON_STR_KEYS)
else:
    ndjson.dumps(member)
"""
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=False
        )
        assert result.returncode != 0
        assert "value unavailable" in result.stderr

    def test_value_getter_result_is_released(self):
        refs = []

        class Box(list):
            pass

        class Item(enum.Enum):
            VALUE = 1

            @property
            def value(self):
                result = Box([1])
                refs.append(weakref.ref(result))
                return result

        for _ in range(10):
            assert ndjson.dumps(Item.VALUE) == b"[1]"
        assert all(ref() is None for ref in refs)

    def test_cannot_subclass(self):
        """
        enum.Enum cannot be subclassed

        obj->ob_type->ob_base will always be enum.EnumMeta
        """
        with pytest.raises(TypeError):

            class Subclass(StrEnum):  # type: ignore
                B = "b"

    def test_arbitrary_enum(self):
        assert ndjson.dumps(UnspecifiedEnum.A) == b'"a"'
        assert ndjson.dumps(UnspecifiedEnum.B) == b"1"
        assert ndjson.dumps(UnspecifiedEnum.C) == b"1.1"
        assert ndjson.dumps(UnspecifiedEnum.D) == b'{"d":1}'

    def test_custom_enum(self):
        assert ndjson.dumps(UnspecifiedEnum.E, default=default) == b'"c"'

    def test_enum_options(self):
        assert (
            ndjson.dumps(UnspecifiedEnum.F, option=ndjson.OPT_NAIVE_UTC)
            == b'"1970-01-01T00:00:00+00:00"'
        )

    def test_int_enum(self):
        assert ndjson.dumps(IntEnum.ONE) == b"1"

    def test_intenum_enum(self):
        assert ndjson.dumps(IntEnumEnum.ONE) == b"1"

    def test_intflag_enum(self):
        assert ndjson.dumps(IntFlagEnum.ONE) == b"1"

    def test_flag_enum(self):
        assert ndjson.dumps(FlagEnum.ONE) == b"1"

    def test_auto_enum(self):
        assert ndjson.dumps(AutoEnum.A) == b'"a"'

    def test_float_enum(self):
        assert ndjson.dumps(FloatEnum.ONE) == b"1.1"

    def test_str_enum(self):
        assert ndjson.dumps(StrEnum.AAA) == b'"aaa"'

    def test_bool_enum(self):
        with pytest.raises(TypeError):

            class BoolEnum(bool, enum.Enum):  # type: ignore
                TRUE = True

    def test_non_str_keys_enum(self):
        assert (
            ndjson.dumps({StrEnum.AAA: 1}, option=ndjson.OPT_NON_STR_KEYS)
            == b'{"aaa":1}'
        )
        assert (
            ndjson.dumps({IntEnum.ONE: 1}, option=ndjson.OPT_NON_STR_KEYS)
            == b'{"1":1}'
        )
