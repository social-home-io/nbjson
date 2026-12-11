"""Regression for the NumPy array-interface ownership boundary."""

import ctypes
import subprocess
import sys
from types import ModuleType

import ndjson


class Interface(ctypes.Structure):
    _fields_ = [
        ("two", ctypes.c_int),
        ("nd", ctypes.c_int),
        ("typekind", ctypes.c_char),
        ("itemsize", ctypes.c_int),
        ("flags", ctypes.c_int),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("data", ctypes.c_void_p),
        ("descr", ctypes.c_void_p),
    ]


def _run_regression():
    shape = (ctypes.c_ssize_t * 1)(1)
    strides = (ctypes.c_ssize_t * 1)(1)
    data = ctypes.c_ubyte(7)
    interface = Interface(
        2, 1, b"u", 1, 0x201, shape, strides, ctypes.addressof(data), None
    )
    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p)
    new_capsule.restype = ctypes.py_object
    capsule = new_capsule(ctypes.addressof(interface), None, None)

    class Array:
        @property
        def __array_struct__(self):
            return capsule

    numpy = ModuleType("numpy")
    for name in (
        "half",
        "float32",
        "float64",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "bool_",
        "datetime64",
    ):
        setattr(numpy, name, int)
    numpy.__dict__["ndarray"] = Array
    sys.modules["numpy"] = numpy

    assert ndjson.dumps(Array(), option=ndjson.OPT_SERIALIZE_NUMPY) == b"[7]"
    assert interface.two == 2


def test_numpy_array_interface_is_not_decrefed():
    result = subprocess.run(
        [sys.executable, __file__, "--child"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        _run_regression()
    else:
        test_numpy_array_interface_is_not_decrefed()
