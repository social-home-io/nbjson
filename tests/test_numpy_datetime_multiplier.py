"""An unsupported NumPy datetime unit must not abort Python."""

import subprocess
import sys

import pytest


def test_numpy_datetime_multiplier_raises():
    pytest.importorskip("numpy")
    code = """
import nbjson
import numpy as np

assert nbjson.dumps(
    np.array([0], dtype="datetime64[D]"), option=nbjson.OPT_SERIALIZE_NUMPY
) == b'["1970-01-01T00:00:00"]'
for value in (np.array([0], dtype="datetime64[2D]"), np.datetime64(0, "2D")):
    try:
        nbjson.dumps(value, option=nbjson.OPT_SERIALIZE_NUMPY)
    except TypeError:
        pass
    else:
        raise AssertionError("expected an unsupported-unit error")
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    test_numpy_datetime_multiplier_raises()
