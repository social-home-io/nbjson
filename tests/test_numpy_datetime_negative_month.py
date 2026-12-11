"""Negative NumPy month counts must map to the preceding year."""

import subprocess
import sys

import pytest


def test_numpy_datetime_negative_month():
    pytest.importorskip("numpy")
    code = """
import ndjson
import numpy as np

option = ndjson.OPT_SERIALIZE_NUMPY
for month in ("1969-12", "1969-11"):
    expected = ('"' + month + '-01T00:00:00"').encode()
    assert ndjson.dumps(np.datetime64(month, "M"), option=option) == expected
    array = np.array([month], dtype="datetime64[M]")
    assert ndjson.dumps(array, option=option) == b"[" + expected + b"]"
"""
    result = subprocess.run(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    test_numpy_datetime_negative_month()
