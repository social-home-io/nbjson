# SPDX-License-Identifier: MPL-2.0

import subprocess
import sys


def test_uuid_missing_int_does_not_crash():
    code = """
import uuid
import nbjson

value = uuid.UUID(int=0)
object.__delattr__(value, 'int')
try:
    nbjson.dumps(value)
except nbjson.JSONEncodeError:
    pass
else:
    raise AssertionError('invalid UUID serialized')
"""
    result = subprocess.run([sys.executable, "-c", code], check=False)
    assert result.returncode == 0, result.returncode


if __name__ == "__main__":
    test_uuid_missing_int_does_not_crash()
