# SPDX-License-Identifier: MPL-2.0

import subprocess
import sys

import pytest

# Smallest stack limits (KiB) to try. The interpreter alone needs roughly
# 80-100 KiB to start, depending on the CPython version and architecture
# (3.15 on x86_64 and 3.14 on aarch64 already fail at 96 KiB), so the test
# uses the smallest limit at which importing nbjson and a shallow loads()
# work, and requires the deeply nested loads() to work there too.
_LIMITS = (96, 112, 128, 160, 192, 256)


def _run(limit_kib, code):
    return subprocess.run(
        ["sh", "-c", f'ulimit -s {limit_kib}; exec "$1" -c "$2"', "sh", sys.executable, code],
        check=False,
        capture_output=True,
    )


def test_deep_loads_with_small_stack():
    if sys.platform != "linux":
        pytest.skip("ulimit -s applies to the main thread on Linux")

    baseline = "import nbjson\nassert nbjson.loads(b'[0]') == [0]\n"
    limit = next((k for k in _LIMITS if _run(k, baseline).returncode == 0), None)
    assert limit is not None, "the interpreter does not start with a 256 KiB stack"

    for opening, closing in ((b"[", b"]"), (b'{"a":', b"}")):
        payload = opening * 1024 + b"0" + closing * 1024
        code = (
            "import nbjson\n"
            f"value = nbjson.loads({payload!r})\n"
            "for _ in range(1024):\n"
            "    value = value[0] if isinstance(value, list) else value['a']\n"
            "assert value == 0\n"
        )
        result = _run(limit, code)
        assert result.returncode == 0, (limit, result.returncode, result.stderr)


if __name__ == "__main__":
    test_deep_loads_with_small_stack()
