# SPDX-License-Identifier: MPL-2.0

import subprocess
import sys


def test_deep_loads_with_small_stack():
    if sys.platform != "linux":
        return

    for opening, closing in ((b"[", b"]"), (b'{"a":', b"}")):
        payload = opening * 1024 + b"0" + closing * 1024
        code = (
            "import nbjson\n"
            f"value = nbjson.loads({payload!r})\n"
            "for _ in range(1024):\n"
            "    value = value[0] if isinstance(value, list) else value['a']\n"
            "assert value == 0\n"
        )
        result = subprocess.run(
            ["sh", "-c", 'ulimit -s 96; exec "$1" -c "$2"', "sh", sys.executable, code],
            check=False,
            capture_output=True,
        )
        assert result.returncode == 0, (result.returncode, result.stderr)


if __name__ == "__main__":
    test_deep_loads_with_small_stack()
