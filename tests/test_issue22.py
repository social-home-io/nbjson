# SPDX-License-Identifier: MPL-2.0

from datetime import time

import nbjson


def test_time_microseconds_keep_leading_zero():
    value = time(12, 34, 56, 10_000)
    assert nbjson.dumps(value) == b'"12:34:56.010000"'
    assert (
        nbjson.dumps({value: 1}, option=nbjson.OPT_NON_STR_KEYS)
        == b'{"12:34:56.010000":1}'
    )


if __name__ == "__main__":
    test_time_microseconds_keep_leading_zero()
