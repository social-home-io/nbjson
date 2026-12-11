# SPDX-License-Identifier: MPL-2.0

import gc
import tracemalloc

import nbjson


def test_duplicate_long_keys_do_not_leak():
    key = b"q" * 80
    payload = b'{"' + key + b'":1,"' + key + b'":2}'
    for _ in range(100):
        nbjson.loads(payload)

    gc.collect()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    for _ in range(5_000):
        nbjson.loads(payload)
    gc.collect()
    growth = tracemalloc.get_traced_memory()[0] - before
    tracemalloc.stop()

    assert growth < 50_000, growth
    assert nbjson.loads(payload) == {"q" * 80: 2}


if __name__ == "__main__":
    test_duplicate_long_keys_do_not_leak()
