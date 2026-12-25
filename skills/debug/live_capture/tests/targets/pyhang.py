# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Live-capture acceptance target: one thread spins in busy_loop, main writes a heartbeat.
Usage: pyhang.py <heartbeat-file>"""
import sys
import threading
import time


def busy_loop():
    x = 0
    while True:
        x += 1


def main():
    hb = sys.argv[1]
    threading.Thread(target=busy_loop, daemon=True).start()
    n = 0
    while True:
        n += 1
        with open(hb, "w") as f:
            f.write(str(n))
        time.sleep(0.2)


if __name__ == "__main__":
    main()
