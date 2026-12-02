#!/usr/bin/env python3
"""Stationary ultrasonic comparison; no PiDog motors, no library edits."""
import argparse
import math
import statistics
import time
from robot_hat import Pin, Ultrasonic


def trial(sensor, count, interval, timeout):
    sensor.timeout = timeout
    readings = []
    for i in range(count):
        started = time.monotonic()
        # One attempt, so retry bursts cannot contaminate the comparison.
        raw = sensor._read()
        readings.append(raw)
        print(f'{i+1:03d}: {raw:7.2f} cm' if 2 <= raw <= 400 else f'{i+1:03d}: INVALID ({raw})', flush=True)
        time.sleep(max(0.0, interval - (time.monotonic() - started)))
    valid = [x for x in readings if math.isfinite(x) and 2 <= x <= 400]
    print(f'Valid: {len(valid)}/{count}; -1: {readings.count(-1)}; -2: {readings.count(-2)}')
    if valid:
        print(f'Median: {statistics.median(valid):.2f} cm; min/max: {min(valid):.2f}/{max(valid):.2f} cm')
    return len(valid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=40)
    args = parser.parse_args()
    if not 5 <= args.samples <= 500:
        parser.error('samples must be 5–500')
    sensor = Ultrasonic(Pin('D1'), Pin('D0'), timeout=.017)
    try:
        for label, timeout, interval in [('A: 17 ms timeout, 60 ms interval', .017, .060), ('B: 30 ms timeout, 60 ms interval', .030, .060), ('C: 30 ms timeout, 100 ms interval', .030, .100)]:
            print('\n'+label, flush=True)
            time.sleep(.2)
            trial(sensor, args.samples, interval, timeout)
    finally:
        sensor.close()

if __name__ == '__main__':
    main()
