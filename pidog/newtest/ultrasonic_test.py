
#!/usr/bin/env python3

from robot_hat import Ultrasonic, Pin
from time import sleep
from statistics import median
import math

# ==========================================
# CONFIGURATION
# ==========================================

STOP_DISTANCE_CM = 50
SAMPLE_COUNT = 5
SAMPLE_INTERVAL = 0.1

# ==========================================
# INITIALIZE ULTRASONIC SENSOR
# ==========================================

ultrasonic = Ultrasonic(
    Pin("D1"),
    Pin("D0")
)

print("================================")
print("     Ultrasonic Sensor Test")
print("================================")
print("Press Ctrl+C to stop.\n")

# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    while True:

        readings = []

        for _ in range(SAMPLE_COUNT):

            distance = float(ultrasonic.read())

            if (
                math.isfinite(distance)
                and 0 < distance <= 400
            ):

                readings.append(distance)

            sleep(SAMPLE_INTERVAL)

        print("----------------------------")

        if len(readings) < SAMPLE_COUNT:

            print("Invalid sensor readings.")
            print("Status: BLOCKED")
            continue

        filtered_distance = median(readings)

        spread = max(readings) - min(readings)

        print(
            "Raw readings:",
            [round(x, 1) for x in readings]
        )

        print(
            f"Filtered distance: "
            f"{filtered_distance:.1f} cm"
        )

        print(f"Reading spread: {spread:.1f} cm")

        if min(readings) <= STOP_DISTANCE_CM:

            print("Status: OBSTACLE DETECTED")

        elif spread > 20:

            print("Status: UNSTABLE READINGS")

        else:

            print("Status: PATH CLEAR")

except KeyboardInterrupt:

    print("\nUltrasonic test stopped.")
