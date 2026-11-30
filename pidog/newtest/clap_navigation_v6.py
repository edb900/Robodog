
#!/usr/bin/env python3

import math

from time import sleep, monotonic
from statistics import median

# Import working sound and IMU controller
import clap_navigation as nav


# ==========================================
# CONFIGURATION
# ==========================================

WALK_SPEED = 98
MAX_WALK_STEPS = 20

WALK_TIMEOUT = 10
APPROACH_TIMEOUT = 60

# Desired clearance between nose and object
TARGET_GAP_CM = 5

# Conservative estimate of sensor-to-nose offset
SENSOR_OFFSET_CM = 8.2

# Additional margin for movement and stopping
STOP_MARGIN_CM = 3

STOP_DISTANCE_CM = (
    TARGET_GAP_CM
    + SENSOR_OFFSET_CM
    + STOP_MARGIN_CM
)

MAX_DISTANCE_CM = 400

FRONT_TOLERANCE = 20
VERIFY_TIMEOUT = 10

SETTLE_TIME = 1.5
ULTRASONIC_INTERVAL = 0.08

DISTANCE_SAMPLES = 5
MAX_SAMPLE_RETRIES = 2


# ==========================================
# READ ULTRASONIC SENSOR
# ==========================================

def read_distance():

    try:

        distance = float(
            nav.my_dog.ultrasonic.read()
        )

        if not math.isfinite(distance):
            return None

        if distance <= 0:
            return None

        if distance > MAX_DISTANCE_CM:
            return None

        return distance

    except Exception as error:

        print(f"Ultrasonic error: {error}")

        return None


# ==========================================
# FILTER ULTRASONIC MEASUREMENTS
# ==========================================

def filtered_distance():

    for attempt in range(MAX_SAMPLE_RETRIES):

        readings = []

        for _ in range(DISTANCE_SAMPLES):

            distance = read_distance()

            if distance is not None:

                readings.append(distance)

                # Never filter out a nearby obstacle
                if distance <= STOP_DISTANCE_CM:

                    return distance

            sleep(ULTRASONIC_INTERVAL)

        print(
            "Raw readings:",
            [round(x, 1) for x in readings]
        )

        # Require all measurements to be valid
        if len(readings) < DISTANCE_SAMPLES:

            print("Invalid readings. Retrying...")

            continue

        result = median(readings)

        print(
            f"Filtered distance: "
            f"{result:.1f} cm"
        )

        # Do not reject distant readings simply
        # because their spread is greater than 20 cm

        return result

    return None


# ==========================================
# CONTINUOUS FORWARD APPROACH
# ==========================================

def walk_forward():

    print("\n================================")
    print("     AUTOMATIC APPROACH")
    print("================================")

    print(
        f"Target nose clearance: "
        f"{TARGET_GAP_CM} cm"
    )

    print(
        f"Sensor stopping threshold: "
        f"{STOP_DISTANCE_CM:.1f} cm"
    )

    completed_steps = 0

    approach_start = monotonic()

    try:

        while completed_steps < MAX_WALK_STEPS:

            # Check total approach time
            if (
                monotonic() - approach_start
                > APPROACH_TIMEOUT
            ):

                print("Approach timeout.")

                return False

            # Check distance while stationary
            distance = filtered_distance()

            if distance is None:

                print("Unable to measure distance.")
                print("Stopping for safety.")

                return False

            if distance <= STOP_DISTANCE_CM:

                print("\nTARGET DISTANCE REACHED")
                print(f"Distance: {distance:.1f} cm")

                return True

            print(
                f"\nWalking cycle: "
                f"{completed_steps + 1}/"
                f"{MAX_WALK_STEPS}"
            )

            start_time = monotonic()

            # Execute working forward gait
            nav.my_dog.do_action(
                "forward",
                step_count=1,
                speed=WALK_SPEED,
                pitch_comp=0
            )

            # Monitor distance during movement
            while not nav.my_dog.is_legs_done():

                if (
                    monotonic() - start_time
                    > WALK_TIMEOUT
                ):

                    raise RuntimeError(
                        "Walking timed out."
                    )

                distance = read_distance()

                if distance is None:

                    raise RuntimeError(
                        "Invalid distance during walking."
                    )

                print(f"Distance: {distance:.1f} cm")

                # Immediately request a stop
                # when the object is too close
                if distance <= STOP_DISTANCE_CM:

                    nav.my_dog.body_stop()

                    print("\nTARGET DISTANCE REACHED")

                    print(
                        f"Sensor distance: "
                        f"{distance:.1f} cm"
                    )

                    print(
                        f"Estimated nose clearance: "
                        f"{max(0, distance - SENSOR_OFFSET_CM):.1f} cm"
                    )

                    # An interrupted gait may leave
                    # the robot in an unstable posture
                    raise SystemExit(
                        "Approach stopped. "
                        "Check posture before restarting."
                    )

                sleep(ULTRASONIC_INTERVAL)

            nav.my_dog.wait_all_done()

            completed_steps += 1

            # Allow vibrations to settle
            sleep(0.3)

        print("\nMaximum walking cycles reached.")

        return True

    finally:

        nav.my_dog.body_stop()

        print(
            f"Completed walking cycles: "
            f"{completed_steps}"
        )

        sleep(SETTLE_TIME)


# ==========================================
# SOUND NAVIGATION
# ==========================================

def navigate(ears, device, rate):

    front_confirmation = None

    print("\n================================")
    print("   PIDOG CLAP NAVIGATION")
    print("================================")

    print("One side clap: Rotate")
    print("Two front claps: Approach")
    print("Target nose clearance: 5 cm")
    print("Automatic obstacle stopping enabled")
    print("Press Ctrl+C to stop.")

    while True:

        # Wait for one validated clap
        target = nav.listen_one(
            ears,
            device,
            rate
        )

        # ==================================
        # FRONT SOUND
        # ==================================

        if abs(target) <= FRONT_TOLERANCE:

            now = monotonic()

            print("\nSound detected in FRONT.")

            if (
                front_confirmation is None
                or now - front_confirmation
                > VERIFY_TIMEOUT
            ):

                front_confirmation = now

                print("Front confirmation: 1/2")

                print(
                    "Clap again when READY "
                    "to begin approaching."
                )

                sleep(nav.CLAP_COOLDOWN)

                continue

            front_confirmation = None

            print("Front confirmation: 2/2")

            # Automatically approach the object
            walk_forward()

            print("\nWaiting for next clap.")

        # ==================================
        # LEFT, RIGHT OR BACK SOUND
        # ==================================

        else:

            front_confirmation = None

            if target > 0:

                print(
                    f"Turning RIGHT "
                    f"{abs(target):.1f} degrees"
                )

            else:

                print(
                    f"Turning LEFT "
                    f"{abs(target):.1f} degrees"
                )

            # Keep existing working IMU controller
            measured = nav.move(target)

            print(
                f"Measured rotation: "
                f"{measured:.1f} degrees"
            )

            print("\nWaiting for next clap.")


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    nav.navigate = navigate

    nav.main()
