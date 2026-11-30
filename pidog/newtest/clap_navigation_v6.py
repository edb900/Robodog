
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

# Estimated sensor-to-nose offset
SENSOR_OFFSET_CM = 8.2

# Additional stopping margin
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
ULTRASONIC_INTERVAL = 0.1

AUTO_RESUME = True
POST_STOP_SETTLE_TIME = 2.0

# Stationary ultrasonic filtering
DISTANCE_SAMPLES = 5
MIN_VALID_SAMPLES = 3
MAX_SAMPLE_RETRIES = 3
MAX_PARTIAL_SPREAD = 10

# Temporary invalid reading handling
MAX_INVALID_READINGS = 3
INVALID_RETRY_DELAY = 0.1
MAX_INVALID_TIME = 0.3

# Require valid readings near the obstacle
CAUTION_DISTANCE_CM = 40


# ==========================================
# READ ULTRASONIC SENSOR
# ==========================================

def read_distance():

    try:

        # Use PiDog's built-in distance function.
        # Do not access the ultrasonic hardware
        # directly because PiDog already has
        # a background ultrasonic thread.

        distance = float(
            nav.my_dog.read_distance()
        )

        # Reject invalid measurements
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

                # Never ignore a nearby obstacle
                if distance <= STOP_DISTANCE_CM:

                    return distance

            sleep(ULTRASONIC_INTERVAL)

        print(
            "Raw readings:",
            [round(x, 1) for x in readings]
        )

        print(
            f"Valid readings: "
            f"{len(readings)}/{DISTANCE_SAMPLES}"
        )

        # Require at least three valid readings
        if len(readings) < MIN_VALID_SAMPLES:

            print(
                f"Insufficient valid readings. "
                f"Retrying ({attempt + 1}/"
                f"{MAX_SAMPLE_RETRIES})..."
            )

            continue

        result = median(readings)

        spread = max(readings) - min(readings)

        # If some readings are missing, accept
        # them only when the remaining readings
        # are consistent and safely far away.
        if len(readings) < DISTANCE_SAMPLES:

            if (
                spread > MAX_PARTIAL_SPREAD
                or min(readings) <= CAUTION_DISTANCE_CM
            ):

                print(
                    "Incomplete or uncertain "
                    "readings. Retrying..."
                )

                continue

            print(
                "Accepting consistent "
                "partial readings."
            )

        print(
            f"Filtered distance: "
            f"{result:.1f} cm"
        )

        # Use closest reading near an obstacle
        if min(readings) <= CAUTION_DISTANCE_CM:

            result = min(readings)

            print(
                f"Close-range distance: "
                f"{result:.1f} cm"
            )

        return result

    return None


# ==========================================
# DISPLAY STOPPING DISTANCE
# ==========================================

def display_target_reached(distance):

    clearance = max(
        0,
        distance - SENSOR_OFFSET_CM
    )

    print("\n================================")
    print("     STOPPING THRESHOLD REACHED")
    print("================================")

    print(
        f"Sensor distance: "
        f"{distance:.1f} cm"
    )

    print(
        f"Estimated nose clearance: "
        f"{clearance:.1f} cm"
    )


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

            # ==================================
            # CHECK TOTAL APPROACH TIME
            # ==================================

            if (
                monotonic() - approach_start
                > APPROACH_TIMEOUT
            ):

                print("Approach timeout.")

                return False

            # ==================================
            # CHECK DISTANCE BEFORE WALKING
            # ==================================

            distance = filtered_distance()

            if distance is None:

                print("Unable to measure distance.")
                print("Stopping for safety.")

                return False

            # Check whether the target is reached
            # while the robot is stationary
            if distance <= STOP_DISTANCE_CM:

                display_target_reached(distance)

                print("Destination reached.")

                return True

            # Save most recent valid measurement
            last_valid_distance = distance
            last_valid_time = monotonic()

            invalid_count = 0

            print(
                f"\nWalking cycle: "
                f"{completed_steps + 1}/"
                f"{MAX_WALK_STEPS}"
            )

            start_time = monotonic()

            # ==================================
            # START FORWARD MOVEMENT
            # ==================================

            nav.my_dog.do_action(
                "forward",
                step_count=1,
                speed=WALK_SPEED,
                pitch_comp=0
            )

            # ==================================
            # MONITOR WHILE WALKING
            # ==================================

            while not nav.my_dog.is_legs_done():

                # Check walking timeout
                if (
                    monotonic() - start_time
                    > WALK_TIMEOUT
                ):

                    nav.my_dog.body_stop()

                    raise SystemExit(
                        "Walking timed out. "
                        "Check robot posture."
                    )

                # Check total approach timeout
                if (
                    monotonic() - approach_start
                    > APPROACH_TIMEOUT
                ):

                    nav.my_dog.body_stop()

                    raise SystemExit(
                        "Approach timed out. "
                        "Check robot posture."
                    )

                distance = read_distance()

                # ==================================
                # HANDLE INVALID READINGS
                # ==================================

                if distance is None:

                    invalid_count += 1

                    print(
                        f"Invalid reading "
                        f"({invalid_count}/"
                        f"{MAX_INVALID_READINGS})."
                    )

                    # Do not continue blindly near
                    # an obstacle
                    if (
                        last_valid_distance
                        <= CAUTION_DISTANCE_CM
                    ):

                        nav.my_dog.body_stop()

                        raise SystemExit(
                            "Distance reading lost "
                            "near obstacle. "
                            "Check robot posture."
                        )

                    # Stop after repeated invalid
                    # readings or excessive delay
                    if (
                        invalid_count
                        >= MAX_INVALID_READINGS
                        or monotonic() - last_valid_time
                        >= MAX_INVALID_TIME
                    ):

                        nav.my_dog.body_stop()

                        raise SystemExit(
                            "Ultrasonic readings lost. "
                            "Check robot posture."
                        )

                    print(
                        "Retrying ultrasonic sensor..."
                    )

                    sleep(INVALID_RETRY_DELAY)

                    continue

                # ==================================
                # VALID READING RECEIVED
                # ==================================

                if invalid_count > 0:

                    print(
                        "Ultrasonic reading recovered."
                    )

                invalid_count = 0

                last_valid_distance = distance
                last_valid_time = monotonic()

                print(
                    f"Distance: {distance:.1f} cm"
                )

                # ==================================
                # STOPPING DISTANCE CHECK
                # ==================================

                if distance <= STOP_DISTANCE_CM:

                    # Stop forward movement
                    nav.my_dog.body_stop()

                    display_target_reached(distance)

                    # Allow the robot to settle
                    sleep(POST_STOP_SETTLE_TIME)

                    print("\nDestination reached.")

                    if AUTO_RESUME:

                        print("Automatically resuming listening.")

                    else:

                        print("Check that all four legs are stable.")

                        input("Press Enter to resume listening...")

                    return True

                sleep(ULTRASONIC_INTERVAL)

            # ==================================
            # COMPLETE CURRENT GAIT CYCLE
            # ==================================

            nav.my_dog.wait_all_done()

            completed_steps += 1

            print(
                f"Walking cycle "
                f"{completed_steps} completed."
            )

            # Allow vibrations to settle
            sleep(0.5)

        print("\nMaximum walking cycles reached.")

        return False

    finally:

        # Ensure motor movement stops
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

    print(
        f"Target nose clearance: "
        f"{TARGET_GAP_CM} cm"
    )

    print(
        f"Sensor stopping threshold: "
        f"{STOP_DISTANCE_CM:.1f} cm"
    )

    print("Built-in ultrasonic reader enabled")
    print("Improved ultrasonic filtering enabled")
    print("Automatic obstacle stopping enabled")
    print("Temporary sensor error recovery enabled")
    print("Return-to-listening enabled")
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

            # First front clap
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

            # Second front clap
            front_confirmation = None

            print("Front confirmation: 2/2")

            # Automatically approach the object
            result = walk_forward()

            if result:

                print("\nApproach finished.")

            else:

                print("\nApproach interrupted.")

            front_confirmation = None

            print("\nWaiting for next clap.")

        # ==================================
        # LEFT, RIGHT OR BACK SOUND
        # ==================================

        else:

            # Reset front clap confirmation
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
