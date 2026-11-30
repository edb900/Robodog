
#!/usr/bin/env python3

import math
from time import sleep, monotonic

# Import our working navigation controller
import clap_navigation_v3 as nav

# ==========================================
# CONFIGURATION
# ==========================================

WALK_SPEED = 98
WALK_STEPS = 1
WALK_TIMEOUT = 10

STOP_DISTANCE_CM = 35
MAX_DISTANCE_CM = 400

FRONT_TOLERANCE = 20
VERIFY_TIMEOUT = 10

SETTLE_TIME = 1.5
ULTRASONIC_INTERVAL = 0.08


# ==========================================
# READ ULTRASONIC SENSOR
# ==========================================

def read_distance():

    try:

        distance = float(
            nav.my_dog.ultrasonic.read()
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
# CHECK FOR OBSTACLES
# ==========================================

def clear_path():

    distance = read_distance()

    if distance is None:

        print("Invalid ultrasonic reading.")
        print("Forward movement blocked.")

        return False

    print(f"Distance: {distance:.1f} cm")

    if distance <= STOP_DISTANCE_CM:

        print("OBSTACLE DETECTED!")

        return False

    return True


# ==========================================
# FORWARD WALKING
# ==========================================

def walk_forward():

    print("\n================================")
    print("     FORWARD WALKING")
    print("================================")

    print("Checking for obstacles...")

    # Confirm that the path is clear
    # using two consecutive measurements
    for _ in range(2):

        if not clear_path():

            print("Cannot walk forward.")

            return False

        sleep(ULTRASONIC_INTERVAL)

    try:

        for step in range(WALK_STEPS):

            if not clear_path():

                return False

            print(
                f"Walking cycle: "
                f"{step + 1}/{WALK_STEPS}"
            )

            start_time = monotonic()

            # Use the original PiDog forward gait
            nav.my_dog.do_action(
                "forward",
                step_count=1,
                speed=WALK_SPEED,
                pitch_comp=0
            )

            # Monitor obstacles during walking
            while not nav.my_dog.is_legs_done():

                # Prevent endless movement
                if (
                    monotonic() - start_time
                    > WALK_TIMEOUT
                ):

                    nav.my_dog.body_stop()

                    raise RuntimeError(
                        "Forward movement timed out."
                    )

                # Stop if an obstacle is detected
                if not clear_path():

                    nav.my_dog.body_stop()

                    print("EMERGENCY WALK STOP")

                    raise RuntimeError(
                        "Obstacle or invalid reading "
                        "during walking. Check posture."
                    )

                sleep(ULTRASONIC_INTERVAL)

            nav.my_dog.wait_all_done()

        print("\nForward movement completed.")

        return True

    finally:

        # Stop body movement
        nav.my_dog.body_stop()

        # Allow motor vibrations to settle
        sleep(SETTLE_TIME)


# ==========================================
# SOUND NAVIGATION CONTROLLER
# ==========================================

def navigate(ears, device, rate):

    front_confirmation = None

    print("\n================================")
    print("   PIDOG CLAP NAVIGATION V4")
    print("================================")

    print("Side clap: Turn toward sound")
    print("Two front claps: Walk forward")
    print("Ultrasonic obstacle detection enabled")
    print("Press Ctrl+C to stop.")

    while True:

        # Wait for a validated clap using V3
        target = nav.listen_one(
            ears,
            device,
            rate
        )

        # The microphone stream is now closed.
        # Motor noise cannot queue new claps.

        # ==================================
        # FRONT SOUND DETECTED
        # ==================================

        if abs(target) <= FRONT_TOLERANCE:

            now = monotonic()

            print("\nSound detected in FRONT.")

            # Require another front clap
            # before allowing forward movement
            if (
                front_confirmation is None
                or now - front_confirmation
                > VERIFY_TIMEOUT
            ):

                front_confirmation = now

                print("Front confirmation: 1/2")

                print(
                    "Clap again when READY "
                    "to move forward."
                )

                sleep(nav.CLAP_COOLDOWN)

                continue

            # Second front clap confirmed
            front_confirmation = None

            print("Front confirmation: 2/2")

            walk_forward()

            print("\nWaiting for next clap.")

        # ==================================
        # LEFT, RIGHT, OR BACK DETECTED
        # ==================================

        else:

            # Reset previous front confirmation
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

            # Reuse working V3 IMU controller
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

    # Replace only the navigation behavior.
    # Keep V3 hardware initialization,
    # standing position, IMU controller,
    # sound detection and shutdown functions.

    nav.navigate = navigate

    nav.main()
