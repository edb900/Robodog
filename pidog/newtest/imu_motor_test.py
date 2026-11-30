
#!/usr/bin/env python3

from pidog import Pidog
from time import sleep, monotonic
import math

# ==========================================
# CONFIGURATION
# ==========================================

STAND_SPEED = 50
TURN_SPEED = 98
HEAD_SPEED = 60

GYRO_AXIS = 0
GYRO_SIGN = 1
GYRO_LSB_PER_DPS = 16.4

ANGLE_TOLERANCE = 10
MAX_TURN_CYCLES = 15
TURN_TIMEOUT = 10

# ==========================================
# INITIALIZE PIDOG
# ==========================================

my_dog = Pidog()
sleep(0.5)


# ==========================================
# STANDING POSITION
# ==========================================

def stand_robot():

    print("Setting standing position...")

    # Stop previous body movements
    my_dog.body_stop()

    # Reset head position using original demo
    my_dog.head_move_raw(
        [[0, 0, 0]],
        immediately=False,
        speed=HEAD_SPEED
    )

    # Stand using original demonstration settings
    my_dog.do_action(
        "stand",
        step_count=1,
        speed=STAND_SPEED,
        pitch_comp=0
    )

    my_dog.wait_all_done()

    sleep(2)

    print("Standing position ready.")


# ==========================================
# READ GYROSCOPE
# ==========================================

def read_gyro():

    raw = float(my_dog.gyroData[GYRO_AXIS])

    # Convert raw values to degrees per second
    return raw / GYRO_LSB_PER_DPS


# ==========================================
# CALIBRATE GYROSCOPE
# ==========================================

def calibrate_gyro():

    print("\nCalibrating IMU...")
    print("Keep the robot stationary.")

    samples = []

    for _ in range(100):

        samples.append(read_gyro())
        sleep(0.02)

    bias = sum(samples) / len(samples)

    print(f"Gyroscope bias: {bias:.3f} deg/s")
    print("Calibration completed.")

    return bias


# ==========================================
# MEASURE ONE TURNING CYCLE
# ==========================================

def turn_once(direction, bias):

    if direction > 0:

        action = "turn_right"

    else:

        action = "turn_left"

    print(f"Executing: {action}")

    rotation = 0.0

    previous_time = monotonic()
    start_time = previous_time

    # Use original demonstration movement
    my_dog.do_action(
        action,
        step_count=1,
        speed=TURN_SPEED,
        pitch_comp=0
    )

    # Measure rotation during movement
    while True:

        now = monotonic()

        dt = now - previous_time
        previous_time = now

        rate = (read_gyro() - bias) * GYRO_SIGN

        rotation += rate * dt

        # Check timeout
        if now - start_time > TURN_TIMEOUT:

            my_dog.body_stop()
            raise RuntimeError("Turning timed out")

        # Check whether movement is complete
        if my_dog.is_legs_done():

            break

        sleep(0.01)

    my_dog.wait_all_done()

    # Measure remaining rotation
    # while the robot settles
    settle_start = monotonic()

    while monotonic() - settle_start < 0.3:

        now = monotonic()

        dt = now - previous_time
        previous_time = now

        rate = (read_gyro() - bias) * GYRO_SIGN

        rotation += rate * dt

        sleep(0.01)

    return rotation


# ==========================================
# AUTOMATIC ROTATION CONTROLLER
# ==========================================

def rotate_to_angle(target, bias):

    total_rotation = 0.0

    print("\n================================")
    print(f"Target rotation: {target:.1f} degrees")
    print("================================")

    for cycle in range(MAX_TURN_CYCLES + 1):

        # Calculate remaining heading error
        error = target - total_rotation

        print(f"\nRemaining angle: {error:.1f}")

        # Check if target has been reached
        if abs(error) <= ANGLE_TOLERANCE:

            print("\nTarget angle reached!")

            print(
                f"Final rotation: "
                f"{total_rotation:.1f} degrees"
            )

            print(
                f"Final error: "
                f"{error:.1f} degrees"
            )

            return True

        # Prevent endless turning
        if cycle == MAX_TURN_CYCLES:

            break

        # Determine rotation direction
        direction = 1 if error > 0 else -1

        print(
            f"Turn cycle: "
            f"{cycle + 1}/{MAX_TURN_CYCLES}"
        )

        # Perform and measure rotation
        measured = turn_once(direction, bias)

        print(
            f"Measured rotation: "
            f"{measured:.1f} degrees"
        )

        # Validate IMU measurement
        if not math.isfinite(measured):

            print("Invalid IMU measurement.")
            my_dog.body_stop()

            return False

        # Check minimum rotation
        if abs(measured) < 2:

            print("Insufficient rotation.")
            my_dog.body_stop()

            return False

        # Verify turning direction
        if measured * direction <= 0:

            print("Incorrect rotation direction.")
            my_dog.body_stop()

            return False

        # Update total rotation
        total_rotation += measured

        print(
            f"Total rotation: "
            f"{total_rotation:.1f} degrees"
        )

    print("\nMaximum turning cycles reached.")

    my_dog.body_stop()

    return False


# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    print("\nInitializing PiDog...")

    # Start directly in standing position
    stand_robot()

    # Confirm standing posture
    input(
        "\nCheck all four legs are even. "
        "Press Enter to continue..."
    )

    # Calibrate IMU after standing
    bias = calibrate_gyro()

    print("\n================================")
    print("     PiDog Automatic Turn Test")
    print("================================")

    while True:

        print("\nAvailable commands:")
        print("S - Stand")
        print("R - Turn right 90 degrees")
        print("L - Turn left 90 degrees")
        print("Q - Quit")

        command = input("\nEnter command: ")

        command = command.lower().strip()

        # Reset standing position
        if command == "s":

            stand_robot()

            bias = calibrate_gyro()

        # Turn right
        elif command == "r":

            rotate_to_angle(90, bias)

        # Turn left
        elif command == "l":

            rotate_to_angle(-90, bias)

        # Exit program
        elif command == "q":

            break

        else:

            print("Invalid command.")

        sleep(0.5)


# ==========================================
# SHUTDOWN
# ==========================================

except KeyboardInterrupt:

    print("\nStopping robot...")


finally:

    my_dog.body_stop()
    my_dog.close()
