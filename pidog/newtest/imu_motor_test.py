
from pidog import Pidog
from time import sleep, monotonic
import math

# ==========================================
# CONFIGURATION
# ==========================================

TURN_SPEED = 98

GYRO_AXIS = 0
GYRO_SIGN = 1
GYRO_LSB_PER_DPS = 16.4

ANGLE_TOLERANCE = 10
MAX_TURN_CYCLES = 15
TURN_TIMEOUT = 10

my_dog = Pidog()


# ==========================================
# READ GYROSCOPE
# ==========================================

def read_gyro():

    raw = float(my_dog.gyroData[GYRO_AXIS])

    return raw / GYRO_LSB_PER_DPS


# ==========================================
# CALIBRATE GYROSCOPE
# ==========================================

def calibrate_gyro():

    print("Calibrating IMU...")
    print("Keep the robot stationary.")

    samples = []

    for _ in range(100):

        samples.append(read_gyro())
        sleep(0.02)

    bias = sum(samples) / len(samples)

    print(f"Gyroscope bias: {bias:.3f} deg/s")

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

    my_dog.do_action(
        action,
        step_count=1,
        speed=TURN_SPEED
    )

    # Measure rotation during movement
    while True:

        now = monotonic()
        dt = now - previous_time
        previous_time = now

        rate = (read_gyro() - bias) * GYRO_SIGN

        rotation += rate * dt

        if my_dog.is_legs_done():
            break

        if now - start_time > TURN_TIMEOUT:
            raise RuntimeError("Turning timed out")

        sleep(0.01)

    my_dog.wait_all_done()

    # Measure remaining rotation while settling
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

    print("\n============================")
    print(f"Target rotation: {target:.1f} degrees")
    print("============================")

    for cycle in range(MAX_TURN_CYCLES + 1):

        error = target - total_rotation

        print(f"\nRemaining angle: {error:.1f}")

        if abs(error) <= ANGLE_TOLERANCE:

            print("\nTarget angle reached!")

            print(
                f"Final rotation: "
                f"{total_rotation:.1f} degrees"
            )

            return True

        if cycle == MAX_TURN_CYCLES:
            break

        direction = 1 if error > 0 else -1

        print(f"Turn cycle: {cycle + 1}")

        measured = turn_once(direction, bias)

        print(
            f"Measured rotation: "
            f"{measured:.1f} degrees"
        )

        # Validate measurement
        if not math.isfinite(measured):

            print("Invalid IMU measurement.")
            return False

        if abs(measured) < 2:

            print("Insufficient rotation.")
            return False

        if measured * direction <= 0:

            print("Incorrect rotation direction.")
            return False

        total_rotation += measured

        print(
            f"Total rotation: "
            f"{total_rotation:.1f} degrees"
        )

    print("\nMaximum turning cycles reached.")

    return False


# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    print("Initializing PiDog...")

    # Reset to sitting position
    print("Resetting leg positions...")
    my_dog.do_action("sit", speed=50)
    my_dog.wait_all_done()
    sleep(1)

    # Stand on all four legs
    print("Standing up...")
    my_dog.do_action("stand", speed=60)
    my_dog.wait_all_done()

    # Center head
    my_dog.head_move([[0, 0, 0]], speed=60)

    # Center tail
    my_dog.tail_move([[0]], speed=60)

    my_dog.wait_all_done()

    # Allow robot to stabilize
    sleep(3)

    # Confirm standing posture
    input("Check legs are even. Press Enter to continue...")

    # Calibrate IMU
    bias = calibrate_gyro()

    print("\n================================")
    print("     PiDog Automatic Turn Test")
    print("================================")

    while True:

        print("\nR - Turn right 90 degrees")
        print("L - Turn left 90 degrees")
        print("Q - Quit")

        command = input("\nEnter command: ")

        command = command.lower().strip()

        if command == "r":

            rotate_to_angle(90, bias)

        elif command == "l":

            rotate_to_angle(-90, bias)

        elif command == "q":

            break

        else:

            print("Invalid command.")

        sleep(1)


except KeyboardInterrupt:

    print("\nStopping robot...")


finally:

    my_dog.close()
