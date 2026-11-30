
from pidog import Pidog
from time import sleep, monotonic
import math

# ==========================================
# CONFIGURATION
# ==========================================

TURN_SPEED = 90
WALK_SPEED = 90

ANGLE_TOLERANCE = 15
MAX_TURN_CYCLES = 15

FORWARD_STEPS = 3
STOP_DISTANCE = 35  # centimeters

# IMU configuration
# These values may need calibration
GYRO_AXIS = 0
GYRO_SIGN = 1
GYRO_SCALE = 1.0

# Initialize PiDog
my_dog = Pidog()


# ==========================================
# ANGLE CALCULATION
# ==========================================

def signed_angle(angle):
    """
    Convert an angle into the range -180 to 180.
    Positive = right
    Negative = left
    """
    return (angle + 180) % 360 - 180


def calibrate_angle(raw_angle):
    """
    Correct sound direction using measured
    calibration data.
    """

    points = [
        (-109, -90),
        (-8, 0),
        (64, 90),
        (142, 180),
        (251, 270),
        (352, 360)
    ]

    angle = signed_angle(raw_angle)

    if angle < -109:
        angle += 360

    for i in range(len(points) - 1):

        x1, y1 = points[i]
        x2, y2 = points[i + 1]

        if x1 <= angle <= x2:

            corrected = y1 + (
                (angle - x1) / (x2 - x1)
            ) * (y2 - y1)

            return signed_angle(corrected)

    return signed_angle(raw_angle)


# ==========================================
# IMU MEASUREMENT
# ==========================================

def read_gyro():
    """
    Read angular velocity from the IMU.
    """

    gyro = my_dog.gyroData

    return float(gyro[GYRO_AXIS]) * GYRO_SCALE


def calibrate_gyro():
    """
    Measure gyroscope bias while stationary.
    """

    print("Calibrating IMU. Keep robot still.")

    samples = []

    for _ in range(100):

        samples.append(read_gyro())
        sleep(0.02)

    bias = sum(samples) / len(samples)

    print(f"Gyroscope bias: {bias:.2f}")

    return bias


# ==========================================
# PERFORM AND MEASURE ONE TURN
# ==========================================

def turn_once(direction, bias):

    if direction > 0:

        action = "turn_right"
        print("Turning right...")

    else:

        action = "turn_left"
        print("Turning left...")

    rotation = 0.0

    previous_time = monotonic()
    start_time = previous_time

    # Start turning
    my_dog.do_action(
        action,
        step_count=1,
        speed=TURN_SPEED
    )

    # Measure rotation while legs are moving
    while True:

        current_time = monotonic()
        dt = current_time - previous_time

        rate = read_gyro() - bias

        rotation += rate * dt * GYRO_SIGN

        previous_time = current_time

        # Check whether movement is complete
        if my_dog.is_legs_done():
            break

        # Prevent endless turning
        if current_time - start_time > 10:
            raise RuntimeError("Turn timed out")

        sleep(0.01)

    my_dog.wait_all_done()

    sleep(0.3)

    return rotation


# ==========================================
# ROTATE TOWARD SOUND
# ==========================================

def rotate_to_sound(target, bias):

    total_rotation = 0.0

    for cycle in range(MAX_TURN_CYCLES + 1):

        # Calculate remaining heading error
        error = signed_angle(
            target - total_rotation
        )

        print(
            f"Remaining angle: {error:.1f} degrees"
        )

        # Check whether robot is aligned
        if abs(error) <= ANGLE_TOLERANCE:

            print("Target heading reached!")
            return True

        if cycle == MAX_TURN_CYCLES:
            break

        # Determine turning direction
        direction = 1 if error > 0 else -1

        print(
            f"Turn cycle {cycle + 1}/"
            f"{MAX_TURN_CYCLES}"
        )

        # Perform one turning cycle
        measured = turn_once(direction, bias)

        print(
            f"Measured turn: {measured:.1f} degrees"
        )

        # Validate IMU measurement
        if not math.isfinite(measured):

            print("Invalid IMU measurement.")
            return False

        if abs(measured) < 2:

            print("Insufficient rotation detected.")
            return False

        # Verify gyroscope direction
        if measured * direction <= 0:

            print("Incorrect IMU direction.")
            print("Check GYRO_AXIS and GYRO_SIGN.")

            return False

        # Update total rotation
        total_rotation += measured

        print(
            f"Total rotation: "
            f"{total_rotation:.1f} degrees"
        )

    print("Maximum turning cycles reached.")

    return False


# ==========================================
# MOVE FORWARD WITH OBSTACLE DETECTION
# ==========================================

def move_forward():

    print("Starting forward movement...")

    for step in range(FORWARD_STEPS):

        # Correct ultrasonic function
        distance = my_dog.ultrasonic.read()

        print(f"Distance: {distance:.1f} cm")

        # Check for invalid distance readings
        if not math.isfinite(distance) or distance <= 0:

            print("Invalid distance reading.")
            print("Stopping forward movement.")

            break

        # Check for nearby obstacles
        if distance <= STOP_DISTANCE:

            print("Obstacle detected!")
            print("Stopping forward movement.")

            break

        # Check sensor measurement range
        if distance > 400:

            print("Distance outside sensor range.")
            break

        # Perform one forward walking cycle
        print(
            f"Walking step {step + 1}/"
            f"{FORWARD_STEPS}"
        )

        my_dog.do_action(
            "forward",
            step_count=1,
            speed=WALK_SPEED
        )

        my_dog.wait_all_done()

        sleep(0.2)

    print("Forward movement completed.")


# ==========================================
# MAIN PROGRAM
# ==========================================

try:

    print("Initializing PiDog...")

    # Stand up
    my_dog.do_action(
        "stand",
        step_count=1,
        speed=70
    )

    my_dog.wait_all_done()

    # Center the head
    my_dog.head_move(
        [[0, 0, 0]],
        speed=70
    )

    my_dog.wait_all_done()

    sleep(1)

    # Calibrate gyroscope
    bias = calibrate_gyro()

    print("\n================================")
    print("     PiDog Sound Navigation")
    print("================================")
    print("Clap to guide the robot.")
    print("Press Ctrl+C to stop.")

    while True:

        print("\nWaiting for clap...")

        # Reset sound direction sensor
        my_dog.ears.busy_reset()

        # Wait for sound detection
        while not my_dog.ears.isdetected():

            sleep(0.01)

        # Read sound direction
        raw_angle = my_dog.ears.read()

        # Ignore invalid angles
        if not 0 <= raw_angle < 360:

            print("Invalid sound angle.")
            continue

        # Apply angle calibration
        target = calibrate_angle(raw_angle)

        print("\nSound detected!")

        print(
            f"Raw sound angle: "
            f"{raw_angle} degrees"
        )

        print(
            f"Corrected angle: "
            f"{target:.1f} degrees"
        )

        # Rotate toward sound
        aligned = rotate_to_sound(target, bias)

        # Walk forward only if aligned
        if aligned:

            print("Moving toward sound...")

            move_forward()

        else:

            print("Alignment failed.")
            print("Robot will not walk forward.")

        # Allow servo motor noise to settle
        sleep(1.5)

        # Return to sound detection
        print("Ready for next clap.")


# ==========================================
# SHUTDOWN
# ==========================================

except KeyboardInterrupt:

    print("\nStopping robot...")

finally:

    my_dog.close()
