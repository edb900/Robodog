from pidog import Pidog
from time import sleep, monotonic
import math

# ==========================================
# Configuration
# ==========================================

TURN_SPEED = 90
WALK_SPEED = 90

ANGLE_TOLERANCE = 15
MAX_TURN_CYCLES = 15
FORWARD_STEPS = 3
STOP_DISTANCE = 35  # centimeters

# Initial IMU configuration
GYRO_AXIS = 0
GYRO_SIGN = 1
GYRO_SCALE = 1.0

my_dog = Pidog()


# ==========================================
# Angle calculation
# ==========================================

def signed_angle(angle):
    return (angle + 180) % 360 - 180


def calibrate_angle(raw_angle):

    # Calibration based on measured test data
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
# IMU measurement
# ==========================================

def read_gyro():

    gyro = my_dog.gyroData

    return float(gyro[GYRO_AXIS]) * GYRO_SCALE


def calibrate_gyro():

    print("Calibrating IMU. Keep robot still.")

    samples = []

    for _ in range(100):
        samples.append(read_gyro())
        sleep(0.02)

    bias = sum(samples) / len(samples)

    print(f"Gyroscope bias: {bias:.2f}")

    return bias


# ==========================================
# Perform and measure one turn
# ==========================================

def turn_once(direction, bias):

    action = (
        "turn_right"
        if direction > 0
        else "turn_left"
    )

    my_dog.do_action(
        action,
        step_count=1,
        speed=TURN_SPEED
    )

    rotation = 0.0
    previous_time = monotonic()
    start_time = previous_time

    while True:

        current_time = monotonic()
        dt = current_time - previous_time

        rate = read_gyro() - bias

        rotation += rate * dt * GYRO_SIGN

        previous_time = current_time

        if my_dog.is_legs_done():
            break

        if current_time - start_time > 10:
            raise RuntimeError("Turn timed out")

        sleep(0.01)

    my_dog.wait_all_done()

    sleep(0.3)

    return rotation


# ==========================================
# Rotate toward target
# ==========================================

def rotate_to_sound(target, bias):

    total_rotation = 0.0

    for cycle in range(MAX_TURN_CYCLES):

        error = signed_angle(
            target - total_rotation
        )

        print(f"Remaining angle: {error:.1f}")

        if abs(error) <= ANGLE_TOLERANCE:
            print("Target heading reached")
            return True

        direction = 1 if error > 0 else -1

        measured = turn_once(direction, bias)

        print(f"Measured turn: {measured:.1f}")

        if not math.isfinite(measured):
            print("Invalid IMU measurement")
            return False

        if abs(measured) < 2:
            print("Insufficient rotation detected")
            return False

        if measured * direction <= 0:
            print("Incorrect IMU direction")
            return False

        total_rotation += measured

        print(f"Total rotation: {total_rotation:.1f}")

    print("Maximum turning cycles reached")

    return False


# ==========================================
# Move forward
# ==========================================

def move_forward():

    for step in range(FORWARD_STEPS):

        distance = my_dog.ultrasonic.read_distance()

        print(f"Distance: {distance:.1f} cm")

        if not math.isfinite(distance):
            print("Invalid distance reading")
            break

        if distance <= STOP_DISTANCE:
            print("Obstacle detected. Stopping.")
            break

        if distance > 400:
            print("Distance outside sensor range")
            break

        my_dog.do_action(
            "forward",
            step_count=1,
            speed=WALK_SPEED
        )

        my_dog.wait_all_done()

    print("Forward movement completed")


# ==========================================
# Main program
# ==========================================

try:

    my_dog.do_action("stand", speed=70)
    my_dog.wait_all_done()

    # Center ultrasonic sensor toward front
    my_dog.head_move([[0, 0, 0]], speed=70)
    my_dog.wait_all_done()

    sleep(1)

    bias = calibrate_gyro()

    print("\n============================")
    print(" PiDog Sound Navigation")
    print("============================")

    while True:

        print("\nWaiting for clap...")

        my_dog.ears.busy_reset()

        while not my_dog.ears.isdetected():
            sleep(0.01)

        raw_angle = my_dog.ears.read()

        if not 0 <= raw_angle < 360:
            continue

        target = calibrate_angle(raw_angle)

        print(f"Raw sound angle: {raw_angle}")
        print(f"Corrected angle: {target:.1f}")

        # Rotate until aligned
        aligned = rotate_to_sound(target, bias)

        # Only walk if alignment succeeded
        if aligned:
            print("Moving toward sound...")
            move_forward()

        else:
            print("Alignment failed. Not walking.")

        # Allow servo noise to settle
        sleep(1.5)

except KeyboardInterrupt:

    print("\nStopping robot...")

finally:

    my_dog.close()