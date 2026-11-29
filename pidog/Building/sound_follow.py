from pidog import Pidog
from time import sleep

# Configuration
TURN_SPEED = 90
WALK_SPEED = 90
ANGLE_TOLERANCE = 30
TURN_STEPS = 1
WALK_STEPS = 1

# Initialize robot
my_dog = Pidog()


def perform_action(action, steps, speed):
    my_dog.do_action(
        action,
        step_count=steps,
        speed=speed
    )

    my_dog.wait_all_done()

    # Allow motor noise to settle
    sleep(0.8)

    # Discard sound caused by servo motors
    if my_dog.ears.isdetected():
        my_dog.ears.read()


try:
    print("Initializing robot...")

    perform_action("stand", 1, 70)

    print("Sound Follow Mode Activated")
    print("Clap to guide the robot.")
    print("Press Ctrl+C to stop.")

    while True:

        if my_dog.ears.isdetected():

            angle = my_dog.ears.read()

            # Ignore invalid readings
            if not 0 <= angle < 360:
                continue

            # Convert angle to -180 through +180
            error = (angle + 180) % 360 - 180

            print(f"\nSound direction: {angle} degrees")
            print(f"Heading error: {error} degrees")

            if abs(error) <= ANGLE_TOLERANCE:

                print("Moving forward")

                perform_action(
                    "forward",
                    WALK_STEPS,
                    WALK_SPEED
                )

            elif error > 0:

                print("Turning right")

                perform_action(
                    "turn_right",
                    TURN_STEPS,
                    TURN_SPEED
                )

            else:

                print("Turning left")

                perform_action(
                    "turn_left",
                    TURN_STEPS,
                    TURN_SPEED
                )

            print("Waiting for next clap...")

        sleep(0.01)

except KeyboardInterrupt:
    print("\nStopping robot...")

finally:
    my_dog.close()