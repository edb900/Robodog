
#!/usr/bin/env python3

from time import sleep, monotonic

# Import existing working controllers
import voice_commands_v3 as voice
import clap_navigation as nav
import clap_navigation_v6 as approach

from pidog.sound_direction import SoundDirection


# ==========================================
# CONFIGURATION
# ==========================================

ENABLE_MOVEMENT = True

# Voice-controlled rotation
LEFT_TURN_ANGLE = -90
RIGHT_TURN_ANGLE = 90

# Sound alignment configuration
FRONT_TOLERANCE = 20
MAX_ALIGNMENT_TURNS = 6

# Require two front claps before walking
REQUIRED_FRONT_CLAPS = 2

# Maximum time between front confirmations
VERIFY_TIMEOUT = 10.0

# Allow robot vibrations to settle
SETTLE_TIME = 1.5


# ==========================================
# GLOBAL VARIABLES
# ==========================================

ears = None

mic_device = None
mic_rate = None

# Save original V3 functions
original_initialize = voice.initialize_robot
original_execute = voice.execute_command


# ==========================================
# INITIALIZE SHARED ROBOT HARDWARE
# ==========================================

def initialize_robot():

    global ears
    global mic_device
    global mic_rate

    # Initialize robot using working V3 code
    original_initialize()

    # Share the same robot instance
    # with the navigation controllers.
    nav.my_dog = voice.my_dog

    print("\nInitializing navigation controller...")

    # Reuse the existing PiDog-owned
    # sound direction sensor.
    ears = next(

        (
            sensor
            for sensor in vars(voice.my_dog).values()
            if isinstance(sensor, SoundDirection)
        ),

        None

    )

    if ears is None:

        raise RuntimeError(
            "PiDog sound direction sensor not found."
        )

    # Locate USB microphone using the
    # working clap navigation controller.
    mic_device, mic_rate = nav.find_mic()

    print("Shared robot instance connected.")

    print("Sound direction sensor connected.")

    print("IMU rotation controller ready.")

    print("Ultrasonic approach controller ready.")

    print("\nNavigation initialization complete.")


# ==========================================
# RESET SOUND DIRECTION SENSOR
# ==========================================

def reset_sound_sensor():

    if ears is not None:

        ears.busy_reset()


# ==========================================
# PREPARE ROBOT FOR NAVIGATION
# ==========================================

def prepare_navigation():

    print("\nPreparing robot for navigation...")

    voice.my_dog.body_stop()

    # Always establish a standing posture
    # before rotating or walking.
    nav.stand_robot()

    voice.current_posture = "standing"

    sleep(SETTLE_TIME)

    reset_sound_sensor()

    print("Robot ready for navigation.")


# ==========================================
# IMU-CONTROLLED ROTATION
# ==========================================

def rotate_robot(target):

    print("\n================================")

    print("IMU ROTATION")

    print("================================")

    print(f"Target rotation: {target:.1f} degrees")

    try:

        # Reuse our existing IMU controller
        measured = nav.move(target)

        print(f"Rotation result: {measured}")

        return measured

    finally:

        voice.my_dog.body_stop()

        sleep(SETTLE_TIME)

        reset_sound_sensor()


# ==========================================
# TURN LEFT
# ==========================================

def turn_left():

    print("\nTurning left...")

    prepare_navigation()

    rotate_robot(LEFT_TURN_ANGLE)

    print("Left turn finished.")


# ==========================================
# TURN RIGHT
# ==========================================

def turn_right():

    print("\nTurning right...")

    prepare_navigation()

    rotate_robot(RIGHT_TURN_ANGLE)

    print("Right turn finished.")


# ==========================================
# COME HERE
# ==========================================

def come_here():

    print("\n================================")

    print("COME HERE MODE")

    print("================================")

    print(
        "Please clap to indicate your location."
    )

    print(
        "PiDog will rotate toward your sound."
    )

    print(
        "Two front claps are required "
        "before walking."
    )

    prepare_navigation()

    front_claps = 0

    last_front_time = None

    alignment_turns = 0

    try:

        while True:

            print("\nWaiting for clap...")

            # Listen using the previously tested
            # microphone and sound direction fusion.
            angle = nav.listen_one(
                ears,
                mic_device,
                mic_rate
            )

            if angle is None:

                print(
                    "Direction unavailable."
                    " Waiting for another clap."
                )

                continue

            angle = float(angle)

            now = monotonic()

            print(
                f"Detected direction: "
                f"{angle:.1f} degrees"
            )

            # ==================================
            # CHECK FRONT ALIGNMENT
            # ==================================

            if abs(angle) <= FRONT_TOLERANCE:

                # Reset confirmation count if
                # the previous clap is too old.
                if (

                    last_front_time is None

                    or now - last_front_time
                    > VERIFY_TIMEOUT

                ):

                    front_claps = 0

                front_claps += 1

                last_front_time = now

                print(
                    "Person detected in "
                    "front of robot."
                )

                print(
                    f"Front confirmation: "
                    f"{front_claps}/"
                    f"{REQUIRED_FRONT_CLAPS}"
                )

                # Require another confirmation
                # before starting forward motion.
                if front_claps < REQUIRED_FRONT_CLAPS:

                    print(
                        "Please clap again "
                        "to confirm alignment."
                    )

                    continue

                # ==============================
                # FORWARD APPROACH
                # ==============================

                print("\nAlignment confirmed.")

                print(
                    "Starting ultrasonic "
                    "forward approach..."
                )

                # Reuse the existing V6
                # obstacle-protected walking code.
                result = approach.walk_forward()

                if result:

                    print(
                        "\nApproach controller "
                        "reported completion."
                    )

                else:

                    print(
                        "\nApproach ended "
                        "without target confirmation."
                    )

                    voice.current_posture = "unknown"

                return

            # ==================================
            # ROTATE TOWARD SOUND
            # ==================================

            else:

                # A side or rear clap invalidates
                # previous front confirmations.
                front_claps = 0

                last_front_time = None

                if alignment_turns >= MAX_ALIGNMENT_TURNS:

                    print(
                        "Maximum alignment turns "
                        "reached."
                    )

                    print(
                        "Unable to confirm direction."
                    )

                    return

                alignment_turns += 1

                print(
                    f"Alignment turn "
                    f"{alignment_turns}/"
                    f"{MAX_ALIGNMENT_TURNS}"
                )

                rotate_robot(angle)

                print(
                    "\nRotation finished."
                )

                print(
                    "Please clap again "
                    "to verify alignment."
                )

    finally:

        voice.my_dog.body_stop()

        sleep(SETTLE_TIME)

        reset_sound_sensor()

        print("\nLeaving Come Here mode.")

        print("Returning to voice recognition.")


# ==========================================
# EXECUTE VOICE COMMAND
# ==========================================

def execute_command(command):

    # In test mode, keep original behavior.
    if not ENABLE_MOVEMENT:

        original_execute(command)

        return

    # ======================================
    # NEW NAVIGATION COMMANDS
    # ======================================

    if command == "TURN_LEFT":

        print("\n================================")

        print("EXECUTING COMMAND: TURN_LEFT")

        print("================================")

        turn_left()

    elif command == "TURN_RIGHT":

        print("\n================================")

        print("EXECUTING COMMAND: TURN_RIGHT")

        print("================================")

        turn_right()

    elif command == "COME_HERE":

        print("\n================================")

        print("EXECUTING COMMAND: COME_HERE")

        print("================================")

        come_here()

    # ======================================
    # EXISTING STATIONARY COMMANDS
    # ======================================

    else:

        # Reuse all working V3 robot actions:
        #
        # SIT
        # STAND
        # LIE_DOWN
        # SHAKE
        # WAG_TAIL
        # BARK
        # STAY
        # STOP

        original_execute(command)

        return

    print(
        f"Current posture: "
        f"{voice.current_posture}"
    )

    print("Navigation command finished.")


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("================================")

    print("     PIDOG VOICE COMMANDS V4")

    print("================================")

    print("Integrated voice navigation enabled.")

    # Configure existing V3 controller
    voice.ENABLE_MOVEMENT = ENABLE_MOVEMENT

    # Automatically return after approaching
    # without requiring the Enter key.
    approach.AUTO_RESUME = True

    # Replace V3 initialization with
    # shared hardware initialization.
    voice.initialize_robot = initialize_robot

    # Replace V3 command execution with
    # our new integrated command handler.
    voice.execute_command = execute_command

    # Start the working V3 speech recognition
    # and audio resampling system.
    voice.main()


# ==========================================
# START PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
