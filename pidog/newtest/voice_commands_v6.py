
#!/usr/bin/env python3

import json
import math
import queue
import threading
import numpy as np
import sounddevice as sd

from pathlib import Path
from time import sleep, monotonic
from statistics import mean, median
from math import gcd
from scipy.signal import resample_poly

from vosk import Model, KaldiRecognizer, SetLogLevel

from pidog import Pidog
from pidog.sound_direction import SoundDirection
from pidog.preset_actions import hand_shake


# ==========================================
# 1. GENERAL CONFIGURATION
# ==========================================

ENABLE_MOVEMENT = True

BASE_DIR = Path(__file__).resolve().parent

MODEL_NAME = "vosk-model-small-en-us-0.15"

MODEL_PATH = BASE_DIR / "models" / MODEL_NAME

MIC_NAME = "USB PnP Sound Device"


# ==========================================
# 2. VOICE RECOGNITION CONFIGURATION
# ==========================================

VOSK_RATE = 16000

BLOCK_DURATION = 0.1

AUDIO_QUEUE_SIZE = 20

MIN_CONFIDENCE = 0.75

MIC_WARMUP_TIME = 0.5

AUDIO_LATENCY = 0.2

# Reduced waiting before returning to listening
VOICE_SETTLE_TIME = 0.5


# ==========================================
# 3. POSTURE CONFIGURATION
# ==========================================

# Based on the original SunFounder
# 2_function_demonstration.py

STAND_SPEED = 50
SIT_SPEED = 50
LIE_SPEED = 20

HEAD_SPEED = 60

STAND_PITCH = 0
SIT_PITCH = -30
LIE_PITCH = 0

# Preserve the working V5 posture repetitions
POSTURE_STEPS = 10

# Reduced stationary posture waiting time
POSTURE_SETTLE_TIME = 0.5

TAIL_SPEED = 100
TAIL_STEPS = 3


# ==========================================
# 4. IMU ROTATION CONFIGURATION
# ==========================================

TURN_SPEED = 98

LEFT_TURN_ANGLE = -90
RIGHT_TURN_ANGLE = 90

GYRO_AXIS = 0
GYRO_SIGN = 1

GYRO_LSB_PER_DPS = 16.4

ANGLE_TOLERANCE = 10

MAX_TURN_CYCLES = 15

TURN_TIMEOUT = 10

NAVIGATION_SETTLE_TIME = 1.5


# ==========================================
# 5. SOUND DIRECTION CONFIGURATION
# ==========================================

RMS_THRESHOLD = 0.05
PEAK_THRESHOLD = 0.15

MATCH_WINDOW = 0.25

CLAP_COOLDOWN = 0.5

FRONT_TOLERANCE = 20

REQUIRED_FRONT_CLAPS = 2

VERIFY_TIMEOUT = 10.0

MAX_ALIGNMENT_TURNS = 6

# Return to voice recognition if no clap arrives
CLAP_LISTEN_TIMEOUT = 15.0

# Maximum sound alignment session duration
ALIGNMENT_TIMEOUT = 120.0


# ==========================================
# 6. ULTRASONIC CONFIGURATION
# ==========================================

WALK_SPEED = 98

MAX_WALK_STEPS = 20

WALK_TIMEOUT = 10

APPROACH_TIMEOUT = 60

TARGET_GAP_CM = 5

SENSOR_OFFSET_CM = 8.2

STOP_MARGIN_CM = 3

STOP_DISTANCE_CM = (
    TARGET_GAP_CM
    + SENSOR_OFFSET_CM
    + STOP_MARGIN_CM
)

MAX_DISTANCE_CM = 400

ULTRASONIC_INTERVAL = 0.1

POST_STOP_SETTLE_TIME = 2.0

DISTANCE_SAMPLES = 5

MIN_VALID_SAMPLES = 3

MAX_SAMPLE_RETRIES = 3

MAX_PARTIAL_SPREAD = 10

MAX_INVALID_READINGS = 3

INVALID_RETRY_DELAY = 0.1

MAX_INVALID_TIME = 0.3

CAUTION_DISTANCE_CM = 40


# ==========================================
# 7. GLOBAL VARIABLES
# ==========================================

my_dog = None

ears = None

current_posture = "unknown"

last_head_pitch = 0

mic_device = None
mic_rate = None

audio_queue = queue.Queue(
    maxsize=AUDIO_QUEUE_SIZE
)

accept_audio = threading.Event()

queue_overflow = threading.Event()


# ==========================================
# 8. SUPPORTED VOICE COMMANDS
# ==========================================

COMMANDS = {

    "sit": "SIT",
    "sit down": "SIT",

    "stand": "STAND",
    "stand up": "STAND",

    "lie down": "LIE_DOWN",
    "lay down": "LIE_DOWN",

    "shake": "SHAKE",
    "shake paw": "SHAKE",
    "shake hand": "SHAKE",
    "shake hands": "SHAKE",
    "shake my hand": "SHAKE",

    "paw": "SHAKE",
    "give me your paw": "SHAKE",
    "give me your hand": "SHAKE",

    "good boy": "WAG_TAIL",
    "wag tail": "WAG_TAIL",
    "wag your tail": "WAG_TAIL",

    "bark": "BARK",

    "stay": "STAY",
    "stay here": "STAY",

    "stop": "STOP",
    "stop moving": "STOP",

    "turn left": "TURN_LEFT",
    "turn right": "TURN_RIGHT",

    "come here": "COME_HERE",
    "come to me": "COME_HERE"

}


# ==========================================
# 9. FIND USB MICROPHONE
# ==========================================

def find_microphone():

    devices = sd.query_devices()

    for index, device in enumerate(devices):

        if (
            MIC_NAME.lower()
            in device["name"].lower()
            and device["max_input_channels"] > 0
        ):

            rate = int(
                device["default_samplerate"]
            )

            print(
                f"Microphone: {device['name']}"
            )

            print(f"Device index: {index}")

            print(f"Microphone rate: {rate} Hz")

            print(f"Vosk rate: {VOSK_RATE} Hz")

            return index, rate

    raise RuntimeError(
        "USB microphone not found."
    )


# ==========================================
# 10. AUDIO QUEUE MANAGEMENT
# ==========================================

def clear_audio_queue():

    while True:

        try:

            audio_queue.get_nowait()

        except queue.Empty:

            break


# ==========================================
# 11. VOICE AUDIO CALLBACK
# ==========================================

def audio_callback(
    indata, frames, time_info, status
):

    if not accept_audio.is_set():

        return

    # Preserve the audio interruption status
    # alongside each block of audio.

    packet = (
        bytes(indata),
        bool(status.input_overflow)
    )

    try:

        audio_queue.put_nowait(packet)

    except queue.Full:

        queue_overflow.set()


# ==========================================
# 12. AUDIO RESAMPLING
# ==========================================

def resample_audio(data, input_rate):

    if input_rate == VOSK_RATE:

        return data

    samples = np.frombuffer(
        data,
        dtype=np.int16
    ).astype(np.float32)

    divisor = gcd(
        input_rate,
        VOSK_RATE
    )

    up = VOSK_RATE // divisor

    down = input_rate // divisor

    samples = resample_poly(
        samples,
        up,
        down
    )

    samples = np.clip(
        samples,
        -32768,
        32767
    )

    return samples.astype(
        np.int16
    ).tobytes()


# ==========================================
# 13. RESET SOUND DIRECTION SENSOR
# ==========================================

def reset_sound_sensor():

    if ears is not None:

        ears.busy_reset()


# ==========================================
# 14. GENERAL POSTURE CONTROL
# ==========================================

def set_posture(action, pitch, speed, posture):

    global current_posture
    global last_head_pitch

    print(f"\nChanging posture: {posture}")

    current_posture = "unknown"

    my_dog.body_stop()

    last_head_pitch = pitch

    # Match the original SunFounder demo
    my_dog.head_move_raw(

        [[0, 0, last_head_pitch]],

        immediately=False,

        speed=HEAD_SPEED

    )

    my_dog.do_action(

        action,

        step_count=POSTURE_STEPS,

        speed=speed,

        pitch_comp=last_head_pitch

    )

    my_dog.wait_all_done()

    sleep(POSTURE_SETTLE_TIME)

    current_posture = posture

    print(f"Current posture: {posture}")

    print(
        f"Head pitch: {last_head_pitch} degrees"
    )

    print("Posture movement completed.")


# ==========================================
# 15. INITIALIZE ROBOT HARDWARE
# ==========================================

def initialize_robot():

    global my_dog
    global ears

    print("\nInitializing PiDog...")

    # Only one hardware instance is created.
    my_dog = Pidog()

    sleep(0.5)

    # Reuse the sound direction sensor
    # that already belongs to PiDog.

    ears = next(

        (
            sensor
            for sensor in vars(my_dog).values()
            if isinstance(sensor, SoundDirection)
        ),

        None

    )

    if ears is None:

        raise RuntimeError(
            "PiDog sound direction sensor not found."
        )

    print("Sound direction sensor connected.")

    print("IMU controller ready.")

    print("Ultrasonic controller ready.")

    print("\nSetting standing position...")

    set_posture(

        action="stand",

        pitch=STAND_PITCH,

        speed=STAND_SPEED,

        posture="standing"

    )

    sleep(2)

    reset_sound_sensor()

    print("Standing position ready.")

    input(
        "Check robot posture and clear the area. "
        "Press Enter to begin..."
    )


# ==========================================
# 16. STAND
# ==========================================

def stand():

    if current_posture == "standing":

        print("PiDog is already standing.")

        return

    print("Standing up...")

    set_posture(

        action="stand",

        pitch=STAND_PITCH,

        speed=STAND_SPEED,

        posture="standing"

    )


# ==========================================
# 17. SIT
# ==========================================

def sit():

    if current_posture == "sitting":

        print("PiDog is already sitting.")

        return

    print("Sitting down...")

    set_posture(

        action="sit",

        pitch=SIT_PITCH,

        speed=SIT_SPEED,

        posture="sitting"

    )


# ==========================================
# 18. LIE DOWN
# ==========================================

def lie_down():

    if current_posture == "lying":

        print("PiDog is already lying down.")

        return

    print("Lying down...")

    set_posture(

        action="lie",

        pitch=LIE_PITCH,

        speed=LIE_SPEED,

        posture="lying"

    )


# ==========================================
# 19. SHAKE HAND
# ==========================================

def shake_paw():

    global current_posture

    print("Preparing to shake paw...")

    if current_posture != "sitting":

        sit()

    sleep(0.5)

    print("Shaking paw...")

    current_posture = "unknown"

    hand_shake(my_dog)

    my_dog.wait_all_done()

    print("Returning to sitting position...")

    set_posture(

        action="sit",

        pitch=SIT_PITCH,

        speed=SIT_SPEED,

        posture="sitting"

    )


# ==========================================
# 20. WAG TAIL
# ==========================================

def wag_tail():

    print("Wagging tail...")

    my_dog.body_stop()

    # Preserve the current head position.

    my_dog.head_move_raw(

        [[0, 0, last_head_pitch]],

        immediately=False,

        speed=HEAD_SPEED

    )

    my_dog.do_action(

        "wag_tail",

        step_count=TAIL_STEPS,

        speed=TAIL_SPEED,

        pitch_comp=last_head_pitch

    )

    my_dog.wait_all_done()

    print("Tail wagging completed.")


# ==========================================
# 21. BARK
# ==========================================

def bark():

    print("Barking...")

    my_dog.speak("single_bark_1")

    sleep(1)


# ==========================================
# 22. STOP ROBOT
# ==========================================

def stop_robot():

    print("Stopping body movement...")

    my_dog.body_stop()


# ==========================================
# 23. PREPARE FOR NAVIGATION
# ==========================================

def prepare_navigation():

    print("\nPreparing robot for navigation...")

    # Always establish the correct standing
    # posture before rotating or walking.

    set_posture(

        action="stand",

        pitch=STAND_PITCH,

        speed=STAND_SPEED,

        posture="standing"

    )

    sleep(NAVIGATION_SETTLE_TIME)

    reset_sound_sensor()

    print("Robot ready for navigation.")


# ==========================================
# 24. READ GYROSCOPE
# ==========================================

def read_gyro():

    raw = float(
        my_dog.gyroData[GYRO_AXIS]
    )

    rate = raw / GYRO_LSB_PER_DPS

    if not math.isfinite(rate):

        raise RuntimeError(
            "Invalid gyroscope measurement."
        )

    return rate


# ==========================================
# 25. CALIBRATE GYROSCOPE
# ==========================================

def calibrate_gyro():

    print("\nCalibrating IMU...")

    print("Keep the robot stationary.")

    samples = []

    for _ in range(100):

        samples.append(
            read_gyro()
        )

        sleep(0.02)

    bias = sum(samples) / len(samples)

    print(
        f"Gyroscope bias: {bias:.3f} deg/s"
    )

    print("Calibration completed.")

    return bias


# ==========================================
# 26. EXECUTE ONE TURNING CYCLE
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

        speed=TURN_SPEED,

        pitch_comp=0

    )

    while True:

        now = monotonic()

        dt = now - previous_time

        previous_time = now

        rate = (
            read_gyro() - bias
        ) * GYRO_SIGN

        rotation += rate * dt

        # Prevent endless turning.
        if now - start_time > TURN_TIMEOUT:

            my_dog.body_stop()

            raise RuntimeError(
                "Turning timed out."
            )

        if my_dog.is_legs_done():

            break

        sleep(0.01)

    my_dog.wait_all_done()

    # Measure remaining rotation
    # while the robot settles.

    settle_start = monotonic()

    while monotonic() - settle_start < 0.3:

        now = monotonic()

        dt = now - previous_time

        previous_time = now

        rate = (
            read_gyro() - bias
        ) * GYRO_SIGN

        rotation += rate * dt

        sleep(0.01)

    return rotation


# ==========================================
# 27. IMU ROTATION CONTROLLER
# ==========================================

def rotate_to_angle(target, bias):

    total_rotation = 0.0

    print("\n================================")

    print(
        f"Target rotation: {target:.1f} degrees"
    )

    print("================================")

    for cycle in range(MAX_TURN_CYCLES + 1):

        error = target - total_rotation

        print(
            f"\nRemaining angle: {error:.1f}"
        )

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

            return total_rotation

        if cycle == MAX_TURN_CYCLES:

            break

        direction = 1 if error > 0 else -1

        print(
            f"Turn cycle: "
            f"{cycle + 1}/{MAX_TURN_CYCLES}"
        )

        measured = turn_once(
            direction,
            bias
        )

        print(
            f"Measured rotation: "
            f"{measured:.1f} degrees"
        )

        # Validate IMU measurements.

        if not math.isfinite(measured):

            raise RuntimeError(
                "Invalid IMU measurement."
            )

        if abs(measured) < 2:

            raise RuntimeError(
                "Insufficient rotation."
            )

        if measured * direction <= 0:

            raise RuntimeError(
                "Incorrect rotation direction."
            )

        total_rotation += measured

        print(
            f"Total rotation: "
            f"{total_rotation:.1f} degrees"
        )

    raise RuntimeError(
        "Maximum turning cycles reached."
    )


# ==========================================
# 28. ROTATE ROBOT
# ==========================================

def rotate_robot(target):

    global current_posture

    print("\n================================")

    print("IMU ROTATION")

    print("================================")

    print(
        f"Target rotation: {target:.1f} degrees"
    )

    try:

        bias = calibrate_gyro()

        current_posture = "unknown"

        measured = rotate_to_angle(
            target,
            bias
        )

        my_dog.body_stop()

        sleep(NAVIGATION_SETTLE_TIME)

        current_posture = "standing"

        print(
            f"Rotation completed: "
            f"{measured:.1f} degrees"
        )

        return measured

    finally:

        my_dog.body_stop()

        reset_sound_sensor()


# ==========================================
# 29. TURN LEFT
# ==========================================

def turn_left():

    print("\nTurning left...")

    prepare_navigation()

    rotate_robot(LEFT_TURN_ANGLE)

    print("Left turn finished.")


# ==========================================
# 30. TURN RIGHT
# ==========================================

def turn_right():

    print("\nTurning right...")

    prepare_navigation()

    rotate_robot(RIGHT_TURN_ANGLE)

    print("Right turn finished.")


# ==========================================
# 31. SOUND ANGLE CALIBRATION
# ==========================================

def signed_angle(angle):

    return (
        angle + 180
    ) % 360 - 180


def calibrated_angle(raw):

    if raw > 352:

        raw -= 360

    corrected = float(

        np.interp(

            raw,

            [-8, 64, 142, 251, 352],

            [0, 90, 180, 270, 360]

        )

    )

    return signed_angle(corrected)


# ==========================================
# 32. LISTEN FOR ONE VALID CLAP
# ==========================================

def listen_one_clap(
    timeout=CLAP_LISTEN_TIMEOUT
):

    events = queue.SimpleQueue()

    last_clap = float("-inf")

    def clap_callback(
        indata, frames, time_info, status
    ):

        nonlocal last_clap

        if status:

            return

        now = monotonic()

        rms = float(
            np.sqrt(
                np.mean(indata ** 2)
            )
        )

        peak = float(
            np.max(np.abs(indata))
        )

        if (

            rms >= RMS_THRESHOLD

            and peak >= PEAK_THRESHOLD

            and now - last_clap >= CLAP_COOLDOWN

        ):

            last_clap = now

            events.put(
                (now, rms, peak)
            )

    reset_sound_sensor()

    audio = None

    direction = None

    start_time = monotonic()

    with sd.InputStream(

        device=mic_device,

        samplerate=mic_rate,

        channels=1,

        blocksize=1024,

        dtype="float32",

        callback=clap_callback

    ):

        print(
            "\nREADY: Clap once. "
            "Wait for READY again before clapping.",
            flush=True
        )

        while True:

            if (
                monotonic() - start_time
                >= timeout
            ):

                print("Clap listening timed out.")

                return None

            # Read the existing sound direction sensor.

            if ears.isdetected():

                stamp = monotonic()

                raw = ears.read()

                if 0 <= raw < 360:

                    direction = (
                        stamp,
                        raw
                    )

            # Read microphone clap events.

            try:

                audio = events.get_nowait()

            except queue.Empty:

                pass

            now = monotonic()

            # Match USB microphone detection
            # with the sound direction sensor.

            if (
                audio is not None
                and direction is not None
            ):

                difference = abs(
                    audio[0] - direction[0]
                )

                age = now - min(
                    audio[0],
                    direction[0]
                )

                if (

                    difference <= MATCH_WINDOW

                    and age <= MATCH_WINDOW + 0.03

                ):

                    angle = calibrated_angle(
                        direction[1]
                    )

                    print(
                        f"VALID CLAP: "
                        f"RMS={audio[1]:.5f}, "
                        f"peak={audio[2]:.5f}"
                    )

                    print(
                        f"Raw angle: "
                        f"{direction[1]} degrees"
                    )

                    print(
                        f"Calibrated heading: "
                        f"{angle:.1f} degrees"
                    )

                    print(
                        f"Sensor timing difference: "
                        f"{difference:.3f} s"
                    )

                    return angle

            # Remove expired audio events.

            if (

                audio is not None

                and now - audio[0] > MATCH_WINDOW

            ):

                print(
                    "USB sound detected, but no "
                    "matching direction. Clap again."
                )

                audio = None

            # Remove expired direction events.

            if (

                direction is not None

                and now - direction[0] > MATCH_WINDOW

            ):

                direction = None

            sleep(0.01)


# ==========================================
# 33. READ ULTRASONIC DISTANCE
# ==========================================

def read_distance():

    try:

        # Use PiDog's cached ultrasonic reading.
        # Do not initialize another ultrasonic
        # sensor or access the GPIO directly.

        distance = float(
            my_dog.read_distance()
        )

        if not math.isfinite(distance):

            return None

        if distance <= 0:

            return None

        if distance > MAX_DISTANCE_CM:

            return None

        return distance

    except Exception as error:

        print(
            f"Ultrasonic error: {error}"
        )

        return None


# ==========================================
# 34. FILTER ULTRASONIC DISTANCE
# ==========================================

def filtered_distance():

    for attempt in range(MAX_SAMPLE_RETRIES):

        readings = []

        for _ in range(DISTANCE_SAMPLES):

            distance = read_distance()

            if distance is not None:

                readings.append(distance)

                # Never ignore a nearby obstacle.

                if distance <= STOP_DISTANCE_CM:

                    return distance

            sleep(ULTRASONIC_INTERVAL)

        print(

            "Raw readings:",

            [
                round(value, 1)
                for value in readings
            ]

        )

        print(

            f"Valid readings: "

            f"{len(readings)}/{DISTANCE_SAMPLES}"

        )

        if len(readings) < MIN_VALID_SAMPLES:

            print(

                f"Insufficient valid readings. "

                f"Retrying "

                f"({attempt + 1}/"

                f"{MAX_SAMPLE_RETRIES})..."

            )

            continue

        result = median(readings)

        spread = max(readings) - min(readings)

        # Accept partial readings only when
        # they are consistent and not too close.

        if len(readings) < DISTANCE_SAMPLES:

            if (

                spread > MAX_PARTIAL_SPREAD

                or min(readings)
                <= CAUTION_DISTANCE_CM

            ):

                print(
                    "Incomplete readings. Retrying..."
                )

                continue

            print(
                "Accepting consistent partial readings."
            )

        print(
            f"Filtered distance: {result:.1f} cm"
        )

        # Use the closest measurement when
        # approaching a nearby obstacle.

        if min(readings) <= CAUTION_DISTANCE_CM:

            result = min(readings)

            print(
                f"Close-range distance: {result:.1f} cm"
            )

        return result

    return None


# ==========================================
# 35. DISPLAY STOPPING DISTANCE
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
        f"Sensor distance: {distance:.1f} cm"
    )

    print(
        f"Estimated nose clearance: "
        f"{clearance:.1f} cm"
    )


# ==========================================
# 36. ULTRASONIC FORWARD APPROACH
# ==========================================

def walk_forward():

    global current_posture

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

            # Check total approach duration.

            if (

                monotonic() - approach_start

                > APPROACH_TIMEOUT

            ):

                print("Approach timed out.")

                return False

            # Check stationary distance
            # before starting another gait.

            distance = filtered_distance()

            if distance is None:

                print(
                    "Unable to measure distance."
                )

                print("Stopping for safety.")

                return False

            if distance <= STOP_DISTANCE_CM:

                display_target_reached(distance)

                print(
                    "Stopping threshold reached."
                )

                return True

            # Check timeout again after filtering.

            if (

                monotonic() - approach_start

                > APPROACH_TIMEOUT

            ):

                print("Approach timed out.")

                return False

            last_valid_distance = distance

            last_valid_time = monotonic()

            invalid_count = 0

            print(

                f"\nWalking cycle: "

                f"{completed_steps + 1}/"

                f"{MAX_WALK_STEPS}"

            )

            start_time = monotonic()

            current_posture = "unknown"

            # Perform one forward gait cycle.

            my_dog.do_action(

                "forward",

                step_count=1,

                speed=WALK_SPEED,

                pitch_comp=0

            )

            # Monitor distance during movement.

            while not my_dog.is_legs_done():

                if (

                    monotonic() - start_time

                    > WALK_TIMEOUT

                ):

                    my_dog.body_stop()

                    raise RuntimeError(
                        "Walking timed out. "
                        "Check robot posture."
                    )

                if (

                    monotonic() - approach_start

                    > APPROACH_TIMEOUT

                ):

                    my_dog.body_stop()

                    raise RuntimeError(
                        "Approach timed out."
                    )

                distance = read_distance()

                # Handle invalid ultrasonic data.

                if distance is None:

                    invalid_count += 1

                    print(

                        f"Invalid reading "

                        f"({invalid_count}/"

                        f"{MAX_INVALID_READINGS})"

                    )

                    # Stop immediately if a
                    # reading is lost near an obstacle.

                    if (

                        last_valid_distance

                        <= CAUTION_DISTANCE_CM

                    ):

                        my_dog.body_stop()

                        raise RuntimeError(

                            "Distance reading lost "
                            "near obstacle."

                        )

                    # Stop after repeated invalid readings.

                    if (

                        invalid_count
                        >= MAX_INVALID_READINGS

                        or monotonic() - last_valid_time
                        >= MAX_INVALID_TIME

                    ):

                        my_dog.body_stop()

                        raise RuntimeError(

                            "Ultrasonic readings lost."

                        )

                    sleep(INVALID_RETRY_DELAY)

                    continue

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

                # Stop once threshold is reached.

                if distance <= STOP_DISTANCE_CM:

                    my_dog.body_stop()

                    display_target_reached(distance)

                    sleep(POST_STOP_SETTLE_TIME)

                    print(
                        "Automatically resuming listening."
                    )

                    # A mid-gait stop does not guarantee
                    # that all feet are in standing posture.

                    current_posture = "unknown"

                    return True

                sleep(ULTRASONIC_INTERVAL)

            # Complete the current gait.

            my_dog.wait_all_done()

            completed_steps += 1

            current_posture = "standing"

            print(

                f"Walking cycle "

                f"{completed_steps} completed."

            )

            sleep(0.5)

        # Check the final position before returning.

        distance = filtered_distance()

        if (

            distance is not None

            and distance <= STOP_DISTANCE_CM

        ):

            display_target_reached(distance)

            return True

        print("Maximum walking cycles reached.")

        return False

    finally:

        my_dog.body_stop()

        print(

            f"Completed walking cycles: "

            f"{completed_steps}"

        )

        sleep(NAVIGATION_SETTLE_TIME)


# ==========================================
# 37. COME HERE MODE
# ==========================================

def come_here():

    print("\n================================")

    print("         COME HERE MODE")

    print("================================")

    print(
        "Please clap to indicate your location."
    )

    print(
        "Two front claps are required "
        "before walking."
    )

    prepare_navigation()

    front_claps = 0

    last_front_time = None

    alignment_turns = 0

    alignment_start = monotonic()

    try:

        while True:

            remaining_time = (

                ALIGNMENT_TIMEOUT

                - (
                    monotonic() - alignment_start
                )

            )

            if remaining_time <= 0:

                print("Sound alignment timed out.")

                return

            timeout = min(

                CLAP_LISTEN_TIMEOUT,

                remaining_time

            )

            # Limit the second front confirmation
            # to the remaining verification window.

            if last_front_time is not None:

                verify_remaining = (

                    VERIFY_TIMEOUT

                    - (
                        monotonic() - last_front_time
                    )

                )

                if verify_remaining <= 0:

                    print(
                        "Front confirmation expired."
                    )

                    return

                timeout = min(

                    timeout,

                    verify_remaining

                )

            # Voice microphone is closed.
            # Open the clap detection stream.

            angle = listen_one_clap(
                timeout=timeout
            )

            if angle is None:

                print(
                    "No confirmed sound direction."
                )

                print(
                    "Returning to voice recognition."
                )

                return

            now = monotonic()

            print(

                f"Detected direction: "

                f"{angle:.1f} degrees"

            )

            # Check whether the source is in front.

            if abs(angle) <= FRONT_TOLERANCE:

                if (

                    last_front_time is None

                    or now - last_front_time
                    > VERIFY_TIMEOUT

                ):

                    front_claps = 0

                front_claps += 1

                last_front_time = now

                print(

                    f"Front confirmation: "

                    f"{front_claps}/"

                    f"{REQUIRED_FRONT_CLAPS}"

                )

                # Require another front clap.

                if front_claps < REQUIRED_FRONT_CLAPS:

                    print(
                        "Please clap again "
                        "to confirm alignment."
                    )

                    sleep(CLAP_COOLDOWN)

                    continue

                # Both front confirmations received.

                print("\nAlignment confirmed.")

                print(
                    "Starting ultrasonic approach..."
                )

                result = walk_forward()

                if result:

                    print(
                        "Approach threshold reached."
                    )

                else:

                    print(

                        "Approach ended without "

                        "destination confirmation."

                    )

                return

            # Sound is not directly in front.

            front_claps = 0

            last_front_time = None

            if (

                alignment_turns

                >= MAX_ALIGNMENT_TURNS

            ):

                print(
                    "Maximum alignment turns reached."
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
                "Please clap again "
                "to verify alignment."
            )

    finally:

        my_dog.body_stop()

        reset_sound_sensor()

        print("\nLeaving Come Here mode.")

        print(
            "Returning to voice recognition."
        )


# ==========================================
# 38. PROCESS VOICE RECOGNITION RESULT
# ==========================================

def process_result(result):

    text = result.get(

        "text",

        ""

    ).lower().strip()

    if not text:

        return None

    print(

        f"\nRecognized speech: {text}"

    )

    # Reject unknown words.

    if "[unk]" in text:

        print("Unknown speech ignored.")

        return None

    # Require exact command match.

    if text not in COMMANDS:

        print("Unknown command.")

        return None

    word_results = result.get(

        "result",

        []

    )

    confidence_values = [

        word["conf"]

        for word in word_results

        if "conf" in word

    ]

    if not confidence_values:

        print("Confidence unavailable.")

        return None

    confidence = mean(
        confidence_values
    )

    print(

        f"Confidence: {confidence:.2f}"

    )

    # Require every recognized word
    # to meet the confidence threshold.

    if min(confidence_values) < MIN_CONFIDENCE:

        print(

            "Low confidence. Command ignored."

        )

        return None

    return COMMANDS[text]


# ==========================================
# 39. LISTEN FOR VOICE COMMAND
# ==========================================

def listen_for_command(model):

    grammar = json.dumps(

        list(COMMANDS.keys()) + ["[unk]"]

    )

    recognizer = KaldiRecognizer(

        model,

        VOSK_RATE,

        grammar

    )

    recognizer.SetWords(True)

    block_size = int(

        mic_rate * BLOCK_DURATION

    )

    clear_audio_queue()

    queue_overflow.clear()

    accept_audio.clear()

    utterance_fault = False

    last_warning = float("-inf")

    print("\nOpening microphone...")

    try:

        with sd.RawInputStream(

            samplerate=mic_rate,

            blocksize=block_size,

            device=mic_device,

            dtype="int16",

            channels=1,

            latency=AUDIO_LATENCY,

            callback=audio_callback

        ):

            # Ignore microphone startup noise.

            sleep(MIC_WARMUP_TIME)

            clear_audio_queue()

            accept_audio.set()

            print("Listening...", flush=True)

            while True:

                # Never execute delayed audio
                # after the queue becomes full.

                if queue_overflow.is_set():

                    print(

                        "Audio queue overflow. "

                        "Restarting microphone."

                    )

                    return None

                try:

                    data, input_overflow = (

                        audio_queue.get(

                            timeout=0.2

                        )

                    )

                except queue.Empty:

                    continue

                # Mark interrupted utterances.

                if input_overflow:

                    utterance_fault = True

                    now = monotonic()

                    if now - last_warning >= 2:

                        print(

                            "Audio warning: "

                            "input overflow."

                        )

                        last_warning = now

                # Resample audio from the native
                # microphone rate to 16000 Hz.

                data = resample_audio(

                    data,

                    mic_rate

                )

                if recognizer.AcceptWaveform(data):

                    result = json.loads(

                        recognizer.Result()

                    )

                    command = process_result(

                        result

                    )

                    # Reject speech affected
                    # by interrupted audio.

                    if (

                        utterance_fault

                        or queue_overflow.is_set()

                    ):

                        if command is not None:

                            print(

                                "Audio interruption. "

                                "Please repeat command."

                            )

                        return None

                    if command is None:

                        continue

                    print("COMMAND DETECTED!")

                    print(

                        f"Robot action: {command}"

                    )

                    # Close the microphone before
                    # returning the robot command.

                    return command

    finally:

        accept_audio.clear()

        clear_audio_queue()

        print("Microphone closed.")


# ==========================================
# 40. EXECUTE VOICE COMMAND
# ==========================================

def execute_command(command):

    print("\n================================")

    print(

        f"EXECUTING COMMAND: {command}"

    )

    print("================================")

    if not ENABLE_MOVEMENT:

        print(

            "Movement disabled. Test mode only."

        )

        return

    if command == "SIT":

        sit()

    elif command == "STAND":

        stand()

    elif command == "LIE_DOWN":

        lie_down()

    elif command == "SHAKE":

        shake_paw()

    elif command == "WAG_TAIL":

        wag_tail()

    elif command == "BARK":

        bark()

    elif command == "TURN_LEFT":

        turn_left()

    elif command == "TURN_RIGHT":

        turn_right()

    elif command == "COME_HERE":

        come_here()

    elif command == "STAY":

        stop_robot()

        print("Remaining stationary.")

    elif command == "STOP":

        stop_robot()

        print("Body movement stopped.")

    print(

        f"Current posture: {current_posture}"

    )

    print("Command finished.")


# ==========================================
# 41. DISPLAY SYSTEM CONFIGURATION
# ==========================================

def display_configuration():

    print("\nSupported commands:")

    for command in COMMANDS:

        print(f" - {command}")

    print("\n================================")

    print("       SYSTEM CONFIGURATION")

    print("================================")

    print(
        f"Microphone rate: {mic_rate} Hz"
    )

    print(
        f"Vosk rate: {VOSK_RATE} Hz"
    )

    print(
        f"Confidence threshold: "
        f"{MIN_CONFIDENCE}"
    )

    print(
        f"Posture steps: {POSTURE_STEPS}"
    )

    print(
        f"Posture settle time: "
        f"{POSTURE_SETTLE_TIME} s"
    )

    print(
        f"Voice settle time: "
        f"{VOICE_SETTLE_TIME} s"
    )

    print(
        f"Left turn angle: "
        f"{LEFT_TURN_ANGLE} degrees"
    )

    print(
        f"Right turn angle: "
        f"{RIGHT_TURN_ANGLE} degrees"
    )

    print(
        f"Ultrasonic stop distance: "
        f"{STOP_DISTANCE_CM:.1f} cm"
    )

    print(
        f"Clap timeout: "
        f"{CLAP_LISTEN_TIMEOUT} s"
    )

    print("\nGrammar recognition enabled.")

    print("Confidence checking enabled.")

    print("SciPy audio resampling enabled.")

    print("Microphone restart enabled.")

    print("Stable posture control enabled.")

    print("IMU navigation enabled.")

    print("Ultrasonic navigation enabled.")

    print("Press Ctrl+C to exit.")


# ==========================================
# 42. MAIN PROGRAM
# ==========================================

def main():

    global mic_device
    global mic_rate
    global current_posture

    print("================================")

    print("     PIDOG VOICE COMMANDS V6")

    print("================================")

    print("Standalone robot controller.")

    print("All systems integrated.")

    SetLogLevel(-1)

    print(

        f"Selected model: {MODEL_NAME}"

    )

    # Verify the existing Vosk model.

    if not MODEL_PATH.is_dir():

        print("ERROR: Vosk model not found.")

        print(

            f"Expected path: {MODEL_PATH}"

        )

        return

    try:

        # Locate USB microphone.

        mic_device, mic_rate = find_microphone()

        print(

            "\nLoading speech recognition model..."

        )

        model = Model(

            str(MODEL_PATH)

        )

        print("Model loaded successfully.")

        # Initialize robot hardware.

        if ENABLE_MOVEMENT:

            initialize_robot()

        else:

            print("\nTEST MODE ENABLED")

            print(

                "Robot hardware will not initialize."

            )

        display_configuration()

        # ==================================
        # MAIN CONTROL LOOP
        # ==================================

        while True:

            # Listen for a valid voice command.

            command = listen_for_command(

                model

            )

            # Restart listening after audio errors.

            if command is None:

                sleep(0.3)

                continue

            # Execute while microphone is closed.

            execute_command(command)

            # Reduced waiting time before
            # reopening the microphone.

            if ENABLE_MOVEMENT:

                sleep(VOICE_SETTLE_TIME)

    except KeyboardInterrupt:

        print("\nVoice controller stopped.")

    except Exception as error:

        # Stop the program after hardware or
        # navigation errors instead of continuing
        # with an uncertain robot posture.

        current_posture = "unknown"

        print(

            f"\nController error: {error}"

        )

        print(

            "Check robot posture before restarting."

        )

    finally:

        accept_audio.clear()

        clear_audio_queue()

        if my_dog is not None:

            try:

                my_dog.body_stop()

            finally:

                my_dog.close()

        print("Program finished.")


# ==========================================
# 43. START PROGRAM
# ==========================================

if __name__ == "__main__":

    main()
