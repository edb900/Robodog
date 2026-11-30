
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

my_dog = None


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
# ACTIVE SOUND LOCALIZATION
# ==========================================
import sounddevice as sd
import numpy as np
from queue import SimpleQueue, Empty
from pidog.sound_direction import SoundDirection

MIC_NAME = "USB PnP Sound Device"
RMS_THRESHOLD = 0.05
PEAK_THRESHOLD = 0.15
MATCH_WINDOW = 0.25
CLAP_COOLDOWN = 0.5
LISTEN_TIMEOUT = 15
FRONT_TOLERANCE = 20
AGREEMENT = 25
MAX_MOVES = 5
SETTLE_TIME = 1.5


def signed(angle):
    return (angle + 180) % 360 - 180


def calibrated(raw):
    if raw > 352:
        raw -= 360
    return signed(float(np.interp(raw, [-8, 64, 142, 251, 352],
                                  [0, 90, 180, 270, 360])))


def find_mic():
    for i, info in enumerate(sd.query_devices()):
        if MIC_NAME in info['name'] and info['max_input_channels'] > 0:
            rate = int(info['default_samplerate'])
            print(f"Microphone: {info['name']}, {rate} Hz")
            return i, rate
    raise RuntimeError('USB microphone not found')


def listen_pair(ears, device, rate):
    # Fresh audio stream each time: no motor audio carried into listening.
    events = SimpleQueue()
    last_clap = float('-inf')

    def callback(indata, frames, time_info, status):
        nonlocal last_clap
        if status:
            return
        now = monotonic()
        rms = float(np.sqrt(np.mean(indata ** 2)))
        peak = float(np.max(np.abs(indata)))
        if rms >= RMS_THRESHOLD and peak >= PEAK_THRESHOLD and now - last_clap >= CLAP_COOLDOWN:
            last_clap = now
            events.put(now)

    ears.busy_reset()
    angles = []
    audio = None
    direction = None
    with sd.InputStream(device=device, samplerate=rate, channels=1,
                        blocksize=1024, dtype='float32', callback=callback):
        print('READY: clap twice, about one second apart, from the same place.', flush=True)
        deadline = monotonic() + LISTEN_TIMEOUT
        while monotonic() < deadline:
            if ears.isdetected():
                stamp = monotonic()
                raw = ears.read()
                if 0 <= raw < 360:
                    direction = (stamp, raw)
            try:
                audio = events.get_nowait()
            except Empty:
                pass
            now = monotonic()
            if audio is not None and direction is not None:
                if abs(audio - direction[0]) <= MATCH_WINDOW and now - min(audio, direction[0]) <= MATCH_WINDOW + 0.03:
                    angle = calibrated(direction[1])
                    angles.append(angle)
                    print(f'Clap {len(angles)}/2: raw={direction[1]}, heading={angle:.1f} deg', flush=True)
                    audio = direction = None
                    if len(angles) == 2:
                        if abs(signed(angles[0] - angles[1])) > AGREEMENT:
                            print('Angles disagree.')
                            return None
                        return signed(angles[0] + signed(angles[1] - angles[0]) / 2)
            if audio is not None and now - audio > MATCH_WINDOW:
                audio = None
            if direction is not None and now - direction[0] > MATCH_WINDOW:
                direction = None
            sleep(0.01)
    print('Listening timed out; search stopped.')
    return None


def move(target):
    # Preserve the tested gait, speed and IMU feedback controller.
    bias = calibrate_gyro()
    if not rotate_to_angle(target, bias):
        raise RuntimeError('Rotation unsuccessful; stopping navigation')
    my_dog.body_stop()
    sleep(SETTLE_TIME)


def navigate(ears, device, rate):
    # First estimate, then verify from a different orientation before success.
    estimate = listen_pair(ears, device, rate)
    if estimate is None:
        print('No consistent initial direction. No movement.')
        return
    moves = 0
    while moves < MAX_MOVES:
        # If already facing an apparent source, deliberately view it from the side.
        # This avoids blindly accepting a false front reading.
        if abs(estimate) <= FRONT_TOLERANCE:
            move(90)
            moves += 1
            side = listen_pair(ears, device, rate)
            if side is None:
                print('Side verification failed; stopping.')
                return
            if abs(signed(side + 90 - estimate)) <= 35:
                if moves >= MAX_MOVES:
                    break
                move(side)
                moves += 1
                final = listen_pair(ears, device, rate)
                if final is not None and abs(final) <= FRONT_TOLERANCE:
                    print('ALIGNMENT VERIFIED. No forward movement enabled.')
                    return
                if final is None:
                    return
                estimate = final
            else:
                print('Original estimate contradicted; using new viewpoint.')
                estimate = side
        else:
            move(estimate)
            moves += 1
            estimate = listen_pair(ears, device, rate)
            if estimate is None:
                print('No consistent new estimate; stopping.')
                return
    print('Search limit reached; stopping.')


def main():
    global my_dog
    device, rate = find_mic()
    ears = None
    try:
        my_dog = Pidog()
        sleep(0.5)
        # Reuse the PiDog-owned sensor rather than claiming GPIO twice.
        ears = next((v for v in vars(my_dog).values()
                     if isinstance(v, SoundDirection)), None)
        if ears is None:
            raise RuntimeError('Could not locate PiDog sound sensor; inspect PiDog attributes before proceeding')
        stand_robot()
        input('Check legs and clear the area. Press Enter to begin...')
        navigate(ears, device, rate)
    except KeyboardInterrupt:
        print('Stopping robot...')
    finally:
        if my_dog is not None:
            my_dog.body_stop()
            my_dog.close()


if __name__ == '__main__':
    main()
