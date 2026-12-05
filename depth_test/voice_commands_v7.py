#!/usr/bin/env python3
"""PiDog V7: standalone voice, posture, IMU and clap navigation controller."""
import json
import math
import queue
from pathlib import Path
from statistics import median
from time import monotonic, sleep
from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly
from vosk import Model, KaldiRecognizer, SetLogLevel
from pidog import Pidog
from pidog.sound_direction import SoundDirection
from pidog.preset_actions import hand_shake

# ===================== CONFIGURATION =====================
ENABLE_MOVEMENT = True
ENABLE_RGB = True
MIC_NAME = 'USB PnP Sound Device'
MODEL_PATH = Path(__file__).resolve().parent / 'models' / 'vosk-model-small-en-us-0.15'
VOSK_RATE = 16000
BLOCK_DURATION = 0.1
AUDIO_LATENCY = 0.2
MIC_WARMUP_TIME = 0.5
VOICE_SETTLE_TIME = 0.3
AUDIO_QUEUE_SIZE = 20
MAX_AUDIO_AGE = 0.8

# Keep the working V6 posture settings.
POSTURE_STEPS = 10
POSTURE_SETTLE_TIME = 0.5
HEAD_SPEED = 60
STAND_SPEED, SIT_SPEED, LIE_SPEED = 50, 50, 20
STAND_PITCH, SIT_PITCH, LIE_PITCH = 0, -30, 0
TAIL_SPEED, TAIL_STEPS = 100, 3

# Navigation: preserve calibrated gait and IMU settings.
TURN_SPEED = 98
WALK_SPEED = 98
LEFT_TURN_ANGLE, RIGHT_TURN_ANGLE = -90, 90
GYRO_AXIS, GYRO_SIGN, GYRO_LSB_PER_DPS = 0, 1, 16.4
ANGLE_TOLERANCE = 10
MAX_TURN_CYCLES, TURN_TIMEOUT = 15, 10
NAVIGATION_SETTLE_TIME = 1.5
RMS_THRESHOLD, PEAK_THRESHOLD = 0.05, 0.15
MATCH_WINDOW, CLAP_COOLDOWN = 0.25, 0.5
FRONT_TOLERANCE = 25  # Experimental: previously 20 degrees.
REQUIRED_FRONT_CLAPS = 2
VERIFY_TIMEOUT = 10.0
MAX_ALIGNMENT_TURNS = 6
CLAP_LISTEN_TIMEOUT, ALIGNMENT_TIMEOUT = 15.0, 120.0

# Ultrasonic approach.
TARGET_GAP_CM, SENSOR_OFFSET_CM, STOP_MARGIN_CM = 5, 8.2, 3
STOP_DISTANCE_CM = TARGET_GAP_CM + SENSOR_OFFSET_CM + STOP_MARGIN_CM
MAX_DISTANCE_CM, CAUTION_DISTANCE_CM = 400, 40
MAX_WALK_STEPS, WALK_TIMEOUT, APPROACH_TIMEOUT = 20, 10, 60
ULTRASONIC_INTERVAL, POST_STOP_SETTLE_TIME = 0.1, 2.0
DISTANCE_SAMPLES, MIN_VALID_SAMPLES, MAX_SAMPLE_RETRIES = 5, 3, 3
MAX_PARTIAL_SPREAD = 10
MAX_INVALID_READINGS, MAX_INVALID_TIME = 3, 0.3
# A sudden increase near an obstacle is treated as uncertain, not safe.
MAX_NEAR_DISTANCE_JUMP = 15.0

COMMANDS = {
    'sit': 'SIT', 'sit down': 'SIT',
    'stand': 'STAND', 'stand up': 'STAND',
    'lie down': 'LIE_DOWN', 'lay down': 'LIE_DOWN',
    'shake': 'SHAKE', 'shake paw': 'SHAKE', 'shake hand': 'SHAKE',
    'shake hands': 'SHAKE', 'shake my hand': 'SHAKE', 'paw': 'SHAKE',
    'give me your paw': 'SHAKE', 'give me your hand': 'SHAKE',
    'good boy': 'WAG_TAIL', 'wag tail': 'WAG_TAIL', 'wag your tail': 'WAG_TAIL',
    'bark': 'BARK', 'stay': 'STAY', 'stay here': 'STAY',
    'stop': 'STOP', 'stop moving': 'STOP',
    'turn left': 'TURN_LEFT', 'turn right': 'TURN_RIGHT',
    'come here': 'COME_HERE', 'come to me': 'COME_HERE',
}
CONFIDENCE = {
    'SIT': .70, 'STAND': .70, 'LIE_DOWN': .70,
    'SHAKE': .65, 'WAG_TAIL': .65, 'BARK': .65,
    'STAY': .65, 'STOP': .65,
    'TURN_LEFT': .75, 'TURN_RIGHT': .75, 'COME_HERE': .75,
}

my_dog = ears = mic_device = mic_rate = None
current_posture = 'unknown'
last_head_pitch = 0
rgb_available = ENABLE_RGB

# ===================== STATUS AND AUDIO =====================
def status(color):
    """Use PiDog's existing RGB thread; do not initialize a second strip."""
    global rgb_available
    if my_dog is None or not rgb_available:
        return
    try:
        my_dog.rgb_strip.set_mode('monochromatic', color, brightness=0.3)
    except Exception as exc:
        print(f'RGB indicator disabled: {exc}')
        rgb_available = False


def find_microphone():
    for i, info in enumerate(sd.query_devices()):
        if MIC_NAME.lower() in info['name'].lower() and info['max_input_channels'] > 0:
            rate = int(info['default_samplerate'])
            print(f"Microphone: {info['name']}, {rate} Hz")
            return i, rate
    raise RuntimeError('USB microphone not found')


def resample_audio(data):
    if mic_rate == VOSK_RATE:
        return data
    samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
    divisor = gcd(mic_rate, VOSK_RATE)
    samples = resample_poly(samples, VOSK_RATE // divisor, mic_rate // divisor)
    return np.clip(samples, -32768, 32767).astype(np.int16).tobytes()


def process_result(result):
    text = result.get('text', '').lower().strip()
    if not text:
        return None
    print(f'Recognized speech: {text}')
    if '[unk]' in text or text not in COMMANDS:
        print('Unknown command ignored.')
        return None
    command = COMMANDS[text]
    words = result.get('result', [])
    scores = [float(w['conf']) for w in words if 'conf' in w]
    if len(scores) != len(text.split()) or not all(math.isfinite(x) for x in scores):
        print('Confidence unavailable; command ignored.')
        return None
    minimum = min(scores)
    required = CONFIDENCE[command]
    print(f'Confidence: mean={sum(scores)/len(scores):.2f}, minimum={minimum:.2f}, required={required:.2f}')
    if minimum < required:
        print('Low confidence. Please repeat command.')
        return None
    return command


def listen_for_command(recognizer):
    """Fresh audio stream, reused recognizer, no stale command playback."""
    import threading
    packets = queue.Queue(maxsize=AUDIO_QUEUE_SIZE)
    ready = threading.Event()
    overflow = threading.Event()
    recognizer.Reset()
    utterance_fault = False

    def callback(indata, frames, time_info, flags):
        if not ready.is_set():
            return
        try:
            packets.put_nowait((bytes(indata), bool(flags), monotonic()))
        except queue.Full:
            overflow.set()

    print('\nOpening microphone...')
    try:
        with sd.RawInputStream(device=mic_device, samplerate=mic_rate,
                               blocksize=int(mic_rate * BLOCK_DURATION),
                               channels=1, dtype='int16', latency=AUDIO_LATENCY,
                               callback=callback):
            sleep(MIC_WARMUP_TIME)
            ready.set()
            status('green')
            print('Listening... [GREEN]', flush=True)
            while True:
                if overflow.is_set():
                    print('Audio queue overflow; restarting listening.')
                    return None
                try:
                    data, interrupted, stamp = packets.get(timeout=.2)
                except queue.Empty:
                    continue
                if monotonic() - stamp > MAX_AUDIO_AGE:
                    print('Delayed audio discarded; restarting listening.')
                    return None
                if interrupted:
                    utterance_fault = True
                    print('Audio interruption detected.')
                if recognizer.AcceptWaveform(resample_audio(data)):
                    result = json.loads(recognizer.Result())
                    if utterance_fault or overflow.is_set():
                        print('Interrupted speech discarded. Please repeat.')
                        return None
                    command = process_result(result)
                    if command is not None:
                        print(f'COMMAND DETECTED: {command}')
                        return command
    finally:
        ready.clear()
        status('yellow')
        print('Microphone closed.')

# ===================== POSTURE AND ACTIONS =====================
def set_posture(action, pitch, speed, posture):
    global current_posture, last_head_pitch
    current_posture = 'unknown'
    my_dog.body_stop()
    last_head_pitch = pitch
    my_dog.head_move_raw([[0, 0, pitch]], immediately=False, speed=HEAD_SPEED)
    my_dog.do_action(action, step_count=POSTURE_STEPS, speed=speed, pitch_comp=pitch)
    my_dog.wait_all_done()
    sleep(POSTURE_SETTLE_TIME)
    current_posture = posture
    print(f'Current posture: {posture}; head pitch: {pitch}')


def stand():
    if current_posture != 'standing':
        set_posture('stand', STAND_PITCH, STAND_SPEED, 'standing')
    else:
        print('Already standing.')


def sit():
    if current_posture != 'sitting':
        set_posture('sit', SIT_PITCH, SIT_SPEED, 'sitting')
    else:
        print('Already sitting.')


def lie_down():
    if current_posture != 'lying':
        set_posture('lie', LIE_PITCH, LIE_SPEED, 'lying')
    else:
        print('Already lying down.')


def shake_paw():
    global current_posture
    if current_posture != 'sitting':
        sit()
    sleep(.5)
    current_posture = 'unknown'
    print('Shaking paw...')
    hand_shake(my_dog)
    my_dog.wait_all_done()
    set_posture('sit', SIT_PITCH, SIT_SPEED, 'sitting')


def wag_tail():
    my_dog.body_stop()
    my_dog.head_move_raw([[0, 0, last_head_pitch]], immediately=False, speed=HEAD_SPEED)
    my_dog.do_action('wag_tail', step_count=TAIL_STEPS, speed=TAIL_SPEED, pitch_comp=last_head_pitch)
    my_dog.wait_all_done()


def bark():
    my_dog.speak('single_bark_1')
    sleep(1)


def reset_sound_sensor():
    if ears is not None:
        ears.busy_reset()


def initialize_robot():
    global my_dog, ears
    my_dog = Pidog()
    sleep(.5)
    ears = next((v for v in vars(my_dog).values() if isinstance(v, SoundDirection)), None)
    if ears is None:
        raise RuntimeError('PiDog-owned sound direction sensor not found')
    status('yellow')
    set_posture('stand', STAND_PITCH, STAND_SPEED, 'standing')
    sleep(2)
    reset_sound_sensor()
    input('Check robot posture and clear the area. Press Enter to begin...')


def prepare_navigation():
    status('yellow')
    # Re-establish standing posture before navigation as in V6.
    set_posture('stand', STAND_PITCH, STAND_SPEED, 'standing')
    sleep(NAVIGATION_SETTLE_TIME)
    reset_sound_sensor()

# ===================== IMU ROTATION =====================
def read_gyro():
    value = float(my_dog.gyroData[GYRO_AXIS]) / GYRO_LSB_PER_DPS
    if not math.isfinite(value):
        raise RuntimeError('Invalid gyroscope measurement')
    return value


def calibrate_gyro():
    print('Calibrating IMU. Keep PiDog stationary.')
    samples = []
    for _ in range(100):
        samples.append(read_gyro())
        sleep(.02)
    bias = sum(samples) / len(samples)
    print(f'Gyroscope bias: {bias:.3f} deg/s')
    return bias


def turn_once(direction, bias):
    action = 'turn_right' if direction > 0 else 'turn_left'
    rotation = 0.0
    start = previous = monotonic()
    my_dog.do_action(action, step_count=1, speed=TURN_SPEED, pitch_comp=0)
    while True:
        now = monotonic()
        rotation += (read_gyro() - bias) * GYRO_SIGN * (now - previous)
        previous = now
        if now - start > TURN_TIMEOUT:
            raise RuntimeError('Turning timed out')
        if my_dog.is_legs_done():
            break
        sleep(.01)
    my_dog.wait_all_done()
    settle = monotonic()
    while monotonic() - settle < .3:
        now = monotonic()
        rotation += (read_gyro() - bias) * GYRO_SIGN * (now - previous)
        previous = now
        sleep(.01)
    return rotation


def rotate_robot(target):
    global current_posture
    status('yellow')
    current_posture = 'unknown'
    print(f'IMU target: {target:.1f} degrees')
    try:
        bias = calibrate_gyro()
        total = 0.0
        for cycle in range(MAX_TURN_CYCLES + 1):
            error = target - total
            if abs(error) <= ANGLE_TOLERANCE:
                my_dog.body_stop()
                sleep(NAVIGATION_SETTLE_TIME)
                current_posture = 'standing'
                print(f'Rotation complete: {total:.1f} degrees, error {error:.1f}')
                return total
            if cycle == MAX_TURN_CYCLES:
                break
            direction = 1 if error > 0 else -1
            measured = turn_once(direction, bias)
            if not math.isfinite(measured) or abs(measured) < 2 or measured * direction <= 0:
                raise RuntimeError('Invalid, insufficient or wrong-direction rotation')
            total += measured
            print(f'Turn cycle {cycle + 1}: {measured:.1f} degrees; total {total:.1f}')
        raise RuntimeError('Maximum turn cycles reached')
    finally:
        my_dog.body_stop()
        reset_sound_sensor()

# ===================== CLAP LOCALIZATION =====================
def calibrated_angle(raw):
    if raw > 352:
        raw -= 360
    angle = float(np.interp(raw, [-8, 64, 142, 251, 352], [0, 90, 180, 270, 360]))
    return (angle + 180) % 360 - 180


def listen_one_clap(timeout):
    events = queue.SimpleQueue()
    last_clap = float('-inf')
    def callback(indata, frames, time_info, flags):
        nonlocal last_clap
        if flags:
            return
        now = monotonic()
        rms = float(np.sqrt(np.mean(indata ** 2)))
        peak = float(np.max(np.abs(indata)))
        if rms >= RMS_THRESHOLD and peak >= PEAK_THRESHOLD and now - last_clap >= CLAP_COOLDOWN:
            last_clap = now
            events.put((now, rms, peak))

    reset_sound_sensor()
    audio = direction = None
    start = monotonic()
    try:
        with sd.InputStream(device=mic_device, samplerate=mic_rate, channels=1,
                            blocksize=1024, dtype='float32', callback=callback):
            status('blue')
            print('READY [BLUE]: clap once. Wait for READY again.', flush=True)
            while monotonic() - start < timeout:
                if ears.isdetected():
                    stamp = monotonic()
                    raw = ears.read()
                    if 0 <= raw < 360:
                        direction = (stamp, raw)
                try:
                    audio = events.get_nowait()
                except queue.Empty:
                    pass
                now = monotonic()
                if audio is not None and direction is not None:
                    difference = abs(audio[0] - direction[0])
                    if difference <= MATCH_WINDOW and now - min(audio[0], direction[0]) <= MATCH_WINDOW + .03:
                        angle = calibrated_angle(direction[1])
                        print(f'VALID CLAP: RMS={audio[1]:.5f}, peak={audio[2]:.5f}; heading={angle:.1f}; match={difference:.3f}s')
                        return angle
                if audio is not None and now - audio[0] > MATCH_WINDOW:
                    print('Clap heard, but no matching direction. Clap again.')
                    audio = None
                if direction is not None and now - direction[0] > MATCH_WINDOW:
                    direction = None
                sleep(.01)
        print('Clap listening timed out.')
        return None
    finally:
        status('yellow')

# ===================== ULTRASONIC APPROACH =====================
def read_distance():
    try:
        d = float(my_dog.read_distance())
        return d if math.isfinite(d) and 0 < d <= MAX_DISTANCE_CM else None
    except Exception as exc:
        print(f'Ultrasonic error: {exc}')
        return None


def filtered_distance():
    for _ in range(MAX_SAMPLE_RETRIES):
        readings = []
        for _ in range(DISTANCE_SAMPLES):
            d = read_distance()
            if d is not None:
                readings.append(d)
                if d <= STOP_DISTANCE_CM:
                    return d
            sleep(ULTRASONIC_INTERVAL)
        print('Raw readings:', [round(d, 1) for d in readings])
        if len(readings) < MIN_VALID_SAMPLES:
            continue
        if len(readings) < DISTANCE_SAMPLES and (max(readings)-min(readings) > MAX_PARTIAL_SPREAD or min(readings) <= CAUTION_DISTANCE_CM):
            continue
        d = min(readings) if min(readings) <= CAUTION_DISTANCE_CM else median(readings)
        print(f'Filtered distance: {d:.1f} cm')
        return d
    return None


def display_target_reached(distance):
    print(f'STOPPING THRESHOLD REACHED: {distance:.1f} cm')
    print(f'Estimated nose clearance: {max(0, distance-SENSOR_OFFSET_CM):.1f} cm')


def walk_forward():
    global current_posture
    status('yellow')
    started = monotonic()
    completed = 0
    closest = float('inf')
    print(f'Automatic approach; threshold {STOP_DISTANCE_CM:.1f} cm')
    try:
        while completed < MAX_WALK_STEPS:
            d = filtered_distance()
            if monotonic() - started > APPROACH_TIMEOUT or d is None:
                print('Approach cancelled: timeout or unavailable distance.')
                return False
            if d <= STOP_DISTANCE_CM:
                display_target_reached(d)
                return True
            if closest <= CAUTION_DISTANCE_CM and d > closest + MAX_NEAR_DISTANCE_JUMP:
                print('Distance jumped near obstacle. Approach cancelled.')
                return False
            closest = min(closest, d)
            last_valid = monotonic()
            invalid = 0
            start = monotonic()
            current_posture = 'unknown'
            print(f'Walking cycle {completed + 1}/{MAX_WALK_STEPS}')
            my_dog.do_action('forward', step_count=1, speed=WALK_SPEED, pitch_comp=0)
            while not my_dog.is_legs_done():
                now = monotonic()
                if now - start > WALK_TIMEOUT or now - started > APPROACH_TIMEOUT:
                    raise RuntimeError('Walking timed out')
                d = read_distance()
                if d is not None and d <= STOP_DISTANCE_CM:
                    my_dog.body_stop()
                    display_target_reached(d)
                    sleep(POST_STOP_SETTLE_TIME)
                    return True
                # Once near a target, a big upward jump or lost reading
                # must not allow continued blind movement.
                if closest <= CAUTION_DISTANCE_CM and (d is None or d > closest + MAX_NEAR_DISTANCE_JUMP):
                    my_dog.body_stop()
                    print('Uncertain near-obstacle reading. Approach cancelled.')
                    return False
                if d is None:
                    invalid += 1
                    if invalid >= MAX_INVALID_READINGS or now - last_valid >= MAX_INVALID_TIME:
                        raise RuntimeError('Ultrasonic readings lost')
                else:
                    invalid = 0
                    last_valid = now
                    closest = min(closest, d)
                    print(f'Distance: {d:.1f} cm')
                sleep(ULTRASONIC_INTERVAL)
            my_dog.wait_all_done()
            completed += 1
            current_posture = 'standing'
            sleep(.5)
        d = filtered_distance()
        if d is not None and d <= STOP_DISTANCE_CM:
            display_target_reached(d)
            return True
        print('Maximum walking cycles reached.')
        return False
    finally:
        my_dog.body_stop()
        print(f'Completed walking cycles: {completed}')
        sleep(NAVIGATION_SETTLE_TIME)


def come_here():
    print('COME HERE: clap to indicate direction; two front claps required.')
    prepare_navigation()
    started = monotonic()
    count = turns = 0
    last_front = None
    try:
        while True:
            timeout = min(CLAP_LISTEN_TIMEOUT, ALIGNMENT_TIMEOUT - (monotonic()-started))
            if last_front is not None:
                timeout = min(timeout, VERIFY_TIMEOUT - (monotonic()-last_front))
            if timeout <= 0:
                print('Alignment confirmation expired.')
                return
            angle = listen_one_clap(timeout)
            if angle is None:
                return
            if abs(angle) <= FRONT_TOLERANCE:
                count += 1
                last_front = monotonic()
                print(f'Front confirmation: {count}/{REQUIRED_FRONT_CLAPS}')
                if count >= REQUIRED_FRONT_CLAPS:
                    print('Alignment confirmed. Starting approach.')
                    reached = walk_forward()
                    print('Approach threshold reached.' if reached else 'Approach cancelled without target confirmation.')
                    return
                print('Clap again after BLUE / READY.')
                sleep(CLAP_COOLDOWN)
            else:
                count = 0
                last_front = None
                if turns >= MAX_ALIGNMENT_TURNS:
                    print('Maximum alignment turns reached.')
                    return
                turns += 1
                rotate_robot(angle)
    finally:
        my_dog.body_stop()
        reset_sound_sensor()
        print('Leaving Come Here mode; returning to voice recognition.')

# ===================== MAIN CONTROLLER =====================
def execute_command(command):
    print(f'\nEXECUTING COMMAND: {command}')
    if not ENABLE_MOVEMENT:
        print('Test mode: no movement.')
        return
    status('yellow')
    actions = {'SIT': sit, 'STAND': stand, 'LIE_DOWN': lie_down,
               'SHAKE': shake_paw, 'WAG_TAIL': wag_tail, 'BARK': bark,
               'COME_HERE': come_here}
    if command in actions:
        actions[command]()
    elif command in ('TURN_LEFT', 'TURN_RIGHT'):
        prepare_navigation()
        rotate_robot(LEFT_TURN_ANGLE if command == 'TURN_LEFT' else RIGHT_TURN_ANGLE)
    elif command in ('STAY', 'STOP'):
        my_dog.body_stop()
        print('Body movement stopped.')
    print(f'Command finished. Current posture: {current_posture}')


def main():
    global mic_device, mic_rate, current_posture
    print('===== PIDOG VOICE COMMANDS V7 =====')
    print('Standalone controller; green=voice, blue=clap, yellow=busy, red=fault')
    SetLogLevel(-1)
    try:
        if not MODEL_PATH.is_dir():
            raise RuntimeError(f'Vosk model not found: {MODEL_PATH}')
        mic_device, mic_rate = find_microphone()
        model = Model(str(MODEL_PATH))
        # Build grammar once; reset between sessions instead of rebuilding.
        recognizer = KaldiRecognizer(model, VOSK_RATE, json.dumps(list(COMMANDS) + ['[unk]']))
        recognizer.SetWords(True)
        if ENABLE_MOVEMENT:
            initialize_robot()
        else:
            print('Test mode: robot hardware disabled.')
        print('Supported commands:', ', '.join(COMMANDS))
        print('Press Ctrl+C to exit. Voice stop is not active during movement.')
        while True:
            command = listen_for_command(recognizer)
            if command is None:
                sleep(.3)
                continue
            execute_command(command)
            if ENABLE_MOVEMENT:
                sleep(VOICE_SETTLE_TIME)
    except KeyboardInterrupt:
        print('\nController stopped by user.')
    except Exception as exc:
        current_posture = 'unknown'
        if my_dog is not None:
            my_dog.body_stop()
        status('red')
        print(f'Controller fault: {exc}. Check robot before restarting.')
        sleep(.5)
        raise
    finally:
        if my_dog is not None:
            try:
                my_dog.body_stop()
            finally:
                status('black')
                my_dog.close()
        print('Program finished.')


if __name__ == '__main__':
    main()
