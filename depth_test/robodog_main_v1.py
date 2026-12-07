#!/usr/bin/env python3
"""Supervised single-person voice recall. Requires the working demo V6 and voice V7."""
import argparse
import json
import math
import statistics
from collections import deque
import queue
import random
import threading
import time
from pathlib import Path

import cv2 as cv
from ultralytics import YOLO
from pidog import Pidog
import voice_commands_v7 as voice
import body_alignment_v6 as nav
from realsense_camera import closest_object, draw_closest

ROOT = Path(__file__).resolve().parent
MAX_SEARCH_TURNS = 36
MAX_ALIGN_TURNS = 8
SEARCH_SECONDS = 120.0
ALIGN_SECONDS = 45.0
LEFT_PROBE_DEG = 45.0
MAX_SEARCH_TRAVEL_DEG = 420.0
SEARCH_OBSERVE_SECONDS = 6.0
STATIONARY_POSE_MAX_AGE = 2.5
STATIONARY_OBSERVE_SECONDS = 6.0
EMPTY_FRAMES_GIVE_UP = 4        # end a pose check early after this many consecutive frames with nobody in view
VISION_REUSE_SECONDS = 1.5      # a verified pose this fresh is reused instead of re-checking before a correction turn
MANUAL_FORWARD_STEPS = 3        # gait steps per 'move forward' (was 1)
# Release (idle) mode
IDLE_SURVEY_YAW = 45.0          # head yaw used to look left/right before a release move
IDLE_FORWARD_MARGIN_CM = 45.0   # front must be clear by stop-cm + this to walk forward
IDLE_TURN_MIN_CM = 70.0         # front and the side being turned toward must be at least this clear
IDLE_SHAKE_MIN_CM = 30.0        # front clearance needed for the paw to reach out
IDLE_TURN_DEG = 40.0            # release turns are shorter than the voice Turn command (80)
HEAD_SCAN = (0, 30, -30)
ALIGN_ERROR = .25
POSE_VOTES = 3
HEADING_DEADBAND = 10.0
MAX_HEADING_CORRECTIONS = 6
MIN_TURN_CLEARANCE = 105.0
MAX_CONSECUTIVE_RECOVERIES = 3
MAX_TOTAL_RECOVERIES = 6
RECOVERY_SETTLE_SECONDS = .25
CLAP_WAIT_SECONDS = 8.0
CLAP_QUIET_SECONDS = 0.8
CLAP_MIN_GAP = 0.65
CLAP_MAX_GAP = 3.0
CLAP_ANGLE_TOLERANCE = 35.0
CLAP_FRONT_TOLERANCE = 25.0


class StationaryRangeWindow:
    """Three valid clear polls within five; latest must be valid and clear.

    Invalid echoes are not distances. A valid low reading clears the history.
    Median is diagnostic only: it never overrides a close reading.
    """
    def __init__(self, minimum, required=3):
        self.minimum = minimum
        self.required = required
        self.samples = deque(maxlen=5)

    def add(self, distance):
        if distance is not None and distance < self.minimum:
            self.samples.clear()
            return False
        self.samples.append(distance)
        return (distance is not None and
                len(self.valid) >= self.required)

    @property
    def valid(self):
        return [d for d in self.samples if d is not None]

    @property
    def median(self):
        return statistics.median(self.valid) if self.valid else None


def heading_correction(heading, distance, stop_cm):
    """Correct measured yaw only; never infer sideways translation from gyro."""
    if not math.isfinite(heading) or abs(heading) > 35:
        raise nav.BodyAbort('Approach: excessive or invalid heading drift')
    if abs(heading) < HEADING_DEADBAND:
        return 0
    if not math.isfinite(distance) or distance < max(MIN_TURN_CLEARANCE, stop_cm + 60):
        raise nav.BodyAbort('Approach: heading drift near obstacle; inspect and rearm')
    return -1 if heading > 0 else 1


class HeadingEstimate:
    """Short-term relative yaw using the same calibrated gyro axis as V6."""
    def __init__(self, bias):
        self.bias = bias
        self.angle = 0.0
        self.previous = None
        self.previous_rate = 0.0

    def rate(self):
        rate = (nav.gyro_rate() - self.bias) * nav.GYRO_SIGN
        if not math.isfinite(rate) or abs(rate) > 300:
            raise nav.BodyAbort('Approach: invalid gyro rate')
        return rate

    def begin(self):
        self.previous_rate = self.rate()
        self.previous = time.monotonic()

    def sample(self):
        now = time.monotonic()
        rate = self.rate()
        dt = now - self.previous
        if not 0 <= dt <= .30:
            raise nav.BodyAbort('Approach: gyro sample gap; inspect and rearm')
        self.angle += .5 * (self.previous_rate + rate) * dt
        self.previous, self.previous_rate = now, rate


def heading_guided_forward(camera, bias, controller):
    """Range-protected gait cycles with stationary visual heading feedback."""
    dog = nav.my_dog
    deadline = time.monotonic() + 75.0
    estimate = HeadingEstimate(bias)
    corrections = 0
    recoveries = 0
    total_recoveries = 0
    near_since = None
    confirmed_near = float('inf')

    def check():
        nav.body_key()
        now = time.monotonic()
        if now >= deadline:
            raise nav.BodyAbort('Demo approach time limit; inspect and rearm')
        item, failed = camera.get()
        if failed or item is None or now - item[1] > .8:
            raise nav.BodyAbort('Demo approach: camera unavailable')
        return now

    def distance(for_turn=False):
        if controller.args.realsense and not for_turn:
            try:
                return nav.target_depth_gate.check(0) * 100.0
            except ValueError as exc:
                if "blind zone" in str(exc):
                    return None
                return None
        try:
            d = float(dog.read_distance())
        except Exception:
            d = float('nan')
        if not math.isfinite(d) or not 2 <= d <= 400:
            print(f'INVALID RANGE: {d!r}', flush=True)
            return None
        return d

    def observe(d):
        nonlocal near_since, confirmed_near
        if d is None:
            near_since = None
            if controller.args.realsense:
                try:
                    nav.target_depth_gate.check(nav.APPROACH_STOP_CM)
                except ValueError as exc:
                    if 'blind zone' in str(exc) or 'stop distance reached' in str(exc):
                        print('Depth safety stop:', exc, flush=True)
                        return True
            return False
        print(f'{"CLOSEST OBJECT (RealSense)" if controller.args.realsense else "PERSON RANGE (ultrasonic)"}: {d:.1f} cm', flush=True)
        if d <= nav.APPROACH_STOP_CM:
            return True
        now = time.monotonic()
        if confirmed_near <= nav.APPROACH_STOP_CM + 30 and d > confirmed_near + 30:
            raise nav.BodyAbort('Demo approach: uncertain confirmed near-object range; inspect and rearm')
        if d <= nav.APPROACH_STOP_CM + 30:
            if near_since is None:
                near_since = now
            elif now - near_since >= nav.CLEARANCE_POLL_INTERVAL:
                confirmed_near = min(confirmed_near, d)
        else:
            if near_since is not None and not math.isfinite(confirmed_near):
                print('DEMO: isolated above-stop near echo; monitoring range', flush=True)
            near_since = None
        return False

    # RealSense depth is already filtered per frame (min of last 3), so stationary
    # confirmation can poll quickly instead of every 0.2 s.
    poll_s = 0.05 if controller.args.realsense else nav.CLEARANCE_POLL_INTERVAL

    def stopping():
        print('DEMO: STOPPING DISTANCE REACHED', flush=True)
        return 'Stopping distance reached'

    try:
        check()
        dog.body_stop()
        dog.head_stop()
        dog.head_move([[0, 0, 0]], immediately=True, speed=nav.HEAD_SPEED)
        while not dog.is_head_done():
            check()
            time.sleep(.02)
        nav.current_yaw = nav.current_pitch = 0.0
        time.sleep(.2)
        for cycle in range(nav.DEMO_MAX_CYCLES):
            while True:
                window = StationaryRangeWindow(nav.APPROACH_STOP_CM + 15,
                                               nav.CLEARANCE_CONFIRMATIONS)
                wait_until = time.monotonic() + 8.0
                while True:
                    now = check()
                    d = distance()
                    if observe(d):
                        return stopping()
                    if window.add(d):
                        print(f'FILTERED STATIONARY RANGE: {window.median:.1f} cm', flush=True)
                        break
                    if now >= wait_until:
                        if d is not None and d <= nav.APPROACH_STOP_CM + 15:
                            return 'Stopped within clearance buffer'
                        raise nav.BodyAbort('Demo approach: stationary clearance unavailable; inspect and rearm')
                    time.sleep(poll_s)
                check()
                if not dog.is_legs_done() or not dog.is_head_done():
                    raise nav.BodyAbort('Demo approach: servos busy')
                d = distance()
                if observe(d):
                    return stopping()
                if d is None or d < nav.APPROACH_STOP_CM + 15:
                    print('HOLD: clearance changed before gait; rechecking stationary', flush=True)
                    continue
                # Pause preview inference while obtaining fresh stationary pose votes.
                controller.status = 'VISUAL ALIGNMENT'
                error = controller.observe(time.monotonic(), seconds=STATIONARY_OBSERVE_SECONDS)
                vision_at = time.monotonic()
                check()
                d = distance()
                if observe(d):
                    return stopping()
                if d is None or d < nav.APPROACH_STOP_CM + 15:
                    print('HOLD: clearance changed after vision; rechecking stationary', flush=True)
                    continue
                if error is None:
                    return "Person lost; stopped without further movement"
                if controller.person_depth_cm is not None and controller.person_depth_cm <= nav.APPROACH_STOP_CM:
                    return stopping()
                direction = heading_decision(0, error, controller.args.align_error)
                print(f'VISUAL CHECK: error {error:+.2f}', flush=True)
                if not direction:
                    # Vision establishes a new reference, not the previous body heading.
                    estimate.angle = 0.0
                    break
                # A noisy earlier sample is not a reason to turn blindly or to
                # give up immediately. Hold still and require a new clear window.
                controller.status = 'CHECKING TURN CLEARANCE'
                turn_limit = max(MIN_TURN_CLEARANCE, nav.APPROACH_STOP_CM + 60)
                window = StationaryRangeWindow(turn_limit, nav.CLEARANCE_CONFIRMATIONS)
                clear_until = time.monotonic() + 8.0
                while True:
                    check()
                    d = distance(for_turn=True)
                    if d is not None and d <= nav.APPROACH_STOP_CM:
                        return stopping()
                    if window.add(d):
                        print(f'FILTERED TURN RANGE: {window.median:.1f} cm', flush=True)
                        break
                    if time.monotonic() >= clear_until:
                        raise nav.BodyAbort('Approach: insufficient stationary turn clearance; no turn')
                    time.sleep(poll_s)
                # Reverify the person after waiting; never turn on a stale pose.
                # A pose verified moments ago is still fresh: reuse it.
                if time.monotonic() - vision_at > VISION_REUSE_SECONDS:
                    controller.status = 'VISUAL ALIGNMENT'
                    error = controller.observe(time.monotonic(), seconds=STATIONARY_OBSERVE_SECONDS)
                check()
                if error is None:
                    raise nav.BodyAbort('Approach: person lost during clearance check')
                direction = heading_decision(0, error, controller.args.align_error)
                d = distance(for_turn=True)
                if d is not None and d <= nav.APPROACH_STOP_CM:
                    return stopping()
                if not direction:
                    # Return through normal clearance checks before forward gait.
                    continue
                if d is None or d < turn_limit:
                    print('HOLD: turn clearance changed; rechecking stationary', flush=True)
                    continue
                if corrections >= MAX_HEADING_CORRECTIONS:
                    raise nav.BodyAbort('Approach: visual correction limit; inspect and rearm')
                corrections += 1
                controller.status = 'VISUAL CORRECTION LEFT' if direction < 0 else 'VISUAL CORRECTION RIGHT'
                print(controller.status, flush=True)
                nav.turn_body_cycle(direction, bias, camera)
                check()
                # Repeat clearance and fresh pose checks after every correction.
            check()
            try:
                nav.target_depth_gate.check(nav.APPROACH_STOP_CM)
            except ValueError as exc:
                if 'stop distance reached' in str(exc) or 'blind zone' in str(exc):
                    return stopping()
                raise nav.BodyAbort(str(exc)) from exc
            # Chain several gait steps when there is plenty of room: one extra
            # step per --step-headroom-cm beyond the resume distance. Range is
            # still checked every ~50 ms and body_stop() cancels queued steps.
            steps = 1
            d_now = distance()
            if d_now is not None and controller.args.steps_per_cycle > 1:
                headroom = d_now - (nav.APPROACH_STOP_CM + 15)
                steps = max(1, min(controller.args.steps_per_cycle, 1 + int(headroom // controller.args.step_headroom_cm)))
            print(f'FORWARD GAIT START {cycle + 1}/{nav.DEMO_MAX_CYCLES} ({steps} step{"s" if steps != 1 else ""}) - SPACE STOPS', flush=True)
            controller.status = 'APPROACHING'
            estimate.begin()
            gait_start = time.monotonic()
            dog.do_action('forward', step_count=steps, speed=nav.BODY_WALK_SPEED, pitch_comp=0)
            interrupted = False
            while True:
                now = check()
                try:
                    nav.target_depth_gate.check(nav.APPROACH_STOP_CM)
                except ValueError as exc:
                    if 'stop distance reached' in str(exc) or 'blind zone' in str(exc):
                        dog.body_stop()
                        return stopping()
                    raise nav.BodyAbort(str(exc)) from exc
                d = distance()
                if observe(d):
                    return stopping()
                if d is None:
                    dog.body_stop()
                    interrupted = True
                    break
                estimate.sample()
                if abs(estimate.angle) > 35:
                    raise nav.BodyAbort('Approach: excessive gait rotation')
                if steps > 1 and abs(estimate.angle) > 1.5 * HEADING_DEADBAND:
                    # Drifting during a multi-step chain: stop and re-verify visually.
                    dog.body_stop()
                    print(f'Multi-step chain ended early: heading drift {estimate.angle:+.1f} deg', flush=True)
                    break
                if dog.is_legs_done():
                    break
                if now - gait_start > nav.BODY_TURN_TIMEOUT * steps:
                    raise nav.BodyAbort('Demo approach: gait timeout')
                time.sleep(.05)
            if interrupted:
                recoveries += 1
                total_recoveries += 1
                if recoveries > MAX_CONSECUTIVE_RECOVERIES or total_recoveries > MAX_TOTAL_RECOVERIES:
                    raise nav.BodyAbort('Repeated invalid range; inspect sensor and stance')
                controller.status = 'RANGE RECOVERY - STOPPED'
                print(f'HOLD: invalid range; motors stopped; recovery {recoveries}/{MAX_CONSECUTIVE_RECOVERIES}; total {total_recoveries}/{MAX_TOTAL_RECOVERIES}', flush=True)
                until = time.monotonic() + RECOVERY_SETTLE_SECONDS
                while time.monotonic() < until:
                    check()
                    if observe(distance()):
                        return stopping()
                    time.sleep(.05)
                if not dog.is_legs_done():
                    raise nav.BodyAbort('Recovery: legs not stationary')
                # Next cycle requires full stationary clearance and fresh pose.
                continue
            # Include the brief settling interval in the heading estimate.
            settle_until = time.monotonic() + .15
            while time.monotonic() < settle_until:
                check()
                d = distance()
                if observe(d):
                    return stopping()
                if d is None:
                    dog.body_stop()
                    interrupted = True
                    break
                estimate.sample()
                if abs(estimate.angle) > 35:
                    raise nav.BodyAbort('Approach: excessive gait rotation')
                time.sleep(.03)
            if interrupted:
                recoveries += 1
                total_recoveries += 1
                if recoveries > MAX_CONSECUTIVE_RECOVERIES or total_recoveries > MAX_TOTAL_RECOVERIES:
                    raise nav.BodyAbort('Repeated invalid range; inspect sensor and stance')
                print(f'HOLD: invalid settling range; recovery {recoveries}/{MAX_CONSECUTIVE_RECOVERIES}; total {total_recoveries}/{MAX_TOTAL_RECOVERIES}', flush=True)
                continue
            recoveries = 0  # Only an entirely successful gait resets consecutive failures.
            print(f'Forward cycle completed; heading drift {estimate.angle:+.1f} deg', flush=True)
        raise nav.BodyAbort('Demo approach cycle limit; inspect and rearm')
    finally:
        dog.body_stop()



def heading_decision(yaw, error, tolerance=ALIGN_ERROR):
    # Calibrated servo sign: negative head yaw looks right.
    if abs(yaw) > 1:
        return 1 if yaw * nav.YAW_SIGN > 0 else -1
    if abs(error) > tolerance:
        return 1 if error > 0 else -1
    return 0


def search_direction(relative_heading, sweeping_right):
    """Probe left briefly, then sweep right from the measured left endpoint."""
    sweeping_right = sweeping_right or relative_heading <= -LEFT_PROBE_DEG
    return (1 if sweeping_right else -1), sweeping_right


class DetectionOnly:
    """Reuse V6 pose validation, without requiring ByteTrack IDs at stops."""
    def __init__(self, model):
        self.model = model

    def track(self, frame, **kwargs):
        kwargs.pop('persist', None)
        kwargs.pop('tracker', None)
        self.results = self.model.predict(frame, **kwargs)
        return self.results

    def detect(self, frame):
        people = nav.detect_people(self, frame)
        poses = []
        for result in self.results:
            if result.boxes is None:
                continue
            kp = result.keypoints
            xy = kp.xy.cpu().numpy() if kp is not None else None
            conf = kp.conf.cpu().numpy() if kp is not None and kp.conf is not None else None
            for i in range(len(result.boxes)):
                pose = {}
                if xy is not None and conf is not None and i < len(xy) and i < len(conf):
                    for j in range(min(17, len(xy[i]), len(conf[i]))):
                        if nav.valid_keypoint(xy[i], conf[i], j):
                            x, y = map(int, xy[i][j])
                            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                                pose[j] = (x, y)
                poses.append(pose)
        for person, pose in zip(people, poses):
            person['skeleton'] = pose
        return people


class Controller:
    def __init__(self, args, model, camera, dog):
        self.args, self.model, self.camera, self.dog = args, model, camera, dog
        self.detector = DetectionOnly(model)
        self.status = 'LISTENING'
        self.worker = None
        self.fault = False
        self.last_fault = None
        self.command_epoch = 0
        self.recovery_pending = False
        self.recovery_deadline = 0.0
        self.intentional_stop = False
        self.commands = queue.Queue(maxsize=1)
        self.shutdown = threading.Event()
        self.busy = threading.Event()
        self.lock = threading.Lock()
        self.last_frame = -1
        self.person_depth_cm = None
        self.idle_mode = False        # 'release': random moves every so often
        self.idle_active = False      # a release move is currently running
        self.idle_next = 0.0
        self.idle_last = None
        self.deadline = float('inf')
        self.preview = None
        self.preview_lock = threading.Lock()
        self.inference_lock = threading.Lock()
        self.preview_thread = None

    def publish_preview(self, seq, captured, frame, people, phase):
        # Keep the boxes attached to the exact image that produced them.
        with self.preview_lock:
            self.preview = (seq, captured, frame, people, phase)

    def preview_loop(self):
        """Display-only detection overlay."""
        last = -1
        # The RealSense stop gate is fed from the capture thread, so no YOLO
        # pass is needed to keep depth fresh; this loop is display-only.
        while not self.shutdown.wait(.05):
            phase = ('IDLE' if not self.busy.is_set() else
                     'WALK' if self.args.walk_preview and self.status == 'APPROACHING' else None)
            if phase is None:
                continue
            item, failed = self.camera.get()
            if failed or item is None or item[0] == last:
                continue
            if not self.inference_lock.acquire(blocking=False):
                continue
            try:
                # Do not start idle inference once recall is underway.
                if (phase == 'IDLE' and self.busy.is_set()) or (phase == 'WALK' and self.status != 'APPROACHING'):
                    continue
                seq, captured, frame = item
                last = seq
                people = self.detector.detect(frame)
                self.publish_preview(seq, captured, frame, people, phase)
            except Exception as exc:
                print('Display preview error:', exc, flush=True)
                return
            finally:
                self.inference_lock.release()

    def draw_detections(self, frame, people):
        if self.args.realsense:
            nav.draw_depth(frame, people)
            draw_closest(frame, measurement=closest_object(frame))
        for person in people:
            x1, y1, x2, y2 = person['box']
            strong = person['body_ok']
            color = (0, 255, 0) if strong else (0, 165, 255)
            cv.rectangle(frame, (x1,y1), (x2,y2), color, 2)
            label = f"{person['source']} {person['confidence']:.0%} | {'POSE OK' if strong else 'HOLD'}"
            cv.putText(frame, label, (max(0,x1), max(80,y1-8)), cv.FONT_HERSHEY_SIMPLEX, .48, (0,0,0), 3)
            cv.putText(frame, label, (max(0,x1), max(80,y1-8)), cv.FONT_HERSHEY_SIMPLEX, .48, color, 1)
            pose = person.get('skeleton', {})
            for a, b in ((0,1),(0,2),(1,3),(2,4),(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)):
                if a in pose and b in pose:
                    cv.line(frame, pose[a], pose[b], (255,180,0), 2)
            for point in pose.values():
                cv.circle(frame, point, 3, (0,255,255), -1)
            if person['position'] is not None:
                point = tuple(map(int, person['position']))
                cv.circle(frame, point, 6, (255,255,0), 2)
                cv.line(frame, (int(frame.shape[1]*(.5+self.args.forward_offset_x)), point[1]), point, (255,255,0), 1)

    def check(self):
        nav.body_key()
        if self.shutdown.is_set() or time.monotonic() >= self.deadline:
            raise nav.BodyAbort('Task canceled' if self.shutdown.is_set() else 'Recall phase timeout')
        item, failed = self.camera.get()
        if failed or item is None or time.monotonic() - item[1] > .8:
            raise nav.BodyAbort('Camera unavailable')

    def head(self, yaw):
        self.check()
        if abs(nav.current_yaw - yaw) < .5 and self.dog.is_head_done():
            return time.monotonic() + .15      # already there: skip the move command
        self.dog.head_move([[yaw, 0, 0]], immediately=True, speed=nav.HEAD_SPEED)
        end = time.monotonic() + 5
        while not self.dog.is_head_done():
            self.check()
            if time.monotonic() >= end:
                raise nav.BodyAbort('Head timeout')
            time.sleep(.02)
        nav.current_yaw, nav.current_pitch = yaw, 0.0
        return time.monotonic() + .15

    def observe(self, after, seconds=STATIONARY_OBSERVE_SECONDS):
        """Verify spatially consistent strong poses, not transient tracker IDs."""
        self.person_depth_cm = None
        end = time.monotonic() + seconds
        votes, previous, previous_depth = 0, None, None
        attempts = strong = empty = 0
        while time.monotonic() < end:
            self.check()
            item, _ = self.camera.get()
            seq, captured, frame = item
            if seq == self.last_frame or captured < after or time.monotonic()-captured > nav.MAX_FRAME_AGE:
                time.sleep(.02)
                continue
            self.last_frame = seq
            with self.inference_lock:
                # Idle preview may have held the inference lock. Fetch again
                # rather than running inference on a queued, aging image.
                item, failed = self.camera.get()
                if failed or item is None:
                    raise nav.BodyAbort('Camera unavailable')
                seq, captured, frame = item
                if captured < after or time.monotonic()-captured > nav.MAX_FRAME_AGE:
                    continue
                self.last_frame = seq
                people = self.detector.detect(frame)
            self.publish_preview(seq, captured, frame, people, 'SEARCH')
            self.check()
            attempts += 1
            if not people:
                # Nobody in view: stop waiting after a few empty frames instead of
                # burning the whole observation window.
                empty += 1
                votes, previous, previous_depth = 0, None, None
                if empty >= EMPTY_FRAMES_GIVE_UP:
                    break
                continue
            empty = 0
            if len(people) > 1:
                raise nav.BodyAbort('Multiple people; recall ambiguous')
            age = time.monotonic()-captured
            if age > STATIONARY_POSE_MAX_AGE or len(people) != 1 or not people[0]['body_ok']:
                votes, previous, previous_depth = 0, None, None
                if people:
                    print(f"POSE HOLD: {people[0]['source']} strong={people[0]['body_ok']} age={age:.2f}s limit={STATIONARY_POSE_MAX_AGE:.2f}s", flush=True)
                continue
            person = people[0]
            depth = person.get('torso_depth_m')
            if self.args.realsense and (depth is None or not math.isfinite(depth) or depth <= 0):
                votes, previous, previous_depth = 0, None, None
                print('POSE HOLD: missing valid leg depth', flush=True)
                continue
            x = float(person['position'][0]); width = frame.shape[1]
            error = (x-width*(.5+self.args.forward_offset_x))/(width/2)
            strong += 1
            print(f'POSE ACCEPTED: age={age:.2f}s', flush=True)
            consistent_depth = (not self.args.realsense or
                                (depth is not None and previous_depth is not None and abs(depth-previous_depth) <= .25))
            votes = votes+1 if previous is not None and abs(error-previous) <= .25 and consistent_depth else 1
            previous, previous_depth = error, depth
            if votes >= POSE_VOTES:
                self.person_depth_cm = depth * 100 if depth is not None else None
                print(f'PERSON VERIFIED: {person["source"]}, error {error:+.2f}, votes {votes}, RealSense leg depth {depth*100:.1f} cm' if depth is not None else f'PERSON VERIFIED: {person["source"]}, error {error:+.2f}, votes {votes}', flush=True)
                return error
        print(f'NO VERIFIED POSE: yaw={nav.current_yaw:+.0f}, frames={attempts}, strong={strong}', flush=True)
        return None

    def clap_hint(self):
        """Two separate, consistent sound events; not an acoustic clap classifier."""
        self.head(0)
        self.dog.body_stop()
        if voice.ears is None:
            print('CLAP: direction sensor unavailable; camera search', flush=True)
            return None
        self.status = 'CLAP - settling / clearing sensor'
        try:
            # Drain latched events and require a quiet period after the head stops.
            voice.reset_sound_sensor()
            quiet_since = time.monotonic()
            quiet_deadline = quiet_since + 3.0
            while time.monotonic() < quiet_deadline:
                self.check()
                if voice.ears.isdetected():
                    voice.ears.read()
                    quiet_since = time.monotonic()
                if time.monotonic() - quiet_since >= CLAP_QUIET_SECONDS:
                    break
                time.sleep(.02)
            else:
                print('CLAP: background noise; using camera search', flush=True)
                return None
            voice.reset_sound_sensor()
            self.status = 'CLAP NOW - twice, one second apart'
            print('CLAP NOW: clap twice, about one second apart; waiting up to 8 seconds.', flush=True)
            end = time.monotonic() + CLAP_WAIT_SECONDS
            first = None
            while time.monotonic() < end:
                self.check()
                now = time.monotonic()
                if first is not None and now-first[0] > CLAP_MAX_GAP:
                    first = None
                    print('CLAP: first event expired; waiting for a new pair', flush=True)
                if voice.ears.isdetected():
                    raw = float(voice.ears.read())
                    if math.isfinite(raw) and 0 <= raw < 360:
                        angle = voice.calibrated_angle(raw)
                        if first is None:
                            first = (now, angle)
                            print(f'CLAP CANDIDATE 1/2: {angle:+.1f} deg; waiting for second', flush=True)
                        elif now-first[0] >= CLAP_MIN_GAP:
                            delta = (angle-first[1]+180)%360-180
                            if abs(delta) <= CLAP_ANGLE_TOLERANCE:
                                hint = (first[1]+delta/2+180)%360-180
                                print(f'SOUND HINT CONFIRMED: two events; heading {hint:+.1f} deg', flush=True)
                                return hint
                            print('CLAP: inconsistent directions; discarding pair', flush=True)
                            first = None
                    else:
                        voice.reset_sound_sensor()
                time.sleep(.02)
        except nav.BodyAbort:
            raise
        except Exception as exc:
            print(f'CLAP sensor error: {exc}; using camera search', flush=True)
        print('CLAP: no confirmed pair; using camera search', flush=True)
        return None

    def head_sweep(self):
        """Turn the head left and right for show. No detection, no decisions."""
        self.status = 'HEAD SEARCH'
        for yaw in HEAD_SCAN:
            self.head(yaw)
        self.head(0)

    def recall(self):
        self.deadline = time.monotonic() + SEARCH_SECONDS
        self.status = 'STANDING / CALIBRATING'
        bias = nav.prepare_body()
        voice.current_posture = 'standing'
        voice.last_head_pitch = 0
        # Preparation does not consume the search budget.
        search_deadline = time.monotonic() + SEARCH_SECONDS
        self.deadline = search_deadline
        alignment_deadline = None
        # Head search is a show only: look left and right with no vision processing.
        # One forward-facing check follows, so a person straight ahead is not
        # walked past by the body search.
        self.head_sweep()
        candidate = self.observe(self.head(0), seconds=SEARCH_OBSERVE_SECONDS)
        hint_direction = None
        if candidate is None and self.args.clap_assist:
            angle = self.clap_hint()
            self.check()
            if angle is not None and abs(angle) > CLAP_FRONT_TOLERANCE:
                hint_direction = 1 if angle > 0 else -1
                print(f'CLAP SEARCH: {"RIGHT" if hint_direction > 0 else "LEFT"} first; camera confirmation required', flush=True)
            elif angle is not None:
                candidate = self.observe(self.head(0))
        # Listening for the clap does not consume the search budget.
        search_deadline = time.monotonic() + SEARCH_SECONDS
        self.deadline = search_deadline
        search_turns = align_turns = 0
        relative_heading = travel = 0.0
        sweeping_right = False
        left_endpoint = None
        while True:
            self.check()
            searching = candidate is None
            if not searching:
                if alignment_deadline is None:
                    alignment_deadline = time.monotonic() + ALIGN_SECONDS
                    self.deadline = alignment_deadline
                    print('PERSON FOUND: separate alignment budget started', flush=True)
                direction = heading_decision(nav.current_yaw, candidate, self.args.align_error)
                if direction == 0:
                    self.status = 'APPROACHING'
                    print('RECALL: aligned; starting range-guided approach', flush=True)
                    self.deadline = float('inf')
                    return (nav.demo_forward(self.camera) if self.args.legacy_straight
                            else heading_guided_forward(self.camera, bias, self))
                if align_turns >= MAX_ALIGN_TURNS:
                    raise nav.BodyAbort('Alignment turn limit; no forward movement')
                align_turns += 1
                self.status = 'ALIGNING RIGHT' if direction > 0 else 'ALIGNING LEFT'
            else:
                # Never start another search sweep after losing an acquired person.
                # One bounded stationary head scan is attempted below after alignment turns.
                if alignment_deadline is not None:
                    self.head(0)
                    return 'Person lost during alignment; no forward movement'
                if (search_turns >= MAX_SEARCH_TURNS or travel >= MAX_SEARCH_TRAVEL_DEG
                        or (hint_direction is not None and travel >= 360)
                        or (left_endpoint is not None and relative_heading-left_endpoint >= 360)):
                    self.head(0)
                    return 'Person not found; no forward movement'
                if hint_direction is not None:
                    direction = hint_direction
                else:
                    direction, sweeping_right = search_direction(relative_heading, sweeping_right)
                if hint_direction is None and sweeping_right and left_endpoint is None:
                    left_endpoint = relative_heading
                    print('SEARCH: left probe complete; sweeping RIGHT', flush=True)
                search_turns += 1
                self.status = 'BODY SEARCH RIGHT' if direction > 0 else 'BODY SEARCH LEFT'
            self.head(0)
            self.check()
            print(self.status, flush=True)
            rotation = nav.turn_body_cycle(direction, bias, self.camera)
            if searching:
                relative_heading += rotation
                travel += abs(rotation)
                print(f'SEARCH HEADING: {relative_heading:+.1f} deg; travel {travel:.1f} deg', flush=True)
            candidate = self.observe(self.head(0), seconds=SEARCH_OBSERVE_SECONDS if searching else STATIONARY_OBSERVE_SECONDS)
            # At the left probe boundary, inspect both sides before reversing.
            # On the right sweep, use head scans less often to save time.
            if candidate is None and (not searching or
                    (hint_direction is None and not sweeping_right and relative_heading <= -LEFT_PROBE_DEG) or
                    search_turns % 5 == 0):
                self.head_sweep()

    def posture(self, action, pitch, speed, name):
        self.check()
        self.dog.body_stop()
        self.dog.head_move_raw([[0, 0, pitch]], immediately=False, speed=voice.HEAD_SPEED)
        self.dog.do_action(action, step_count=voice.POSTURE_STEPS, speed=speed, pitch_comp=pitch)
        end = time.monotonic()+10
        while not self.dog.is_legs_done() or not self.dog.is_head_done():
            self.check()
            if time.monotonic() >= end:
                raise nav.BodyAbort('Posture timeout')
            time.sleep(.02)
        voice.current_posture, voice.last_head_pitch = name, pitch
        nav.current_yaw, nav.current_pitch = 0, pitch

    def manual_walk(self, action):
        """Supervised manual walk; no person lock needed. Forward is MANUAL_FORWARD_STEPS
        gait steps and ends cleanly (no fault) at the stop distance; backward is one cycle."""
        steps = MANUAL_FORWARD_STEPS if action == 'forward' else 1
        self.deadline = time.monotonic() + 25 + 5 * steps
        if action == 'backward' and not self.args.allow_backward:
            print('Backward disabled: restart with --allow-backward only after checking rear clearance.', flush=True)
            return
        self.head(0)
        if voice.current_posture != 'standing':
            self.posture('stand', 0, voice.STAND_SPEED, 'standing')
        # Rear clearance cannot be measured by a forward-facing camera.
        if action == 'backward':
            print('SUPERVISED BACKWARD: confirm rear is clear; one cycle only', flush=True)
        def guard():
            """True to continue; False at the forward stop distance."""
            self.check()
            if not self.args.realsense:
                raise nav.BodyAbort('Manual walking requires RealSense')
            try:
                nav.target_depth_gate.check(self.args.stop_cm + 15 if action == 'forward' else 0)
            except ValueError as exc:
                if action == 'forward' and ('stop distance reached' in str(exc) or 'blind zone' in str(exc)):
                    return False
                raise nav.BodyAbort(str(exc)) from exc
            return True
        try:
            if not guard():
                print('FORWARD: already at the stop distance', flush=True)
                return
            if not self.dog.is_legs_done() or not self.dog.is_head_done():
                raise nav.BodyAbort('Servos busy')
            if action == 'forward':
                print(f'FORWARD {steps} steps - SPACE STOPS', flush=True)
            self.dog.do_action(action, step_count=steps, speed=nav.BODY_WALK_SPEED, pitch_comp=0)
            end = time.monotonic() + nav.BODY_TURN_TIMEOUT * steps
            while True:
                if not guard():
                    self.dog.body_stop()
                    print('FORWARD: stop distance reached', flush=True)
                    break
                if self.dog.is_legs_done():
                    break
                if time.monotonic() >= end:
                    raise nav.BodyAbort('Manual gait timeout')
                time.sleep(.02)
        finally:
            self.dog.body_stop()

    def schedule_idle(self, first=False):
        low, high = (2.0, 4.0) if first else (self.args.release_min, self.args.release_max)
        self.idle_next = time.monotonic() + random.uniform(low, high)

    def depth_reading(self, after, frames=3, timeout=1.5):
        """Median closest-object distance (cm) over fresh frames captured after `after`.

        0.0 means blocked or inside the camera's blind zone; None means no fresh depth.
        """
        values, last, end = [], -1, time.monotonic() + timeout
        while len(values) < frames and time.monotonic() < end:
            self.check()
            item, _ = self.camera.get()
            seq, captured, frame = item
            if seq == last or captured < after:
                time.sleep(.02)
                continue
            last = seq
            cm = closest_object(frame)['cm']
            values.append(cm)
        if len(values) < frames:
            return None
        if any(v is None for v in values):
            return 0.0
        return statistics.median(values)

    def survey(self):
        """Look left, ahead and right with the depth camera; returns cm for each."""
        clear = {}
        for name, yaw in (('left', -IDLE_SURVEY_YAW), ('front', 0.0), ('right', IDLE_SURVEY_YAW)):
            clear[name] = self.depth_reading(self.head(yaw))
        self.head(0)
        return clear

    def idle_choose(self, clear):
        """Pick a random release move that the depth survey says is safe."""
        standing = voice.current_posture == 'standing'
        options = ['SIT', 'LIE_DOWN', 'WAG_TAIL', 'BARK']
        if not standing:
            options.append('STAND')
        else:
            front, left, right = clear.get('front'), clear.get('left'), clear.get('right')
            if front is not None and front >= IDLE_SHAKE_MIN_CM:
                options.append('SHAKE')
            if front is not None and front >= self.args.stop_cm + IDLE_FORWARD_MARGIN_CM:
                options.append('MOVE_FORWARD')
            if front is not None and front >= IDLE_TURN_MIN_CM:
                if left is not None and left >= IDLE_TURN_MIN_CM: options.append('TURN_LEFT')
                if right is not None and right >= IDLE_TURN_MIN_CM: options.append('TURN_RIGHT')
            # No rear sensor: reverse is only ever used if the operator enabled it.
            if self.args.allow_backward and front is not None and front >= IDLE_TURN_MIN_CM:
                options.append('MOVE_BACKWARD')
        # Do not repeat the move just made, or one that changes nothing.
        skip = {self.idle_last, {'sitting': 'SIT', 'lying': 'LIE_DOWN'}.get(voice.current_posture)}
        options = [o for o in options if o not in skip] or options
        return random.choice(options)

    def idle_act(self):
        self.deadline = time.monotonic() + 90
        standing = voice.current_posture == 'standing'
        clear = self.survey() if standing else {}
        choice = self.idle_choose(clear)
        shown = ', '.join(f'{k} {v:.0f}' if v is not None else f'{k} n/a' for k, v in clear.items())
        print(f'RELEASE: {choice}' + (f' (clearance cm: {shown})' if shown else ''), flush=True)
        self.idle_last = choice
        self.status = 'RELEASED - ' + choice
        self.execute(choice, turn_limit=IDLE_TURN_DEG)

    def execute(self, command, turn_limit=80):
        """Run one palette command (everything except Come here / Release)."""
        if command in ('SIT','STAND','LIE_DOWN'):
            action, pitch, speed, name = {'SIT':('sit',voice.SIT_PITCH,voice.SIT_SPEED,'sitting'), 'STAND':('stand',voice.STAND_PITCH,voice.STAND_SPEED,'standing'), 'LIE_DOWN':('lie',voice.LIE_PITCH,voice.LIE_SPEED,'lying')}[command]
            self.posture(action,pitch,speed,name)
        elif command in ('SHAKE','WAG_TAIL','BARK'):
            # Existing V7 actions may block until their current action ends.
            voice.execute_command(command)
            self.check()
        elif command in ('MOVE_FORWARD','MOVE_BACKWARD'):
            self.manual_walk('forward' if command == 'MOVE_FORWARD' else 'backward')
        elif command in ('TURN_LEFT','TURN_RIGHT'):
            bias=nav.prepare_body()
            direction=1 if command=='TURN_RIGHT' else -1
            angle=0
            for _ in range(10):
                self.check()
                if angle>=turn_limit: break
                angle+=abs(nav.turn_body_cycle(direction,bias,self.camera))
        else:
            self.dog.body_stop()

    def run_command(self, command):
        cleanup_ok = True
        self.deadline = float('inf')
        self.status = command
        self.idle_active = command == 'IDLE_ACT'
        try:
            self.check()
            if command == 'COME_HERE':
                print('RECALL RESULT:', self.recall(), flush=True)
            elif command == 'RELEASE':
                if not self.args.realsense:
                    print('RELEASE needs the depth camera (--realsense); not entering release mode.', flush=True)
                else:
                    self.idle_mode = True
                    self.schedule_idle(first=True)
                    print('RELEASE: random moves every few seconds, avoiding obstacles with depth. Say any command to take over; Stop ends it.', flush=True)
            elif command == 'IDLE_ACT':
                self.idle_act()
            else:
                self.execute(command)
        except Exception as exc:
            with self.lock:
                if not (isinstance(exc, nav.BodyAbort) and str(exc) == 'Operator stop' and self.intentional_stop):
                    self.intentional_stop = False
                self.fault = True
                self.last_fault = str(exc)
            print('TASK STOPPED:', exc, flush=True)
            if self.idle_mode:
                print('RELEASE ended by the fault above.', flush=True)
            self.idle_mode = False
            voice.current_posture = 'unknown'
        finally:
            try:
                self.dog.body_stop()
                if self.fault or nav.body_cancel.is_set():
                    self.dog.head_stop()
            except Exception as exc:
                cleanup_ok = False
                with self.lock:
                    self.fault = True
                    self.intentional_stop = False
                    self.last_fault = 'Motor cleanup failed: ' + str(exc)
                print('Motor cleanup fault:', exc, flush=True)
            with self.lock:
                if nav.body_cancel.is_set():
                    self.fault = True
                if self.fault:
                    # Discard queued and in-flight speech from the failed task.
                    self.command_epoch += 1
                    while not self.commands.empty():
                        self.commands.get_nowait()
                self.recovery_pending = bool(
                    self.args.unsupervised and self.fault and cleanup_ok
                    and not self.intentional_stop and not nav.body_cancel.is_set()
                    and not self.shutdown.is_set())
                self.recovery_deadline = time.monotonic() + 3.0
                self.idle_active = False
                if self.idle_mode and not self.fault:
                    self.schedule_idle()
                self.status = ('STOPPED - say Resume' if self.intentional_stop else
                               'FAULT - inspect, R to rearm') if self.fault else ('RELEASED' if self.idle_mode else 'LISTENING')
                if self.recovery_pending:
                    self.status = 'STOPPING - waiting for servos'
                self.busy.clear()
            self.try_auto_recover()
            print(self.status, flush=True)

    def try_auto_recover(self):
        """Return to command listening only; never restart a gait or stand up."""
        with self.lock:
            if (not self.recovery_pending or self.busy.is_set()
                    or self.shutdown.is_set()):
                return
            if self.intentional_stop or nav.body_cancel.is_set():
                self.recovery_pending = False
                return
            try:
                stationary = self.dog.is_legs_done() and self.dog.is_head_done()
            except Exception as exc:
                self.recovery_pending = False
                self.status = 'FAULT - servo status unavailable; R to rearm'
                print('Auto-listen blocked:', exc, flush=True)
                return
            if not stationary:
                if time.monotonic() >= self.recovery_deadline:
                    self.recovery_pending = False
                    self.status = 'FAULT - servos did not stop; R to rearm'
                    print(self.status, flush=True)
                return
            while not self.commands.empty():
                self.commands.get_nowait()
            self.recovery_pending = False
            self.fault = False
            self.intentional_stop = False
            self.deadline = float('inf')
            self.status = 'LISTENING'
            # A new command must acquire fresh visual/range evidence.
            self.person_depth_cm = None
            self.last_frame = -1
            with self.preview_lock:
                self.preview = None
            print('UNSUPERVISED: stopped after fault; LISTENING for a new command. '
                  'Last fault: ' + str(self.last_fault), flush=True)

    def stop(self, intentional=False):
        with self.lock:
            self.recovery_pending = False
            self.idle_mode = False
            self.command_epoch += 1
            # A later voice stop must never downgrade an existing hardware fault.
            self.intentional_stop = intentional and (not self.fault or self.intentional_stop)
            nav.body_cancel.set()
            self.fault = True
            while True:
                try: self.commands.get_nowait()
                except queue.Empty: break
            if not self.busy.is_set():
                self.status = 'STOPPED - say Resume' if self.intentional_stop else 'FAULT - inspect, R to rearm'
        print('STOP requested', flush=True)

    def resume(self):
        with self.lock:
            if self.shutdown.is_set():
                return
            if self.busy.is_set():
                print('Still stopping; say Resume again when stationary.', flush=True)
                return
            if not self.fault:
                print('Already listening.', flush=True)
                return
            if not self.intentional_stop:
                print('Safety fault: inspect robot and press R. Voice resume blocked.', flush=True)
                return
            try:
                stationary = self.dog.is_legs_done() and self.dog.is_head_done()
            except Exception as exc:
                self.intentional_stop = False
                print('Servo status fault:', exc, '; inspect and press R.', flush=True)
                return
            if not stationary:
                print('Servos still busy; say Resume again when stationary.', flush=True)
                return
            nav.body_cancel.clear()
            self.fault = False
            self.intentional_stop = False
            self.status = 'LISTENING'
        print('VOICE RESUME: rearmed; waiting for a new command.', flush=True)

    def dispatch(self, command, expected_epoch=None):
        if command in ('STOP','STAY'):
            self.stop(intentional=True)
            return
        if command == 'RESUME':
            self.resume()
            return
        with self.lock:
            if expected_epoch is not None and expected_epoch != self.command_epoch:
                print('Discarded speech spanning a stop/fault; please repeat the new command.', flush=True)
                return
            if self.fault:
                print('Command ignored: say Resume.' if self.intentional_stop else 'Command ignored: safety fault; inspect and press R.', flush=True)
                return
            user = command not in ('IDLE_ACT',)
            if self.shutdown.is_set():
                return
            if self.busy.is_set() and not (self.idle_active and user):
                return                      # a user command during a release move is queued instead
            if user and command != 'RELEASE':
                self.idle_mode = False      # the operator took control
            try: self.commands.put_nowait(command)
            except queue.Full: pass

    def listen(self, recognizer):
        # Reuse V7 audio stream, resampling, grammar and confidence checks.
        while not self.shutdown.is_set():
            try:
                with self.lock:
                    epoch = self.command_epoch
                command = voice.listen_for_command(recognizer)
                if command is not None and not self.shutdown.is_set():
                    self.dispatch(command, expected_epoch=epoch)
            except Exception as exc:
                print('VOICE ERROR:', exc, flush=True)
                self.stop()
                return

    def loop(self):
        self.preview_thread = threading.Thread(target=self.preview_loop, daemon=True)
        self.preview_thread.start()
        while not self.shutdown.is_set():
            self.try_auto_recover()
            item, failed = self.camera.get()
            if failed: raise RuntimeError('Camera failed')
            if item is not None:
                frame=item[2].copy()
                note = 'LIVE | no current pose overlay'
                with self.preview_lock:
                    snapshot = self.preview
                if snapshot is not None:
                    _, captured, detected_frame, people, phase = snapshot
                    age = time.monotonic()-captured
                    phase_ok = ((phase == 'IDLE' and not self.busy.is_set()) or
                                (phase == 'SEARCH' and self.busy.is_set() and self.status != 'APPROACHING') or
                                (phase == 'WALK' and self.busy.is_set() and self.status == 'APPROACHING') or
                                (phase == 'DEPTH' and self.busy.is_set()))
                    if phase_ok and age <= 3.0:
                        frame = detected_frame.copy()
                        self.draw_detections(frame, people)
                        note = f'{phase} | People: {len(people)} | frame {age*1000:.0f} ms old'
                        if age > nav.MAX_FRAME_AGE:
                            note += ' | STALE (display only)'
                if self.status == 'APPROACHING' and not self.args.walk_preview:
                    note = 'Range-guided walking | vision overlay paused'
                    if self.args.realsense:
                        c = nav.target_depth_gate.closest_cm()
                        note += ' | closest ' + (f'{c:.0f} cm' if c is not None else 'n/a')
                if self.args.realsense and 'People:' not in note:
                    draw_closest(frame, measurement=closest_object(frame))
                cv.putText(frame, note, (10, frame.shape[0]-12), cv.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),3)
                cv.putText(frame, note, (10, frame.shape[0]-12), cv.FONT_HERSHEY_SIMPLEX,.48,(0,255,255),1)
                cv.putText(frame,self.status,(10,28),cv.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                cv.putText(frame,'SPACE stop | R rearm | Q quit',(10,55),cv.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
                center = int(frame.shape[1] * (.5 + self.args.forward_offset_x))
                cv.line(frame, (center, 65), (center, frame.shape[0]-1), (0, 255, 255), 1)
                cv.imshow('PiDog integrated V1 - detection overlay',frame)
            key=cv.waitKey(1)&255
            if key in (ord('q'),27): break
            if key==32: self.stop()
            if key==ord('r') and not self.busy.is_set():
                with self.lock:
                    self.recovery_pending=False
                    self.command_epoch += 1
                    self.fault=False
                    self.intentional_stop=False
                    nav.body_cancel.clear()
                    self.status='LISTENING'
                print('Rearmed after operator inspection',flush=True)
            if key==ord('g'): self.dispatch('COME_HERE')
            if self.worker is not None and not self.worker.is_alive():
                self.worker.join(); self.worker=None
            if (self.idle_mode and self.worker is None and not self.busy.is_set() and self.commands.empty()
                    and not self.fault and time.monotonic() >= self.idle_next):
                self.dispatch('IDLE_ACT')
            if self.worker is None:
                with self.lock:
                    if not self.fault and not self.commands.empty():
                        command=self.commands.get_nowait()
                        nav.body_cancel.clear()
                        self.busy.set()
                        self.worker=threading.Thread(target=self.run_command,args=(command,))
                        self.worker.start()
            time.sleep(.015)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',default='yolo11n-pose.pt')
    parser.add_argument('--stop-cm',type=float,default=None,
                        help='Stop when the closest object in the forward depth corridor is this close (cm). Default 30 with --realsense, 45 otherwise')
    parser.add_argument('--forward-offset-x',type=float,default=nav.CENTER_OFFSET_X,
                        help='Horizontal camera alignment offset as fraction of frame width')
    parser.add_argument('--align-error',type=float,default=ALIGN_ERROR,
                        help='Normalized initial alignment deadband; default .25')
    parser.add_argument('--legacy-straight',action='store_true',
                        help='Use original V6 range-only approach without heading correction')
    parser.add_argument('--walk-preview', action=argparse.BooleanOptionalAction, default=None, help='Show skeleton during walking (default: off with --realsense, on otherwise); inference while walking costs CPU')
    parser.add_argument('--clap-assist', action=argparse.BooleanOptionalAction, default=True, help='Use two consistent sound-direction events when camera search fails')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--supervised', action='store_true', help='Require manual rearm after a fault')
    mode.add_argument('--unsupervised', action='store_true',
                      help='After a command fault, stop and return to listening once servos are idle; never retry automatically')
    parser.add_argument('--realsense',action=argparse.BooleanOptionalAction,default=True,help='Use aligned RealSense leg depth (default)')
    parser.add_argument('--release-min',type=float,default=8.0,help='Release mode: minimum seconds between random moves (default 8)')
    parser.add_argument('--release-max',type=float,default=20.0,help='Release mode: maximum seconds between random moves (default 20)')
    parser.add_argument('--allow-backward',action='store_true',help='Allow supervised one-cycle reverse motion; no rear sensor')
    parser.add_argument('--imgsz',type=int,default=416,choices=[320,416,640])
    parser.add_argument('--steps-per-cycle',type=int,default=None,
                        help='Max forward gait steps chained between visual re-checks (1-6). Default 4')
    parser.add_argument('--step-headroom-cm',type=float,default=25.0,
                        help='Open range needed per extra chained step (default 25 cm). Lower = longer chains')
    parser.add_argument('--walk-speed', type=int, default=None,
                        help='Forward gait speed 30-100 (default 100, the robot_hat maximum)')
    parser.add_argument('--turn-speed', type=int, default=None,
                        help='Turn gait speed 30-100 (default 100, the robot_hat maximum)')
    args=parser.parse_args()
    args.walk_speed = args.walk_speed if args.walk_speed is not None else 100
    args.turn_speed = args.turn_speed if args.turn_speed is not None else 100
    if not 30 <= args.walk_speed <= 100 or not 30 <= args.turn_speed <= 100:
        parser.error('Gait speeds must be between 30 and 100')
    nav.BODY_WALK_SPEED = args.walk_speed
    nav.BODY_TURN_SPEED = args.turn_speed
    print(f'Gait speeds: forward {args.walk_speed}, turn {args.turn_speed}', flush=True)
    if args.walk_preview is None: args.walk_preview = not args.realsense
    if args.realsense and args.legacy_straight:
        parser.error('--realsense requires visual approach; omit --legacy-straight')
    nav.USE_REALSENSE=args.realsense
    nav.target_depth_gate.enabled=args.realsense
    if not math.isfinite(args.forward_offset_x) or not -.25 <= args.forward_offset_x <= .25:
        parser.error('--forward-offset-x must be between -.25 and .25')
    if not math.isfinite(args.align_error) or not .12 <= args.align_error <= .30:
        parser.error('--align-error must be between .12 and .30')
    if not (math.isfinite(args.release_min) and math.isfinite(args.release_max) and 2 <= args.release_min <= args.release_max <= 600):
        parser.error('--release-min/--release-max must satisfy 2 <= min <= max <= 600 seconds')
    if args.steps_per_cycle is None: args.steps_per_cycle = 4
    if not math.isfinite(args.step_headroom_cm) or not 10 <= args.step_headroom_cm <= 100: parser.error('--step-headroom-cm must be 10-100')
    if not 1 <= args.steps_per_cycle <= 6: parser.error('--steps-per-cycle must be 1-6')
    if args.stop_cm is None: args.stop_cm = 30.0 if args.realsense else 45.0
    low = 30 if args.realsense else 45
    if not math.isfinite(args.stop_cm) or not low<=args.stop_cm<=150: parser.error(f'--stop-cm must be {low}-150 cm')
    if not callable(getattr(nav,'demo_forward',None)): parser.error('Install the working V6 demo approach file first')
    voice.ENABLE_RGB=False; voice.rgb_available=False
    nav.SUPERVISED_TURNS=True; nav.APPROACH_STOP_CM=args.stop_cm
    nav.IMAGE_SIZE=args.imgsz; nav.HEAD_SPEED=60
    nav.MAX_FRAME_AGE=.8
    voice.SetLogLevel(-1)
    voice.mic_device,voice.mic_rate=voice.find_microphone()
    model=YOLO(args.model,task='pose')
    speech=voice.Model(str(voice.MODEL_PATH))
    # Extend the imported voice grammar only in this integrated program.
    voice.COMMANDS.update({'resume':'RESUME', 'move forward':'MOVE_FORWARD', 'go forward':'MOVE_FORWARD', 'walk forward':'MOVE_FORWARD', 'forward':'MOVE_FORWARD', 'move backward':'MOVE_BACKWARD', 'move backwards':'MOVE_BACKWARD', 'go back':'MOVE_BACKWARD', 'walk backward':'MOVE_BACKWARD', 'backward':'MOVE_BACKWARD', 'release':'RELEASE', 'free time':'RELEASE'})
    voice.CONFIDENCE.update({'MOVE_FORWARD':.75,'MOVE_BACKWARD':.80,'RELEASE':.80})
    voice.CONFIDENCE['RESUME'] = .85
    recognizer=voice.KaldiRecognizer(speech,voice.VOSK_RATE,json.dumps(list(voice.COMMANDS)+['[unk]']))
    recognizer.SetWords(True)
    cap=nav.open_capture(nav.CAMERA_DEVICE,args.realsense)
    if not cap.isOpened(): cap.release(); raise RuntimeError('Camera unavailable')
    cap.set(cv.CAP_PROP_FRAME_WIDTH,640); cap.set(cv.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv.CAP_PROP_BUFFERSIZE,1)
    camera=nav.LatestCamera(cap)
    dog=None; ctl=None
    try:
        dog=Pidog(); nav.my_dog=voice.my_dog=dog
        voice.ears = next((v for v in vars(dog).values() if isinstance(v, voice.SoundDirection)), None)
        print(f"Clap assist: {'ON' if args.clap_assist and voice.ears is not None else 'OFF / unavailable'}", flush=True)
        dog.body_stop()
        if args.unsupervised:
            print('Unsupervised command recovery: faults stop motion, then wait for a NEW command. '
                  'Depth covers forward space only; turning/rear clearance is not guaranteed.', flush=True)
        else:
            print('Supervised demo: clear ALL sides; person remains stationary. Range does not identify a person.')
            input('Inspect stance and area, then press Enter: ')
        ctl=Controller(args,model,camera,dog)
        threading.Thread(target=ctl.listen,args=(recognizer,),daemon=True).start()
        print('Bidirectional search: short left probe, then right sweep; separate alignment budget.', flush=True)
        print(f'Visual recall V9 (V8 + voice resume): {"OFF (legacy)" if args.legacy_straight else "ON"}; forward offset {args.forward_offset_x:+.2f}; alignment tolerance {args.align_error:.2f}', flush=True)
        print('Say Come here, Release, Move forward (3 steps), Move backward, Turn left/right, Stand, Sit, Lie down, Stop, or Resume. G tests recall. SPACE safety stop; R manual rearm; Q quit.',flush=True)
        ctl.loop()
    finally:
        if ctl is not None:
            ctl.shutdown.set(); ctl.stop()
            if ctl.worker is not None: ctl.worker.join()
            if ctl.preview_thread is not None: ctl.preview_thread.join()
        camera.close(); cv.destroyAllWindows()
        if dog is not None:
            dog.body_stop(); dog.close()


if __name__=='__main__':
    main()
