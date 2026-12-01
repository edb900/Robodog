#!/usr/bin/env python3
"""Person following using Ultralytics and the SunFounder PiDog library.
Pi (local desktop): python3 robodog_follow.py --camera /dev/video8 --live
Laptop preview:     python robodog_follow.py --camera 0
Keys in video window: S select largest person and follow; R/Space stop; Q quit.
Live mode stands and centers the head at startup; closing uses Pidog.close(),
which lies down. Only run one robot control program at a time.
Camera must be mounted facing forward on the robot, with an unmirrored image.
Ultrasonic measures the nearest front return, NOT the selected person's range.
This is obstacle stopping, not path planning or owner recognition. The sensor
cannot guarantee clearance beside/behind the robot or detect floor drop-offs.
Defaults: YOLO11n, 320px, servo speed 35, front stop 35cm, forward stop 60cm,
forward resume 70cm, stale vision 0.8s, stale distance 0.5s. Tune on hardware.
Prerequisites: existing working pidog/robot-hat installation on Pi; OpenCV and
Ultralytics in the SAME Python environment. Preview does not import pidog.
API references:
https://docs.sunfounder.com/projects/pidog/en/latest/python/py_b6_preset_action.html
https://docs.sunfounder.com/projects/pidog/en/latest/python/py_b5_stop_action.html
https://docs.sunfounder.com/projects/pidog/en/latest/python/py_b2_leg_move.html
"""
import argparse
import math
import threading
import time


class Shared:
    def __init__(self):
        self.lock = threading.Lock()
        self.intent = ('stop', 0.0)
        self.distance = (None, 0.0)
        self.status = 'STOP - select a person'
        self.error = None


def visual_action(box, width, height):
    if box is None:
        return 'stop'
    x1, y1, x2, y2 = box
    # Conservative image-size guard; not a calibrated distance estimate.
    if (y2-y1)/height >= 0.85:
        return 'stop'
    error = ((x1+x2)/2 - width/2)/(width/2)
    if error < -0.15:
        return 'turn_left'
    if error > 0.15:
        return 'turn_right'
    return 'forward'


class Policy:
    def __init__(self, args):
        self.args = args
        self.forward_blocked = True

    def decide(self, intent, reading, now):
        action, observed = intent
        distance, sampled = reading
        if action == 'stop':
            return 'stop', 'STOP - unselected, lost, or target fills image'
        if now-observed > self.args.vision_timeout:
            return 'stop', 'STOP - vision stale'
        if (distance is None or not math.isfinite(distance) or
                not 2 <= distance <= 400 or now-sampled > 0.5):
            self.forward_blocked = True
            return 'stop', 'STOP - distance invalid/stale'
        if distance <= self.args.follow_cm:
            self.forward_blocked = True
        elif distance >= self.args.follow_cm + 10:
            self.forward_blocked = False
        if distance <= self.args.stop_cm:
            return 'stop', 'STOP - front obstacle'
        if action == 'forward' and self.forward_blocked:
            return 'stop', 'STOP - following clearance'
        return action, action.upper()


class Motion:
    """One gait cycle at a time. All runtime motor calls belong to this worker."""
    def __init__(self, dog, speed):
        self.dog, self.speed = dog, speed
        self.current = 'stop'
        self.last_issue = 0.0

    def tick(self, action, now):
        if action == 'stop':
            if self.current != 'stop':
                self.dog.body_stop()
            self.current = 'stop'
            return
        # Let the current cycle finish before changing direction. Stops override.
        if self.dog.is_legs_done() and now-self.last_issue >= 0.15:
            self.dog.do_action(action, step_count=1, speed=self.speed)
            self.current = action
            self.last_issue = now


def sensor_loop(dog, shared, halt):
    while not halt.is_set():
        began = time.monotonic()
        try:
            value = float(dog.ultrasonic.read_distance())
        except Exception:
            value = None
        with shared.lock:
            shared.distance = (value, began)
        halt.wait(0.07)


def control_loop(dog, shared, halt, args):
    motion, policy = Motion(dog, args.speed), Policy(args)
    try:
        while not halt.is_set():
            with shared.lock:
                intent, distance = shared.intent, shared.distance
            action, status = policy.decide(intent, distance, time.monotonic())
            motion.tick(action, time.monotonic())
            with shared.lock:
                shared.status = status
            halt.wait(0.025)
    except Exception as exc:
        with shared.lock:
            shared.error = str(exc)
        halt.set()
    finally:
        dog.body_stop()


class Camera:
    """Drain capture continuously so inference uses the latest available frame."""
    def __init__(self, cap):
        self.cap = cap
        self.lock = threading.Lock()
        self.latest = None
        self.failed = False
        self.halt = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        sequence = 0
        while not self.halt.is_set():
            began = time.monotonic()
            ok, frame = self.cap.read()
            with self.lock:
                if not ok:
                    self.failed = True
                    return
                sequence += 1
                self.latest = (sequence, began, frame)

    def get(self):
        with self.lock:
            return self.latest, self.failed

    def close(self):
        self.halt.set()
        self.thread.join(timeout=1)
        self.cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--camera', default='/dev/video0')
    p.add_argument('--model', default='yolo11n.pt')
    p.add_argument('--imgsz', type=int, default=320)
    p.add_argument('--conf', type=float, default=0.5)
    p.add_argument('--live', action='store_true')
    p.add_argument('--speed', type=int, default=35)
    p.add_argument('--stop-cm', type=float, default=35)
    p.add_argument('--follow-cm', type=float, default=60)
    p.add_argument('--vision-timeout', type=float, default=0.8)
    args = p.parse_args()
    if not (1 <= args.speed <= 100 and 2 < args.stop_cm < args.follow_cm < 390
            and 0 < args.vision_timeout <= 2 and 0 < args.conf < 1 and args.imgsz > 0):
        p.error('Invalid speed, distance thresholds, confidence, image size, or timeout (0-2s).')
    import cv2 as cv
    from ultralytics import YOLO
    model = YOLO(args.model)
    source = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f'Cannot open {args.camera}; close other camera apps.')
    cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
    camera = Camera(cap)
    shared, halt = Shared(), threading.Event()
    dog, controller, sensor = None, None, None
    target = None
    last_sequence = -1
    started = time.monotonic()
    frames = 0
    try:
        # Verify inference before starting robot hardware.
        while True:
            item, failed = camera.get()
            if failed or time.monotonic()-started > 5:
                raise RuntimeError('Camera did not deliver a frame.')
            if item is not None:
                break
            time.sleep(0.01)
        model.predict(item[2], imgsz=args.imgsz, verbose=False)
        if args.live:
            from pidog import Pidog
            dog = Pidog()
            for method in ('do_action', 'body_stop', 'is_legs_done', 'head_move', 'wait_all_done', 'close'):
                if not callable(getattr(dog, method, None)):
                    raise RuntimeError(f'Installed PiDog library lacks {method}.')
            print('LIVE: standing and centering head. S starts following.')
            dog.body_stop()
            dog.head_move([[0, 0, 0]], speed=40)
            dog.do_action('stand', step_count=1, speed=args.speed)
            dog.wait_all_done()
            sensor = threading.Thread(target=sensor_loop, args=(dog, shared, halt), daemon=True)
            controller = threading.Thread(target=control_loop, args=(dog, shared, halt, args), daemon=True)
            sensor.start()
            controller.start()
        else:
            print('PREVIEW ONLY: no robot connected; range is not simulated.')
        print('Focus video window: S select/follow, R or Space stop, Q quit.')
        started = time.monotonic()
        while not halt.is_set():
            item, failed = camera.get()
            if failed:
                raise RuntimeError('Camera read failed.')
            if item is None or time.monotonic()-item[1] > 2:
                raise RuntimeError('Camera stalled.')
            if item[0] == last_sequence:
                time.sleep(0.005)
                continue
            last_sequence, captured, original = item
            frame = original.copy()
            result = model.track(frame, persist=True, classes=[0], conf=args.conf,
                                 imgsz=args.imgsz, verbose=False)[0]
            people = {}
            for box in result.boxes:
                if box.id is not None:
                    people[int(box.id.item())] = tuple(map(int, box.xyxy[0].tolist()))
            if target not in people:
                target = None
            action = visual_action(people.get(target), frame.shape[1], frame.shape[0])
            with shared.lock:
                shared.intent = (action, captured)
                status, reading = shared.status, shared.distance[0]
            if not args.live:
                status = f'PREVIEW: {action.upper()} (live requires range clearance)'
            for ident, (x1,y1,x2,y2) in people.items():
                color = (0,255,0) if ident == target else (0,180,255)
                cv.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv.putText(frame, f'Person {ident}', (x1,max(20,y1-8)), cv.FONT_HERSHEY_SIMPLEX, .6, color, 2)
            frames += 1
            fps = frames/max(time.monotonic()-started, .001)
            distance_text = f'{reading:.0f}cm' if reading is not None else 'unavailable'
            cv.putText(frame, status, (10,25), cv.FONT_HERSHEY_SIMPLEX, .5, (0,255,255), 2)
            cv.putText(frame, f'{fps:.1f} FPS | front: {distance_text} | S follow / Space stop / Q quit',
                       (10,frame.shape[0]-15), cv.FONT_HERSHEY_SIMPLEX, .45, (255,255,255), 1)
            cv.imshow('Robodog Follow', frame)
            key = cv.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key in (ord('r'), 32, ord('s')):
                # Stop immediately on selection changes; fresh frame must authorize motion.
                target = None
                with shared.lock:
                    shared.intent = ('stop', time.monotonic())
            if key == ord('s') and people:
                target = max(people, key=lambda i: (people[i][2]-people[i][0])*(people[i][3]-people[i][1]))
        if shared.error:
            raise RuntimeError(f'Motor controller failed: {shared.error}')
    except KeyboardInterrupt:
        pass
    finally:
        halt.set()
        if controller is not None:
            controller.join(timeout=2)
        if sensor is not None:
            sensor.join(timeout=1)
        try:
            if dog is not None:
                try:
                    dog.body_stop()
                finally:
                    dog.close()
        finally:
            camera.close()
            cv.destroyAllWindows()


if __name__ == '__main__':
    main()
