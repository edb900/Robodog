#!/usr/bin/env python3
"""Supervised single-person voice recall. Requires the working demo V6 and voice V7."""
import argparse
import json
import math
import queue
import threading
import time
from pathlib import Path

import cv2 as cv
from ultralytics import YOLO
from pidog import Pidog
import voice_commands_v7 as voice
import body_alignment_v6 as nav

ROOT = Path(__file__).resolve().parent
MAX_SEARCH_TURNS = 26
MAX_ALIGN_TURNS = 8
SEARCH_SECONDS = 120.0
HEAD_SCAN = (0, 30, -30)
ALIGN_ERROR = .22
POSE_VOTES = 3


def heading_decision(yaw, error):
    # Calibrated servo sign: negative head yaw looks right.
    if abs(yaw) > 1:
        return 1 if yaw * nav.YAW_SIGN > 0 else -1
    if abs(error) > ALIGN_ERROR:
        return 1 if error > 0 else -1
    return 0


class DetectionOnly:
    """Reuse V6 pose validation, without requiring ByteTrack IDs at stops."""
    def __init__(self, model):
        self.model = model

    def track(self, frame, **kwargs):
        kwargs.pop('persist', None)
        kwargs.pop('tracker', None)
        return self.model.predict(frame, **kwargs)


class Controller:
    def __init__(self, args, model, camera, dog):
        self.args, self.model, self.camera, self.dog = args, model, camera, dog
        self.detector = DetectionOnly(model)
        self.status = 'LISTENING'
        self.worker = None
        self.fault = False
        self.commands = queue.Queue(maxsize=1)
        self.shutdown = threading.Event()
        self.busy = threading.Event()
        self.lock = threading.Lock()
        self.last_frame = -1
        self.deadline = float('inf')
        self.preview = None

    def check(self):
        nav.body_key()
        if self.shutdown.is_set() or time.monotonic() >= self.deadline:
            raise nav.BodyAbort('Task canceled or search timeout')
        item, failed = self.camera.get()
        if failed or item is None or time.monotonic() - item[1] > .8:
            raise nav.BodyAbort('Camera unavailable')

    def head(self, yaw):
        self.check()
        self.dog.head_move([[yaw, 0, 0]], immediately=True, speed=nav.HEAD_SPEED)
        end = time.monotonic() + 5
        while not self.dog.is_head_done():
            self.check()
            if time.monotonic() >= end:
                raise nav.BodyAbort('Head timeout')
            time.sleep(.02)
        nav.current_yaw, nav.current_pitch = yaw, 0.0
        return time.monotonic() + .15

    def observe(self, after, seconds=2.5):
        """Verify spatially consistent strong poses, not transient tracker IDs."""
        end = time.monotonic() + seconds
        votes, previous = 0, None
        attempts = strong = 0
        while time.monotonic() < end:
            self.check()
            item, _ = self.camera.get()
            seq, captured, frame = item
            if seq == self.last_frame or captured < after or time.monotonic()-captured > nav.MAX_FRAME_AGE:
                time.sleep(.02)
                continue
            self.last_frame = seq
            people = nav.detect_people(self.detector, frame)
            self.check()
            attempts += 1
            if len(people) > 1:
                raise nav.BodyAbort('Multiple people; recall ambiguous')
            if time.monotonic()-captured > nav.MAX_FRAME_AGE or len(people) != 1 or not people[0]['body_ok']:
                votes, previous = 0, None
                if people:
                    print(f"POSE HOLD: {people[0]['source']} strong={people[0]['body_ok']}", flush=True)
                continue
            person = people[0]
            x = float(person['position'][0]); width = frame.shape[1]
            error = (x-width*(.5+nav.CENTER_OFFSET_X))/(width/2)
            strong += 1
            votes = votes+1 if previous is not None and abs(error-previous) <= .25 else 1
            previous = error
            if votes >= POSE_VOTES:
                print(f'PERSON VERIFIED: {person["source"]}, error {error:+.2f}, votes {votes}', flush=True)
                return error
        print(f'NO VERIFIED POSE: yaw={nav.current_yaw:+.0f}, frames={attempts}, strong={strong}', flush=True)
        return None

    def recall(self):
        self.deadline = time.monotonic() + SEARCH_SECONDS
        self.status = 'STANDING / CALIBRATING'
        bias = nav.prepare_body()
        voice.current_posture = 'standing'
        voice.last_head_pitch = 0
        self.check()
        def scan():
            self.status = 'HEAD SEARCH'
            for yaw in HEAD_SCAN:
                candidate = self.observe(self.head(yaw))
                if candidate is not None:
                    return candidate
            return None
        candidate = scan()
        search_turns, align_turns, swept = 0, 0, 0.0
        while True:
            self.check()
            if candidate is not None:
                direction = heading_decision(nav.current_yaw, candidate)
                if direction == 0:
                    self.status = 'APPROACHING'
                    print('RECALL: aligned; starting range-guided approach', flush=True)
                    self.deadline = float('inf')
                    return nav.demo_forward(self.camera)
                if align_turns >= MAX_ALIGN_TURNS:
                    raise nav.BodyAbort('Alignment turn limit; no forward movement')
                align_turns += 1
                self.status = 'ALIGNING RIGHT' if direction > 0 else 'ALIGNING LEFT'
            else:
                if search_turns >= MAX_SEARCH_TURNS or swept >= 360:
                    self.head(0)
                    return 'Person not found; no forward movement'
                # No reliable acoustic bearing: choose a left-first sweep.
                direction = -1
                search_turns += 1
                self.status = 'BODY SEARCH LEFT'
            searching = candidate is None
            self.head(0)
            self.check()
            print(self.status, flush=True)
            rotation = nav.turn_body_cycle(direction, bias, self.camera)
            if searching:
                swept += abs(rotation)
            candidate = self.observe(self.head(0))
            if candidate is None and (not searching or search_turns % 3 == 0):
                candidate = scan()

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

    def run_command(self, command):
        self.deadline = float('inf')
        self.status = command
        try:
            self.check()
            if command == 'COME_HERE':
                print('RECALL RESULT:', self.recall(), flush=True)
            elif command in ('SIT','STAND','LIE_DOWN'):
                action, pitch, speed, name = {'SIT':('sit',voice.SIT_PITCH,voice.SIT_SPEED,'sitting'), 'STAND':('stand',voice.STAND_PITCH,voice.STAND_SPEED,'standing'), 'LIE_DOWN':('lie',voice.LIE_PITCH,voice.LIE_SPEED,'lying')}[command]
                self.posture(action,pitch,speed,name)
            elif command in ('SHAKE','WAG_TAIL','BARK'):
                # Existing V7 actions may block until their current action ends.
                voice.execute_command(command)
                self.check()
            elif command in ('TURN_LEFT','TURN_RIGHT'):
                bias=nav.prepare_body()
                direction=1 if command=='TURN_RIGHT' else -1
                angle=0
                for _ in range(10):
                    self.check()
                    if angle>=80: break
                    angle+=abs(nav.turn_body_cycle(direction,bias,self.camera))
            else:
                self.dog.body_stop()
        except Exception as exc:
            print('TASK STOPPED:', exc, '; inspect stance, press R to rearm.', flush=True)
            self.fault = True
            voice.current_posture = 'unknown'
        finally:
            self.dog.body_stop()
            if nav.body_cancel.is_set():
                self.dog.head_stop()
                self.fault = True
            self.status = 'STOPPED - R to rearm' if self.fault else 'LISTENING'
            self.busy.clear()

    def stop(self):
        with self.lock:
            nav.body_cancel.set()
            self.fault=True
            while True:
                try: self.commands.get_nowait()
                except queue.Empty: break
        print('STOP requested', flush=True)

    def dispatch(self, command):
        if command in ('STOP','STAY'):
            self.stop()
            return
        with self.lock:
            if self.busy.is_set() or self.fault or self.shutdown.is_set():
                return
            try: self.commands.put_nowait(command)
            except queue.Full: pass

    def listen(self, recognizer):
        # Reuse V7 audio stream, resampling, grammar and confidence checks.
        while not self.shutdown.is_set():
            try:
                command = voice.listen_for_command(recognizer)
                if command is not None and not self.shutdown.is_set():
                    self.dispatch(command)
            except Exception as exc:
                print('VOICE ERROR:', exc, flush=True)
                self.stop()
                return

    def loop(self):
        while not self.shutdown.is_set():
            item, failed = self.camera.get()
            if failed: raise RuntimeError('Camera failed')
            if item is not None:
                frame=item[2].copy()
                cv.putText(frame,self.status,(10,28),cv.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                cv.putText(frame,'SPACE stop | R rearm | Q quit',(10,55),cv.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
                cv.imshow('PiDog integrated V1 - improved search',frame)
            key=cv.waitKey(1)&255
            if key in (ord('q'),27): break
            if key==32: self.stop()
            if key==ord('r') and not self.busy.is_set():
                with self.lock:
                    self.fault=False
                    nav.body_cancel.clear()
                    self.status='LISTENING'
                print('Rearmed after operator inspection',flush=True)
            if key==ord('g'): self.dispatch('COME_HERE')
            if self.worker is not None and not self.worker.is_alive():
                self.worker.join(); self.worker=None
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
    parser.add_argument('--model',default=str(ROOT/'yolov8n-pose_ncnn_model'))
    parser.add_argument('--stop-cm',type=float,default=45)
    parser.add_argument('--supervised',action='store_true',required=True,help='Confirm clear all-around turning space and stationary single person')
    args=parser.parse_args()
    if not math.isfinite(args.stop_cm) or not 45<=args.stop_cm<=150: parser.error('Use 45–150 cm for this new integration')
    if not callable(getattr(nav,'demo_forward',None)): parser.error('Install the working V6 demo approach file first')
    voice.ENABLE_RGB=False; voice.rgb_available=False
    nav.SUPERVISED_TURNS=True; nav.APPROACH_STOP_CM=args.stop_cm
    nav.IMAGE_SIZE=320; nav.HEAD_SPEED=60
    voice.SetLogLevel(-1)
    voice.mic_device,voice.mic_rate=voice.find_microphone()
    model=YOLO(args.model,task='pose')
    speech=voice.Model(str(voice.MODEL_PATH))
    recognizer=voice.KaldiRecognizer(speech,voice.VOSK_RATE,json.dumps(list(voice.COMMANDS)+['[unk]']))
    recognizer.SetWords(True)
    cap=cv.VideoCapture(nav.CAMERA_DEVICE,cv.CAP_V4L2)
    if not cap.isOpened(): cap.release(); raise RuntimeError('Camera unavailable')
    cap.set(cv.CAP_PROP_FRAME_WIDTH,640); cap.set(cv.CAP_PROP_FRAME_HEIGHT,480); cap.set(cv.CAP_PROP_BUFFERSIZE,1)
    camera=nav.LatestCamera(cap)
    dog=None; ctl=None
    try:
        dog=Pidog(); nav.my_dog=voice.my_dog=dog
        dog.body_stop()
        print('Supervised demo: clear ALL sides; person remains stationary. Range does not identify a person.')
        input('Inspect stance and area, then press Enter: ')
        ctl=Controller(args,model,camera,dog)
        threading.Thread(target=ctl.listen,args=(recognizer,),daemon=True).start()
        print('Improved search: left-first, ID-independent pose verification. Say Come here. G tests recall without voice. SPACE stop; R rearm; Q quit.',flush=True)
        ctl.loop()
    finally:
        if ctl is not None:
            ctl.shutdown.set(); ctl.stop()
            if ctl.worker is not None: ctl.worker.join()
        camera.close(); cv.destroyAllWindows()
        if dog is not None:
            dog.body_stop(); dog.close()


if __name__=='__main__':
    main()
