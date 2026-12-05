#!/usr/bin/env python3
"""Stationary pose measurements. No PiDog initialization or motor commands."""
import argparse
import csv
import math
import statistics
import time
from pathlib import Path
from realsense_camera import open_capture, leg_depth as torso_depth
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
PAIRS = {'knees': (13,14), 'ankles': (15,16), 'left_shin': (13,15), 'right_shin': (14,16)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', default=str(ROOT/'yolov8n-pose_ncnn_model'))
    p.add_argument('--camera', type=lambda value: int(value) if value.isdecimal() else value,
                   default='/dev/video6', help='Regular video path or index; ignored with --realsense')
    p.add_argument('--output', default='camera_proximity.csv')
    p.add_argument("--realsense", action="store_true")
    args = p.parse_args()
    model = YOLO(args.model, task='pose')
    cap = open_capture(args.camera, args.realsense)
    if not cap.isOpened():
        cap.release(); raise RuntimeError('Camera unavailable')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    try:
        with open(args.output,'w',newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['distance_cm','trial','frame','width','height',*PAIRS,'box_width','box_height','realsense_leg_depth_m'])
            print('Keep head neutral, robot stationary and camera in recall position. No motors are controlled.')
            for distance in (50, 150, 250):
                for trial in (1,2):
                    input(f'Stand {distance} cm from robot, trial {trial} (normal stance, then slightly different stance). Press Enter: ')
                    data = {k:[] for k in PAIRS}
                    accepted=0
                    for index in range(30):
                        ok, frame = cap.read()
                        if not ok: continue
                        h,w=frame.shape[:2]
                        r=model.predict(frame,classes=[0],imgsz=320,conf=.4,device='cpu',verbose=False)[0]
                        if r.boxes is None or len(r.boxes)!=1 or r.keypoints is None or r.keypoints.conf is None: continue
                        xy=r.keypoints.xy.cpu().numpy()[0]; conf=r.keypoints.conf.cpu().numpy()[0]
                        def valid(j):
                            x,y=xy[j]; return conf[j]>=.5 and 3<x<w-3 and 3<y<h-3
                        values=[]
                        for name,(a,b) in PAIRS.items():
                            v=math.dist(xy[a],xy[b]) if valid(a) and valid(b) else None
                            if v is not None and v>0: data[name].append(v)
                            values.append('' if v is None else round(v,2))
                        x1,y1,x2,y2=map(float,r.boxes.xyxy[0])
                        measured = torso_depth(frame, xy, conf)["torso_depth_m"]
                        writer.writerow([distance,trial,index,w,h,*values,round(x2-x1,2),round(y2-y1,2),
                                         "" if measured is None else round(measured,4)])
                        accepted+=1
                    f.flush()
                    print(f'{distance} cm trial {trial}: {accepted}/30 single-person frames')
                    for k,vals in data.items():
                        print(f'  {k}: {len(vals)} valid; median {statistics.median(vals):.1f} px; range {min(vals):.1f}–{max(vals):.1f}' if vals else f'  {k}: unavailable')
            print('Saved',Path(args.output).resolve())
    finally:
        cap.release()

if __name__=='__main__': main()
