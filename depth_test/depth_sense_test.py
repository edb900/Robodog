#!/usr/bin/env python3
"""RealSense person/leg distance preview. No PiDog imports or motor commands."""
import argparse
import time
import cv2
import numpy as np
from ultralytics import YOLO
from realsense_camera import open_capture, leg_pose, leg_depth, draw_depth, closest_object, draw_closest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='yolo11n-pose.pt')
    parser.add_argument('--imgsz', type=int, default=416)
    parser.add_argument('--max-depth', type=float, default=4.0,
                        help='Depth visualization range in meters (does not limit measurements)')
    args = parser.parse_args()
    if not np.isfinite(args.max_depth) or args.max_depth <= 0:
        parser.error('--max-depth must be positive and finite')
    model = YOLO(args.model, task='pose')
    cap = open_capture(realsense=True)
    last_print = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('RealSense frame unavailable')
            prediction = model.predict(frame, classes=[0], imgsz=args.imgsz,
                                       conf=.4, device='cpu', verbose=False)[0]
            people = []
            display = np.asarray(frame).copy()
            if (prediction.boxes is not None and prediction.keypoints is not None
                    and prediction.keypoints.conf is not None):
                xy = prediction.keypoints.xy.cpu().numpy()
                scores = prediction.keypoints.conf.cpu().numpy()
                boxes = prediction.boxes.xyxy.cpu().numpy()
                for box, points, confidence in zip(boxes, xy, scores):
                    position, source, strong, _ = leg_pose(points, confidence, box)
                    measurement = leg_depth(frame, points, confidence)
                    strong = (strong or source == "SHIN") and measurement["torso_depth_m"] is not None
                    people.append(measurement)
                    x1,y1,x2,y2 = map(int,box)
                    cv2.rectangle(display,(x1,y1),(x2,y2),(0,255,0),2)
                    cv2.putText(display, f'{source} | {"POSE OK" if strong else "WEAK POSE"}',
                                (max(5,x1),max(60,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,0),1)
                    for a,b in ((13,15),(14,16)):
                        if confidence[a] >= .35 and confidence[b] >= .35:
                            cv2.line(display,tuple(points[a].astype(int)),tuple(points[b].astype(int)),(0,255,255),2)
            closest = closest_object(frame)
            draw_closest(display, measurement=closest)
            draw_depth(display, people)
            h,w = display.shape[:2]
            cv2.drawMarker(display,(w//2,h//2),(255,255,255),cv2.MARKER_CROSS,20,1)
            age = time.monotonic()-frame.captured
            status = f'People: {len(people)} | frame age {age:.2f}s | Q quit'
            if not people:
                status = 'No person detected | Q quit'
            elif len(people)>1:
                status = 'Multiple people: no unique follow target | Q quit'
            cv2.putText(display,status,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
            if age > .8:
                cv2.putText(display,'STALE for motion control (>0.8s)',(10,46),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),2)
            meters = frame.depth_image.astype(np.float32)*frame.depth_scale
            scaled = np.clip(meters/args.max_depth*255,0,255).astype(np.uint8)
            depth_view = cv2.applyColorMap(scaled,cv2.COLORMAP_TURBO)
            depth_view[frame.depth_image == 0] = 0
            draw_closest(depth_view, measurement=closest)
            draw_depth(depth_view,people)
            cv2.putText(depth_view,'Aligned depth | black = no depth',(10,25),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
            cv2.imshow('Leg distance test - color / depth',np.hstack((display,depth_view)))
            now = time.monotonic()
            if now-last_print >= 1:
                c = closest['cm']
                print('Closest object: ' + (f'{c:.0f} cm' if c is not None else f'no reading (valid {closest["valid_frac"]*100:.0f}%)'), flush=True)
                if not people:
                    print('No person detected',flush=True)
                for i,person in enumerate(people,1):
                    d=person['torso_depth_m']
                    value='unavailable (visible shin and valid depth required)' if d is None else f'{d:.2f} m / {d*100:.0f} cm'
                    print(f'Person {i}: leg depth {value}; age {age:.2f}s',flush=True)
                last_print=now
            if cv2.waitKey(1)&255 in (ord('q'),27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
