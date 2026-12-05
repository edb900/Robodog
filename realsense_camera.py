"""Optional aligned RealSense capture and torso depth for the newtest programs.
Depth is forward Z in meters. No motors, inference, or fallback distance guesses.
ColorDepthFrame metadata survives .copy(); do not resize/flip before sampling.
"""
import math
import threading
import time
import numpy as np


class ColorDepthFrame(np.ndarray):
    def __new__(cls, color, depth, scale, captured):
        obj = np.asarray(color).copy().view(cls)
        obj.depth_image = np.asarray(depth).copy()
        obj.depth_scale = float(scale)
        obj.captured = captured
        return obj

    def __array_finalize__(self, parent):
        if parent is not None:
            for name in ('depth_image', 'depth_scale', 'captured'):
                setattr(self, name, getattr(parent, name, None))


class RealSenseCapture:
    """VideoCapture-compatible adapter; one capture thread owns read/release."""
    def __init__(self):
        import pyrealsense2 as rs
        self.pipeline = rs.pipeline()
        self.opened = False
        config = rs.config()
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        try:
            profile = self.pipeline.start(config)
            self.opened = True
            self.scale = profile.get_device().first_depth_sensor().get_depth_scale()
            self.align = rs.align(rs.stream.color)
        except Exception:
            self.release()
            raise

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        # Streams are configured at startup, not through OpenCV properties.
        return False

    def read(self):
        if not self.opened:
            return False, None
        captured = time.monotonic()
        frames = self.align.process(self.pipeline.wait_for_frames(timeout_ms=1000))
        depth, color = frames.get_depth_frame(), frames.get_color_frame()
        if not depth or not color:
            return False, None
        return True, ColorDepthFrame(np.asanyarray(color.get_data()),
                                    np.asanyarray(depth.get_data()), self.scale, captured)

    def release(self):
        if self.opened:
            self.opened = False
            self.pipeline.stop()


def open_capture(device="/dev/video6", realsense=False):
    if realsense:
        return RealSenseCapture()
    import cv2
    import sys
    backend = cv2.CAP_V4L2 if sys.platform.startswith('linux') else cv2.CAP_ANY
    return cv2.VideoCapture(device, backend)


def torso_depth(frame, points, confidence, threshold=.5):
    result = {'torso_center': None, 'torso_depth_m': None,
              'depth_captured': getattr(frame, 'captured', None)}
    if points is None or confidence is None or len(points) < 13 or len(confidence) < 13:
        return result
    h, w = frame.shape[:2]
    torso = np.asarray(points)[[5, 6, 12, 11], :2]
    scores = np.asarray(confidence)[[5, 6, 12, 11]]
    if (not np.isfinite(torso).all() or not np.isfinite(scores).all() or
            np.any(scores < threshold) or np.any(torso[:,0] <= 0) or
            np.any(torso[:,0] >= w) or np.any(torso[:,1] <= 0) or np.any(torso[:,1] >= h)):
        return result
    area = abs(np.dot(torso[:,0], np.roll(torso[:,1],1)) -
               np.dot(torso[:,1], np.roll(torso[:,0],1)))/2
    if area < 16:
        return result
    center = np.mean(torso, axis=0)
    result['torso_center'] = tuple(map(float, center))
    depth = getattr(frame, 'depth_image', None)
    scale = getattr(frame, 'depth_scale', None)
    if depth is None or depth.shape != (h,w) or scale is None or not math.isfinite(scale) or scale <= 0:
        return result
    x,y = (int(round(v)) for v in center)
    if not (0 <= x < w and 0 <= y < h):
        return result
    patch = depth[max(0,y-3):min(h,y+4), max(0,x-3):min(w,x+4)]
    valid = patch[np.isfinite(patch) & (patch > 0)]
    if valid.size >= max(1, math.ceil(patch.size/2)):
        result['torso_depth_m'] = float(np.median(valid))*scale
    return result


def draw_depth(frame, people):
    """Draw only metric measurements; no distance guessed from person size."""
    import cv2
    if people and not any(p.get('torso_center') is not None for p in people):
        cv2.putText(frame, 'Person depth: unavailable (shoulders/hips needed)',
                    (10, frame.shape[0]-40), cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),2)
    for person in people:
        center = person.get('torso_center')
        if center is None:
            continue
        x,y = (int(round(v)) for v in center)
        depth = person.get('torso_depth_m')
        text = 'Person depth: unavailable' if depth is None else f'Person depth: {depth:.2f} m / {depth*100:.0f} cm'
        cv2.drawMarker(frame, (x,y), (255,255,0), cv2.MARKER_CROSS, 16, 2)
        anchor = (max(5,min(x+10,frame.shape[1]-280)), max(20,min(y,frame.shape[0]-20)))
        cv2.putText(frame,text,anchor,cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),3)
        cv2.putText(frame,text,anchor,cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)


class TargetDepthGate:
    """Atomic fresh single-person depth snapshot; only gates forward movement."""
    def __init__(self):
        self.enabled = False
        self.lock = threading.Lock()
        self.sample = (None, None)

    def update(self, people):
        person = people[0] if len(people) == 1 and people[0].get('body_ok', True) else {}
        with self.lock:
            self.sample = (person.get('torso_depth_m'), person.get('depth_captured'))

    def check(self, stop_cm, now=None):
        if not self.enabled:
            return None
        with self.lock:
            depth, captured = self.sample
        now = time.monotonic() if now is None else now
        if (depth is None or captured is None or not math.isfinite(depth) or depth <= 0
                or not 0 <= now-captured <= .8):
            raise ValueError('RealSense: torso depth missing/stale or multiple people; forward stopped')
        if depth*100 <= stop_cm:
            raise ValueError(f'RealSense: torso stop distance reached ({depth*100:.0f} cm)')
        return depth
