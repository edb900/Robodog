"""Hardware-free tests; run from newtest: python -m unittest discover -s tests -v"""
import ast
import sys
import types
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import realsense_camera as rs


def frame(depth=1500):
    return rs.ColorDepthFrame(np.zeros((480,640,3),np.uint8),
                             np.full((480,640),depth,np.uint16),.001,10.)


def pose():
    xy=np.zeros((17,2)); conf=np.ones(17)
    xy[[5,6,12,11]]=[[100,100],[200,100],[190,300],[110,300]]
    return xy,conf


class DepthTests(unittest.TestCase):
    def test_matching_depth_survives_copy(self):
        original=frame(); copy=original.copy()
        newer=frame(2000)
        self.assertEqual(rs.torso_depth(copy,*pose())['torso_depth_m'],1.5)
        self.assertEqual(rs.torso_depth(newer,*pose())['torso_depth_m'],2)
        self.assertEqual(copy.captured,10)

    def test_outlier_does_not_bias_median(self):
        f=frame(); f.depth_image[200,150]=60000
        self.assertEqual(rs.torso_depth(f,*pose())['torso_depth_m'],1.5)

    def test_invalid_or_sparse_depth(self):
        for n in [0,1,24]:
            f=frame(0); f.depth_image[197:204,147:154].flat[:n]=1500
            self.assertIsNone(rs.torso_depth(f,*pose())['torso_depth_m'])

    def test_missing_joints_and_bad_confidence(self):
        xy,conf=pose(); conf[5]=.1
        self.assertIsNone(rs.torso_depth(frame(),xy,conf)['torso_depth_m'])
        conf[5]=float('nan')
        self.assertIsNone(rs.torso_depth(frame(),xy,conf)['torso_depth_m'])
        self.assertIsNone(rs.torso_depth(frame(),None,None)['torso_depth_m'])

    def test_regular_camera_has_no_metric_guess(self):
        self.assertIsNone(rs.torso_depth(np.zeros((480,640,3)),*pose())['torso_depth_m'])

    def test_gate_invalid_stale_near_multiple(self):
        gate=rs.TargetDepthGate(); gate.enabled=True
        person=dict(torso_depth_m=1.5,depth_captured=10,body_ok=True)
        gate.update([person]); self.assertEqual(gate.check(60,now=10.2),1.5)
        with self.assertRaises(ValueError): gate.check(60,now=11)
        with self.assertRaises(ValueError): gate.check(150,now=10.2)
        gate.update([person,person])
        with self.assertRaises(ValueError): gate.check(60,now=10.2)
        gate.update([])
        with self.assertRaises(ValueError): gate.check(60,now=10.2)
        gate.enabled=False; self.assertIsNone(gate.check(60,now=10.2))

    def test_detector_passes_matching_frame_depth_to_gate(self):
        # Execute the actual detector function without importing robot hardware.
        source=Path(__file__).resolve().parents[1]/'body_alignment_v6.py'
        function=next(n for n in ast.parse(source.read_text()).body
                      if isinstance(n,ast.FunctionDef) and n.name=='detect_people')
        gate=rs.TargetDepthGate(); gate.enabled=True
        env=dict(torso_depth=rs.torso_depth,USE_REALSENSE=True,target_depth_gate=gate,
                 TRACKER='bytetrack.yaml',MIN_CONFIDENCE=.5,IMAGE_SIZE=320,
                 leg_pose=lambda *a:(np.array([150,200]),'TORSO',True,4),
                 validated_pose=lambda *a:(np.array([150,200]),'TORSO',True,4))
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),env)
        class Tensor:
            def __init__(self,a): self.a=np.asarray(a)
            def cpu(self): return self
            def numpy(self): return self.a
        xy,conf=pose()
        box=types.SimpleNamespace(xyxy=np.array([[80,80,220,400]]),id=[7],conf=[.9])
        result=types.SimpleNamespace(boxes=[box],keypoints=types.SimpleNamespace(xy=Tensor([xy]),conf=Tensor([conf])))
        model=types.SimpleNamespace(track=lambda *a,**kw:[result])
        people=env['detect_people'](model,frame())
        self.assertEqual(people[0]['id'],7)
        self.assertEqual(people[0]['torso_depth_m'],1.5)
        self.assertEqual(gate.check(60,now=10.1),1.5)
        model.track=lambda *a,**kw:[]
        env['detect_people'](model,frame())
        with self.assertRaises(ValueError): gate.check(60,now=10.1)

    def test_forward_cycle_refuses_bad_depth_and_stops_on_loss(self):
        import time
        source=Path(__file__).resolve().parents[1]/'body_alignment_v6.py'
        function=next(n for n in ast.parse(source.read_text()).body
                      if isinstance(n,ast.FunctionDef) and n.name=='forward_cycle')
        class Abort(Exception): pass
        class Hold(Abort): pass
        gate=rs.TargetDepthGate(); gate.enabled=True
        calls=[]
        def action(*a,**kw):
            calls.append('forward')
            gate.update([])  # Depth lost as soon as gait starts.
        dog=types.SimpleNamespace(is_legs_done=lambda:True,is_head_done=lambda:True,
                                  do_action=action,body_stop=lambda:calls.append('stop'))
        now=time.monotonic()
        env=dict(time=time,my_dog=dog,body_key=lambda:None,
                 forward_target_ok=True,forward_seen=now,target_depth_gate=gate,
                 approach_clearance=types.SimpleNamespace(poll=lambda:True,status='clear'),
                 APPROACH_STOP_CM=60,current_yaw=0,current_pitch=0,
                 BodyAbort=Abort,ClearanceHold=Hold,body_cancel=threading.Event(),
                 BODY_TURN_SPEED=35,BODY_WALK_SPEED=35,BODY_TURN_TIMEOUT=4)
        exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),'exec'),env)
        camera=types.SimpleNamespace(get=lambda:((1,time.monotonic(),None),False))
        with self.assertRaises(Hold): env['forward_cycle'](camera)
        self.assertEqual(calls,[])
        gate.update([dict(torso_depth_m=2,depth_captured=time.monotonic(),body_ok=True)])
        with self.assertRaises(Abort): env['forward_cycle'](camera)
        self.assertEqual(calls,['forward','stop'])

    def test_adapter_aligns_and_releases(self):
        events=[]
        class F:
            def __init__(self,data): self.data=data
            def get_data(self): return self.data
        aligned=types.SimpleNamespace(get_depth_frame=lambda:F(np.full((480,640),1234,np.uint16)),
                                      get_color_frame=lambda:F(np.zeros((480,640,3),np.uint8)))
        class Pipe:
            def start(self,c):
                return types.SimpleNamespace(get_device=lambda:types.SimpleNamespace(
                    first_depth_sensor=lambda:types.SimpleNamespace(get_depth_scale=lambda:.001)))
            def wait_for_frames(self,timeout_ms): events.append('read'); return 'raw'
            def stop(self): events.append('stop')
        def align_process(f):
            self.assertEqual(f,'raw'); events.append('align'); return aligned
        sdk=types.SimpleNamespace(pipeline=Pipe,config=lambda:types.SimpleNamespace(enable_stream=lambda *a:None),
                                  stream=types.SimpleNamespace(depth=1,color=2),format=types.SimpleNamespace(z16=1,bgr8=2),
                                  align=lambda stream:types.SimpleNamespace(process=align_process))
        with patch.dict(sys.modules,pyrealsense2=sdk):
            camera=rs.RealSenseCapture(); ok,f=camera.read()
            self.assertTrue(ok); self.assertIsInstance(f,rs.ColorDepthFrame)
            self.assertEqual(rs.torso_depth(f,*pose())['torso_depth_m'],1.234)
            camera.release(); camera.release()
        self.assertEqual(events,['read','align','stop'])

if __name__=='__main__': unittest.main()
