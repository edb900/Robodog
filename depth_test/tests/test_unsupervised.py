"""Exercise the real controller without importing or moving robot hardware."""
import ast
import queue
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import Mock

SOURCE = Path(__file__).resolve().parents[1] / 'robodog_main_v1.py'

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tree=ast.parse(SOURCE.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Controller')
        class Abort(Exception): pass
        self.abort=Abort
        self.nav=types.SimpleNamespace(BodyAbort=Abort,body_cancel=threading.Event())
        self.voice=types.SimpleNamespace(current_posture='standing')
        env=dict(queue=queue,threading=threading,time=time,nav=self.nav,voice=self.voice,
                 DetectionOnly=lambda model:None,STATIONARY_OBSERVE_SECONDS=2.5)
        exec(compile(ast.Module(body=[cls],type_ignores=[]),str(SOURCE),'exec'),env)
        self.dog=types.SimpleNamespace(body_stop=Mock(),head_stop=Mock(),
                                      is_legs_done=Mock(return_value=True),
                                      is_head_done=Mock(return_value=True),do_action=Mock())
        self.c=env['Controller'](types.SimpleNamespace(unsupervised=True),None,None,self.dog)
        self.c.check=Mock()
        self.c.manual_walk=Mock(side_effect=Abort('depth missing'))
        self.c.busy.set()

    def test_fault_stops_returns_to_listening_and_does_not_retry(self):
        self.c.commands.put('MOVE_FORWARD')
        self.c.run_command('MOVE_FORWARD')
        self.assertFalse(self.c.fault)
        self.assertEqual(self.c.status,'LISTENING')
        self.assertEqual(self.c.last_fault,'depth missing')
        self.assertTrue(self.c.commands.empty())
        self.c.manual_walk.assert_called_once_with('forward')
        self.dog.body_stop.assert_called_once()
        self.dog.head_stop.assert_called_once()
        self.dog.do_action.assert_not_called()

    def test_supervised_fault_remains_latched(self):
        self.c.args.unsupervised=False
        self.c.run_command('MOVE_FORWARD')
        self.assertTrue(self.c.fault)
        self.assertFalse(self.c.recovery_pending)

    def test_waits_for_idle_servos(self):
        self.dog.is_legs_done.return_value=False
        self.c.run_command('MOVE_FORWARD')
        self.assertTrue(self.c.fault)
        self.assertTrue(self.c.recovery_pending)
        self.dog.is_legs_done.return_value=True
        self.c.try_auto_recover()
        self.assertFalse(self.c.fault)
        self.dog.do_action.assert_not_called()

    def test_busy_servo_timeout_remains_latched(self):
        self.dog.is_legs_done.return_value=False
        self.c.run_command('MOVE_FORWARD')
        self.c.recovery_deadline=0
        self.c.try_auto_recover()
        self.assertTrue(self.c.fault)
        self.assertFalse(self.c.recovery_pending)

    def test_failed_stop_does_not_auto_rearm(self):
        self.dog.body_stop.side_effect=RuntimeError('motor link failed')
        self.c.run_command('MOVE_FORWARD')
        self.assertTrue(self.c.fault)
        self.assertFalse(self.c.recovery_pending)

    def test_shutdown_does_not_auto_rearm(self):
        self.c.shutdown.set()
        self.c.run_command('MOVE_FORWARD')
        self.assertTrue(self.c.fault)
        self.assertFalse(self.c.recovery_pending)

    def test_operator_stop_stays_stopped(self):
        self.c.stop(intentional=True)
        self.c.manual_walk.side_effect=self.abort('Operator stop')
        self.c.run_command('MOVE_FORWARD')
        self.assertTrue(self.c.fault)
        self.assertTrue(self.c.intentional_stop)
        self.c.resume()
        self.assertFalse(self.c.fault)
        self.assertEqual(self.c.status,'LISTENING')

    def test_inflight_speech_dropped_fresh_command_accepted(self):
        epoch=self.c.command_epoch
        self.c.run_command('MOVE_FORWARD')
        self.c.dispatch('MOVE_FORWARD',expected_epoch=epoch)
        self.assertTrue(self.c.commands.empty())
        self.c.dispatch('SIT',expected_epoch=self.c.command_epoch)
        self.assertEqual(self.c.commands.get_nowait(),'SIT')

    def test_servo_status_error_keeps_fault(self):
        self.dog.is_legs_done.side_effect=RuntimeError('unavailable')
        self.c.run_command('MOVE_FORWARD')
        self.assertTrue(self.c.fault)
        self.assertFalse(self.c.recovery_pending)

if __name__=='__main__': unittest.main()
