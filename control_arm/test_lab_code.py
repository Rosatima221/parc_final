import unittest
from lab_code import joint_command
from lab_sessions import LabSessions, SessionError


class CodeTests(unittest.TestCase):
    def test_literals_and_comments(self):
        self.assertEqual(joint_command('# in degrees\nmove_joint("shoulder_pan", 15)'), ('shoulder_pan', 15))
        self.assertEqual(joint_command('move_joint("wrist_flex", -15.5)'), ('wrist_flex', -15.5))

    def test_unsupported_code_rejected_without_execution(self):
        for code in ('import os', 'while True: pass', 'move_joint("gripper", True)',
                     'move_joint("gripper", 10+5)', '__import__("os").system("echo unsafe")',
                     'move_joint("gripper", float("inf"))', 'move_joint(*["gripper", 15])',
                     'move_joint("gripper", 15); move_joint("gripper", 20)',
                     'x=1', '', 'move_joint("gripper", angle=10)', 'x'*2001):
            with self.subTest(code=code), self.assertRaises(SessionError):
                joint_command(code)

    def test_code_uses_existing_owner_and_motion_path(self):
        class Motion:
            armed = True
            def status(self): return {}
            def move(self, *args): self.command = args
        sessions = LabSessions()
        sessions.motion = Motion()
        admin = {'id': 'a', 'role': 'admin'}
        owner = {'id': 'u', 'name': 'Learner', 'role': 'learner'}
        sid = sessions.assign(admin, owner, 5)['session']['id']
        command = {'code': 'move_joint("shoulder_pan", 15)'}
        with self.assertRaises(SessionError):
            sessions.update(owner, sid, 'code', command)
        sessions.update(owner, sid, 'heartbeat')
        with self.assertRaises(SessionError):
            sessions.update(admin, sid, 'code', command)
        sessions.update(owner, sid, 'code', command)
        self.assertEqual(sessions.motion.command, ('shoulder_pan', None, 15))


if __name__ == '__main__':
    unittest.main()
