"""Supervised incremental motion using strict servo feedback, never guessed poses."""
import sys
import threading
import time
import math
from contextlib import contextmanager
from pathlib import Path
from lab_sessions import SessionError

# The safe zone lives with the platform, in learning_dashboards/scripts/robot (docs/safe-zone.md there).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'learning_dashboards' / 'scripts' / 'robot'))
try:
    import safe_zone
except ImportError:
    safe_zone = None  # Arming refuses without it.

UNITS_PER_DEGREE = 4095 / 360
STEP_RUN_AHEAD = round(6 * UNITS_PER_DEGREE)  # a step may build on the last target up to this far from the joint
JOINT_LIMITS = {
    'shoulder_pan': (-90, 90), 'shoulder_lift': (-30, 0),
    'elbow_flex': (-20, 50), 'wrist_flex': (-60, 20),
    'wrist_roll': (-90, 90), 'gripper': (0, 60),
}


# Bringing the arm from its folded rest pose to a start pose inside the approved ranges, so staff don't need the
# Play page. One stage at a time, in the order checked against the SO-101 model from rest poses with the elbow
# folded past 88 degrees: lift the wrist away from the shoulder, unfold the elbow, raise the shoulder, then swing the
# base, roll the wrist and open the gripper. Unfolding the elbow first swung the gripper into the upper arm.
# The start pose: upper arm up, forearm forward, inside the approved ranges. The all-zero Play pose only leans the
# upper arm about 65 degrees and meets the forearm at about 70 degrees (SO-101 model, 2026-11-26). Shoulder -30 is
# the approved limit, which gives the upper arm about 80 degrees. Elbow 13 tilts the forearm about 13 degrees up
# (elbow 26 keeps it level). Lift and elbow move together. Under gravity the servos (default gains P=16, I=0, D=32,
# as LeRobot sets for the SO-101 follower) settle about 5 degrees short: shoulder -25, elbow 18, wrist +1 (2026-11-26).
# The wrist target is -3 so it settles inside its approved range (-30..0) instead of just above it.
START_POSE = {'shoulder_pan': 0, 'shoulder_lift': -7, 'elbow_flex': 4, 'wrist_flex': -3, 'wrist_roll': 0, 'gripper': 0}
# From the folded rest: lift the wrist, then raise the shoulder and unfold the elbow together, then the rest.
# Unfolding the elbow first stretches the arm out backwards: on 2026-11-24 it reached the wall behind the arm
# (about 6.6 cm behind the base centre in the model). Together, the arm never reaches further back than it does
# at rest (4.6 cm) and stays at least 11 cm above the table. An arm that is already unfolded with the shoulder
# still folded back (pointing up) raises the shoulder first, which moves it away from the wall at once.
START_STAGES = (('wrist_flex',), ('shoulder_lift', 'elbow_flex'), ('shoulder_pan', 'wrist_roll', 'gripper'))
UNFOLDED_STAGES = (('wrist_flex',), ('shoulder_lift',), ('elbow_flex',), ('shoulder_pan', 'wrist_roll', 'gripper'))
# No part of the arm may go further back than this on the way to the start pose (metres, model frame, x forward),
# unless it is already further back, in which case it may only come forward.
REAR_LIMIT = -0.05
FOLDED_REST = {'shoulder_lift': (-125, -80), 'elbow_flex': (88, 115), 'wrist_flex': (40, 100)}  # degrees
# The folded rest pose read on the real arm with the torque off, 2026-11-27: pan -4.7, lift -110.3, elbow 96.6,
# wrist 78.0, roll 0, gripper 0.4. Home is that pose, with pan, roll and gripper at 0. The route is the start route
# backwards: pan, roll and gripper first, then shoulder and elbow together, then the wrist.
HOME_POSE = {'shoulder_pan': 0, 'shoulder_lift': -110, 'elbow_flex': 97, 'wrist_flex': 78, 'wrist_roll': 0, 'gripper': 0}
# A joint driven to the end of its slider range can read a few degrees beyond it (the shoulder read 1.8 degrees past 0
# on 2026-11-27, with gravity pulling the arm forward). That is still a normal pose to send home from.
HOME_MARGIN = 6  # degrees
# The same applies to the sliders: a joint at its end stop reads a degree or two past it, and that must not lock the
# arm. Within this margin a reading counts as the end of the range, for the range and safe-zone checks.
RANGE_MARGIN = 6  # degrees
RANGE_MARGIN_UNITS = round(RANGE_MARGIN * UNITS_PER_DEGREE)
HOME_STAGES = (('shoulder_pan', 'wrist_roll', 'gripper'), ('shoulder_lift', 'elbow_flex'), ('wrist_flex',))
ON_TARGET = 4  # degrees from a start angle that count as that stage being done
START_STEP_DEGREES = 3
START_SPEED, START_ACC = 250, 10
MOVE_SPEED, MOVE_ACC = 200, 10  # slider and step moves
ARRIVED_WITHIN = round(3 * UNITS_PER_DEGREE)
ARRIVE_SECONDS = 8  # a step that hasn't been reached by then means the arm is blocked
# The servos push in proportion to how far they are from their target, so a joint lifting a load settles a few
# degrees short of a 3-degree step and never arrives (the elbow stopped 4 degrees short from the folded pose on
# 2026-11-20 and 2026-11-24). Inside a stage, the next waypoint goes out once every joint is within LEAD of this
# one, so the target keeps leading the arm by at most LEAD plus one step. A stage's last waypoint must be reached
# within 6 degrees: the servos hold a loaded joint about 5 degrees short and don't close the gap. A joint that falls further behind than LEAD still stops the move.
LEAD = round(9 * UNITS_PER_DEGREE)
STAGE_END_WITHIN = round(6 * UNITS_PER_DEGREE)  # gravity leaves a loaded joint about 5 degrees short at the end

# Servo health, read only (addresses from the bundled sms_sts SDK memory table). The SO-101 follower uses the
# 7.4 V STS3215 on the 5 V supply from its parts list (5.3 V at rest here). The servos are set to drop their
# torque below 4.0 V, or after 2 s above 80 % load, so a stalled joint reports its load, voltage and flags.
VOLTAGE, TEMPERATURE, STATUS, LOAD, CURRENT = 62, 63, 65, 60, 69
LOW_VOLTAGE = 4.5  # close to the 4.0 V cut-off
HEALTH_SECONDS = 2
ERROR_FLAGS = {0: 'voltage', 1: 'angle sensor', 2: 'temperature', 3: 'current', 5: 'overload'}


def on_start_route(pose):
    """True when the arm is folded at rest, or part of the way along the start route, so the rest of it is checked."""
    def near(name):
        return abs(pose[name] - START_POSE[name]) <= ON_TARGET

    def folded(name):
        low, high = FOLDED_REST[name]
        return low <= pose[name] <= high

    def between(name):
        low, high = FOLDED_REST[name]
        return min(low, START_POSE[name]) - ON_TARGET <= pose[name] <= max(high, START_POSE[name]) + ON_TARGET

    return ((folded('shoulder_lift') and folded('elbow_flex') and between('wrist_flex'))
            or (near('wrist_flex') and between('shoulder_lift') and between('elbow_flex')))


class ServoGate:
    """Also blocks legacy/background SDK writers during managed sessions."""
    READS = {'ReadPos', 'ReadSpeed', 'ReadMoving', 'ReadPosSpeed', 'read1ByteTxRx',
             'read2ByteTxRx', 'read4ByteTxRx', 'ping', 'getTxRxResult', 'getRxPacketError'}

    def __init__(self, sdk, sessions):
        self.sdk, self.sessions = sdk, sessions

    def __getattr__(self, name):
        value = getattr(self.sdk, name)
        if name in self.READS:
            return value
        if not callable(value):
            if self.sessions.lease or (self.sessions.motion and self.sessions.motion.managed):
                raise SessionError('Local servo access is locked by the live lab', 423)
            return value
        def guarded(*args, **kwargs):
            # Legacy callers may already hold the serial lock. Never wait here:
            # remote operations take the session lock before the serial lock.
            if not self.sessions.lock.acquire(blocking=False):
                raise SessionError('Robot control is busy', 423)
            try:
                motion = self.sessions.motion
                if (self.sessions.lease or (motion and motion.managed)) and not (motion and motion.permitted()):
                    raise SessionError('Local movement is locked by the live lab', 423)
                return value(*args, **kwargs)
            finally:
                self.sessions.lock.release()
        return guarded


class LabMotion:
    def __init__(self, robot, joint_ids, inversions, busy, clock, camera_ready=lambda: True, zone=safe_zone):
        self.robot, self.joint_ids, self.inversions = robot, joint_ids, inversions
        self.busy, self.clock = busy, clock
        self.camera_ready = camera_ready
        self.zone = zone
        self.managed = False
        self.armed = False
        self.fault = None
        self.bounds = {}
        self.positions = {}
        self.targets = {}
        self.last_move = float('-inf')
        self.local = threading.local()
        self.lock = threading.RLock()       # LabSessions replaces this with its own lock
        self.connect_robot = None           # () -> (ok, message), set by the controller
        self.abort = threading.Event()
        self.starting = False
        self.motors_enabled = False
        self.start_state = {'running': False, 'done': False, 'step': 0, 'steps': 0}
        self.release_after = False  # a home move at the end of a session, which lets go of the torque at rest
        self.route = ('start pose', 'Move to start pose')  # what the running or last route is called in messages
        self.start_fault = None  # a stopped start pose whose hold worked, which doesn't block local control
        self.health, self.health_at = {}, float('-inf')

    def permitted(self):
        return getattr(self.local, 'allowed', False)

    @contextmanager
    def permission(self):
        old = self.permitted()
        self.local.allowed = True
        try:
            yield
        finally:
            self.local.allowed = old

    @staticmethod
    def checked(result, name, position=False):
        if not isinstance(result, tuple) or len(result) != 3:
            raise SessionError('Invalid servo feedback: ' + name, 503)
        value, comm, error = result
        if comm != 0 or error != 0 or type(value) is not int or (position and not 0 <= value <= 4095):
            raise SessionError('Failed servo feedback: ' + name, 503)
        return value

    @staticmethod
    def degrees(raw):
        # The Play convention: raw 2048 is 0°, whatever the direction setting.
        return (raw - 2048) / UNITS_PER_DEGREE

    @staticmethod
    def within_range(degrees):
        """Readings a few degrees past a joint's range count as its end stop, so the arm can still move from there."""
        fixed = dict(degrees)
        for name, (low, high) in JOINT_LIMITS.items():
            if name in fixed and (low - RANGE_MARGIN <= fixed[name] < low or high < fixed[name] <= high + RANGE_MARGIN):
                fixed[name] = min(max(fixed[name], low), high)
        return fixed

    def zone_reason(self, measured, joint, target):
        """Why moving joint to target would leave the safe zone, or None."""
        now = self.within_range({name: self.degrees(raw) for name, raw in measured.items()})
        goal = {joint: self.degrees(target)}
        # Other joints may still be travelling to earlier targets, so check from both ends of that travel.
        pending = dict(now, **{name: self.degrees(raw) for name, raw in self.targets.items() if name != joint})
        return (self.zone.check_move(now, goal) or self.zone.check_pose(pending)
                or self.zone.check_move(pending, goal))

    def connected(self):
        robot = self.robot()
        if not robot or not robot.connected or not robot.servo:
            raise SessionError('Connect the robot on the original Play page first', 409)
        return robot

    def enable_motors(self):
        """Explicit staff action: preload measured hold targets, then enable torque."""
        if self.armed or self.starting or self.busy():
            raise SessionError('Stop the current motion before enabling motors')
        if not self.camera_ready():
            raise SessionError('Watch the camera before enabling motors')
        robot = self.connected()
        with robot._lock:
            ids = self.joint_ids()
            if len(ids) != 6 or len(set(ids.values())) != 6:
                raise SessionError('Six distinct servo IDs are required')
            measured = {}
            for name, sid in ids.items():
                mode = self.checked(robot.servo.read1ByteTxRx(sid, 33), name)
                moving = self.checked(robot.servo.ReadMoving(sid), name)
                lo = self.checked(robot.servo.read2ByteTxRx(sid, 9), name, True)
                hi = self.checked(robot.servo.read2ByteTxRx(sid, 11), name, True)
                pos = self.checked(robot.servo.ReadPos(sid), name, True)
                if mode != 0 or moving != 0 or lo >= hi or not lo <= pos <= hi:
                    raise SessionError('A stationary joint in position mode within hardware limits is required: ' + name)
                measured[name] = pos
            if self.zone is None:
                raise SessionError('The safe zone is not installed; motor activation is unavailable', 503)
            # Enabling torque only holds measured positions; it does not run a
            # trajectory. Pose/path checks belong to start_pose and arm, rather
            # than forcing staff to reposition an unpowered arm by hand.
            self.managed = True
            self.motors_enabled = False
            try:
                with self.permission():
                    # Replace old servo targets before restoring torque. Do not
                    # home the arm or reuse a stale target from a prior session.
                    for name, sid in ids.items():
                        if robot.servo.WritePosEx(sid, measured[name], 100, 10) != (0, 0):
                            raise SessionError('Cannot set measured hold target: ' + name, 503)
                    for name, sid in ids.items():
                        if robot.servo.write1ByteTxRx(sid, 40, 1) != (0, 0):
                            raise SessionError('Cannot enable motor torque: ' + name, 503)
                    for name, sid in ids.items():
                        if self.checked(robot.servo.read1ByteTxRx(sid, 40), name) != 1:
                            raise SessionError('Torque remains disabled: ' + name, 503)
                self.positions = dict(measured)
                self.targets = dict(measured)
                self.motors_enabled = True
                self.fault = None
            except Exception as error:
                self.fault = 'Motor activation failed; some joints may be powered. Use the servo power switch and check the arm. ' + str(error)
                raise SessionError(self.fault, 503) from error

    def arm(self):
        if self.armed:
            raise SessionError('Controls are already armed; end this session before changing the motion window')
        if self.busy():
            raise SessionError('Stop tracking, calibration, motion modes, teleoperation and simulation first')
        if not self.camera_ready():
            raise SessionError('Start the live camera and wait for a fresh image first')
        robot = self.connected()
        bounds, positions = {}, {}
        with robot._lock:
            ids = self.joint_ids()
            if len(ids) != 6 or len(set(ids.values())) != 6:
                raise SessionError('Six distinct joint IDs are required')
            for name, sid in ids.items():
                servo = robot.servo
                # Addresses come from the bundled sms_sts SDK memory table.
                mode = self.checked(servo.read1ByteTxRx(sid, 33), name)
                torque = self.checked(servo.read1ByteTxRx(sid, 40), name)
                moving = self.checked(servo.ReadMoving(sid), name)
                lo = self.checked(servo.read2ByteTxRx(sid, 9), name, True)
                hi = self.checked(servo.read2ByteTxRx(sid, 11), name, True)
                pos = self.checked(servo.ReadPos(sid), name, True)
                if mode != 0 or torque != 1 or moving != 0:
                    if torque != 1:
                        self.motors_enabled = False
                    if mode == 0 and moving == 0 and torque == 0:
                        raise SessionError(f'{name}: motor torque is disabled. Use Enable motor torque in the admin preparation steps first.')
                    raise SessionError(f'{name}: position mode and powered, stationary servos are required (mode={mode}, torque={torque}, moving={moving})')
                if lo >= hi or not lo <= pos <= hi:
                    raise SessionError(f'{name}: hardware limits do not contain the current position (min={lo}, max={hi}, position={pos})')
                if self.inversions().get(name, 1) not in (-1, 1):
                    raise SessionError('Invalid direction setting: ' + name)
                if name not in JOINT_LIMITS:
                    raise SessionError('Joint has no approved limits: ' + name)
                # Match the existing Play /api/servo/move degree convention:
                # its two inversion operations cancel, leaving raw zero=2048.
                minimum, maximum = JOINT_LIMITS[name]
                bounds[name] = [max(lo, math.ceil(2048 + minimum * UNITS_PER_DEGREE)),
                                min(hi, math.floor(2048 + maximum * UNITS_PER_DEGREE))]
                # A joint at its end stop reads a degree or two past it (the closed gripper reads about -0.3°).
                # Within the same margin the sliders use, count that as the end of the range rather than locking
                # arming. Anything further out still needs local Play.
                if not bounds[name][0] - RANGE_MARGIN_UNITS <= pos <= bounds[name][1] + RANGE_MARGIN_UNITS:
                    raise SessionError(f'{name}: place the joint within {minimum}° to {maximum}° using local Play before arming')
                positions[name] = pos
        if self.zone is None:
            raise SessionError('The safe zone is not installed, so remote controls stay locked', 503)
        # Check the safe zone at the end of the range, and start from there, so a joint reading just past its
        # stop does not refuse arming. The measured reading is kept for the status.
        within = {name: min(max(raw, bounds[name][0]), bounds[name][1]) for name, raw in positions.items()}
        reason = self.zone.check_pose({name: self.degrees(raw) for name, raw in within.items()})
        if reason:
            raise SessionError('Move the arm into the safe zone using local Play before arming. ' + reason)
        self.bounds, self.positions = bounds, positions
        self.targets = dict(within)
        self.armed = self.managed = True
        self.motors_enabled = True
        self.fault = None
        self.last_move = float('-inf')

    def move(self, joint, delta=None, target_degrees=None):
        if not self.armed or self.fault:
            raise SessionError('Ask the administrator to arm supervised controls', 423)
        if not self.camera_ready():
            raise SessionError('Camera feedback is unavailable; wait for a fresh image', 409)
        if joint not in self.bounds or (delta is None) == (target_degrees is None):
            raise SessionError('Choose a joint and exactly one step or target', 400)
        if delta is not None and (type(delta) not in (int, float) or delta not in (-5, -1, 1, 5)):
            raise SessionError('Step must be -5, -1, +1 or +5 degrees', 400)
        if target_degrees is not None and (type(target_degrees) not in (int, float) or not math.isfinite(target_degrees)):
            raise SessionError('Target must be a finite angle', 400)
        if self.clock() - self.last_move < 0.5:
            raise SessionError('Wait before the next joint step', 429)
        robot = self.connected()
        with robot._lock:
            ids = self.joint_ids()
            sid = ids[joint]
            # The safe zone needs the whole arm, so read every joint, not just the one moving.
            measured = {name: self.checked(robot.servo.ReadPos(other), name, True) for name, other in ids.items()}
            pos = measured[joint]
            if target_degrees is None:
                # A joint that sags short of its target would otherwise get the same target again on every press.
                # Build on the last target when it lies ahead of the joint in the pressed direction, at most
                # STEP_RUN_AHEAD from where the joint is.
                base = pos
                last = self.targets.get(joint)
                if last is not None and (last - pos) * delta > 0:
                    base = max(pos - STEP_RUN_AHEAD, min(pos + STEP_RUN_AHEAD, last))
                target = base + round(delta * UNITS_PER_DEGREE)
            else:
                minimum, maximum = JOINT_LIMITS[joint]
                if not minimum <= target_degrees <= maximum:
                    raise SessionError('Target is outside the approved joint limits', 400)
                # Quantize configured end points inward, then enforce EEPROM limits.
                target = max(math.ceil(2048 + minimum * UNITS_PER_DEGREE),
                             min(math.floor(2048 + maximum * UNITS_PER_DEGREE),
                                 round(2048 + target_degrees * UNITS_PER_DEGREE)))
            lo, hi = self.bounds[joint]
            # The target must be inside the range. The joint itself may read just past its end stop (sag, overshoot),
            # and must still be able to come back, and the other joints must still be able to move.
            if not lo - RANGE_MARGIN_UNITS <= pos <= hi + RANGE_MARGIN_UNITS or not lo <= target <= hi:
                raise SessionError('Step would leave the approved joint limits', 400)
            reason = self.zone_reason(measured, joint, target)
            if reason:
                raise SessionError(reason, 400)
            self.last_move = self.clock()
            with self.permission():
                result = robot.servo.WritePosEx(sid, target, MOVE_SPEED, MOVE_ACC)
            if result != (0, 0):
                self.fault = 'Servo command failed; switch off the servo power and check the robot'
                raise SessionError(self.fault, 503)
            self.positions[joint] = pos
            self.targets[joint] = target

    def _hold(self):
        """Command every joint to stay where it is. Raises if any reading or write fails."""
        robot = self.connected()
        with robot._lock:
            # Read every joint successfully before issuing any hold target.
            positions = {name: self.checked(robot.servo.ReadPos(sid), name, True)
                         for name, sid in self.joint_ids().items()}
            with self.permission():
                failures = []
                for name, sid in self.joint_ids().items():
                    # One missed packet shouldn't leave the arm unheld: try each joint a few times, and say why.
                    why = ''
                    for attempt in range(3):
                        try:
                            result = robot.servo.WritePosEx(sid, positions[name], 100, 10)
                            ok, why = result == (0, 0), f'servo replied {result}'
                        except Exception as error:
                            ok, why = False, f'{type(error).__name__}: {error}'
                        if ok:
                            break
                        time.sleep(0.05)
                    if not ok:
                        failures.append(f'{name} ({why})')
                if failures:
                    raise SessionError('Hold command failed: ' + ', '.join(failures), 503)
            self.positions = positions
            self.targets = dict(positions)

    def stop(self):
        was_active = self.armed or self.starting
        self.armed = False  # Latch closed even if feedback or holding fails.
        self.release_after = False
        self.abort.set()
        if not was_active:
            return
        try:
            self._hold()
        except Exception as error:
            self.fault = 'Software hold failed; switch off the servo power. ' + str(error)
        self.starting = False
        self.start_state['running'] = False

    def hold(self):
        """The learner's page went quiet: hold where the arm is, but stay armed so they can come back."""
        if not (self.armed or self.starting):
            return
        if self.starting:
            self.abort.set()
        try:
            self._hold()
        except Exception as error:
            self.armed = False
            self.fault = 'Software hold failed; switch off the servo power. ' + str(error)
        if self.starting:
            self.starting = False
            self.start_state['running'] = False

    def connect(self):
        if self.armed or self.starting:
            raise SessionError('End the motion window before reconnecting the arm')
        if self.connect_robot is None:
            raise SessionError('Connecting from here is not available', 501)
        ok, message = self.connect_robot()
        if not ok:
            raise SessionError('Could not connect to the arm: ' + str(message), 503)
        self.motors_enabled = False

    def read_positions(self, robot):
        with robot._lock:
            return {name: self.checked(robot.servo.ReadPos(sid), name, True)
                    for name, sid in self.joint_ids().items()}

    def plan_start(self, measured):
        """Waypoints (raw positions) from the measured pose to START_POSE, stage by stage. Raises if one is unsafe."""
        current = dict(measured)
        initial_pose = {name: self.degrees(raw) for name, raw in measured.items()}
        inside = all(low <= initial_pose[name] <= high for name, (low, high) in JOINT_LIMITS.items())
        known_folded_route = on_start_route(initial_pose) and (
            initial_pose['shoulder_lift'] < JOINT_LIMITS['shoulder_lift'][0] or
            initial_pose['elbow_flex'] > JOINT_LIMITS['elbow_flex'][1] or
            initial_pose['wrist_flex'] > JOINT_LIMITS['wrist_flex'][1])
        folded_low, folded_high = FOLDED_REST['shoulder_lift']
        # Pointing up (shoulder folded back, elbow unfolded) is handled by the shoulder-first route below.
        unfolded = (initial_pose['elbow_flex'] <= JOINT_LIMITS['elbow_flex'][1] + ON_TARGET
                    and initial_pose['shoulder_lift'] < JOINT_LIMITS['shoulder_lift'][0])
        if (not inside and not known_folded_route and not unfolded and
                folded_low <= initial_pose['shoulder_lift'] <= folded_high and
                initial_pose['elbow_flex'] < FOLDED_REST['elbow_flex'][0]):
            # Shape checks do not model gripper/upper-arm self-collision here.
            angles = ', '.join(f'{name}={value:.1f}°' for name, value in initial_pose.items())
            raise SessionError('Cannot prepare the start pose with this folded shoulder/elbow combination: the gripper may hit the upper arm. Measured: ' + angles, 400)
        plan = []
        for stage in (UNFOLDED_STAGES if unfolded else START_STAGES):
            goal = {name: round(2048 + START_POSE[name] * UNITS_PER_DEGREE) for name in stage}
            steps = max(1, math.ceil(max(abs(goal[name] - current[name]) for name in stage)
                                     / UNITS_PER_DEGREE / START_STEP_DEGREES))
            for step in range(1, steps + 1):
                plan.append({name: round(current[name] + (goal[name] - current[name]) * step / steps) for name in stage})
            current.update(goal)
        # By the last stage the arm is raised and clear, so the table, base, height and reach rules apply to it.
        pose = dict(measured)
        for waypoint in plan:
            if inside:
                reason = self.zone.check_move(
                    {name: self.degrees(raw) for name, raw in pose.items()},
                    {name: self.degrees(raw) for name, raw in waypoint.items()})
                if reason:
                    raise SessionError('The path to the start pose is not safe. ' + reason, 400)
            elif not known_folded_route:
                # Returning into the approved range is allowed only after checking
                # the measured path. Normal learner moves still enforce all ranges.
                before = {name: self.degrees(raw) for name, raw in pose.items()}
                after = {name: self.degrees(raw) for name, raw in waypoint.items()}
                span = max(abs(after[name] - before[name]) for name in waypoint)
                for index in range(math.ceil(span) + 1):
                    fraction = index / max(1, math.ceil(span))
                    sample = dict(before, **{name: before[name] + (after[name] - before[name]) * fraction for name in waypoint})
                    reason = self.zone.check_shape(self.zone.to_model(sample))
                    if reason:
                        angles = ', '.join(f'{name}={value:.1f}°' for name, value in initial_pose.items())
                        raise SessionError('Cannot move from the measured pose to the start pose: ' + reason + ' Measured: ' + angles, 400)
            pose.update(waypoint)
        self.check_route_clear(measured, plan)
        return plan

    @staticmethod
    def rearmost(zone, model_pose):
        return min(point[0] for group in zone.points(model_pose).values() for point in group)

    def check_route_clear(self, measured, plan):
        """Every degree of the route after the wrist stage keeps clear of the table, the base and the wall behind."""
        has_points = callable(getattr(self.zone, 'points', None))
        pose = {name: self.degrees(raw) for name, raw in measured.items()}
        rear_floor = None
        if has_points:
            rear_floor = min(REAR_LIMIT, self.rearmost(self.zone, self.zone.to_model(pose))) - 0.001
        for waypoint in plan:
            after = {name: self.degrees(raw) for name, raw in waypoint.items()}
            if set(waypoint) == {'wrist_flex'}:
                # Lifting the wrist at rest: the model puts the folded arm against its base, so this stage is
                # only allowed from the folded rest pose (on_start_route) and isn't shape-checked.
                pose.update(after)
                continue
            before = dict(pose)
            samples = max(1, math.ceil(max(abs(after[name] - before[name]) for name in after)))
            for index in range(1, samples + 1):
                sample = dict(before, **{name: before[name] + (after[name] - before[name]) * index / samples
                                         for name in after})
                model = self.zone.to_model(sample)
                # Near the folded rest the model puts the arm against its own base, so the table and base check
                # starts once the shoulder or the elbow has left its rest range. The wall check applies throughout.
                at_rest = all(FOLDED_REST[name][0] <= sample[name] <= FOLDED_REST[name][1]
                              for name in ('shoulder_lift', 'elbow_flex'))
                reason = None if at_rest else self.zone.check_shape(model)
                if reason:
                    raise SessionError('The path to the start pose is not safe. ' + reason, 400)
                if has_points and self.rearmost(self.zone, model) < rear_floor:
                    raise SessionError('The path to the start pose would reach back toward the wall behind the arm, '
                                       'so it was refused. Move the arm forward with local Play first.', 400)
            pose.update(after)

    def start_pose(self):
        if self.armed or self.starting:
            raise SessionError('Controls are already armed or moving; end the session first')
        if self.busy():
            raise SessionError('Stop tracking, calibration, motion modes, teleoperation and simulation first')
        if self.zone is None:
            raise SessionError('The safe zone is not installed, so remote controls stay locked', 503)
        robot = self.connected()
        measured = self.read_positions(robot)
        self.positions = dict(measured)
        degrees = {name: self.degrees(raw) for name, raw in measured.items()}
        in_ranges = all(low <= degrees[name] <= high for name, (low, high) in JOINT_LIMITS.items())
        if in_ranges and all(abs(measured[name] - (2048 + START_POSE[name] * UNITS_PER_DEGREE)) <= STAGE_END_WITHIN
                             for name in START_POSE):
            raise SessionError('The arm is already at the start pose. Arm the controls.')
        plan = self.plan_start(measured)
        self._launch(robot, measured, plan, 'start')

    def finish(self):
        """The session is over: fold the arm home and let go of its torque. Anything that goes wrong leaves the arm
        holding where it is, with the reason in the fault. STOP doesn't come here: it holds."""
        if self.starting or not (self.armed or self.start_state.get('done')):
            return self.stop()
        try:
            robot = self.connected()
            self._wait_stationary(robot)
            measured = self.read_positions(robot)
            if self.at_home(measured):
                self.stop()
                self._release_torque(robot)
                return
            plan = self.plan_home(measured)
            self.release_after = True
            self._launch(robot, measured, plan, 'home')
        except Exception as error:
            self.stop()
            if not self.fault:
                self.fault = self.start_fault = ('The arm could not be sent home, so it is holding where it is: '
                                                 + getattr(error, 'message', str(error)))

    def at_home(self, measured):
        return all(abs(measured[name] - (2048 + HOME_POSE[name] * UNITS_PER_DEGREE)) <= STAGE_END_WITHIN
                   for name in HOME_POSE)

    def _wait_stationary(self, robot, seconds=2.0):
        """Give a slider move that is still finishing a moment to stop before a home move starts."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            with robot._lock:
                if all(self.checked(robot.servo.ReadMoving(sid), name) == 0 for name, sid in self.joint_ids().items()):
                    return
            time.sleep(0.1)

    def _release_torque(self, robot):
        """Turn motor torque off once the arm rests at home, so it can be moved by hand."""
        measured = self.read_positions(robot)
        if not self.at_home(measured):
            raise SessionError('The arm is not at its home position, so its torque stays on')
        failed = []
        with robot._lock, self.permission():
            for name, sid in self.joint_ids().items():
                try:
                    if robot.servo.write1ByteTxRx(sid, 40, 0) != (0, 0):
                        failed.append(name)
                except Exception:
                    failed.append(name)
        if failed:
            raise SessionError('Could not release the torque of ' + ', '.join(failed) + '; switch off the servo power')
        self.motors_enabled = False
        self.armed = False

    def home_pose(self):
        """Fold the arm back to its rest pose along the start route in reverse. Works from armed controls too."""
        if self.starting:
            raise SessionError('The arm is already moving; stop it first')
        if self.busy():
            raise SessionError('Stop tracking, calibration, motion modes, teleoperation and simulation first')
        if self.zone is None:
            raise SessionError('The safe zone is not installed, so remote controls stay locked', 503)
        robot = self.connected()
        measured = self.read_positions(robot)
        if all(abs(measured[name] - (2048 + HOME_POSE[name] * UNITS_PER_DEGREE)) <= STAGE_END_WITHIN for name in HOME_POSE):
            raise SessionError('The arm is already at its home position.')
        plan = self.plan_home(measured)
        self._launch(robot, measured, plan, 'home')

    def plan_home(self, measured):
        """Waypoints (raw positions) from the measured pose back to HOME_POSE: pan, roll and gripper, then the shoulder
        and elbow together, then the wrist. This is the start route in reverse."""
        initial = {name: self.degrees(raw) for name, raw in measured.items()}
        inside = all(low - HOME_MARGIN <= initial[name] <= high + HOME_MARGIN for name, (low, high) in JOINT_LIMITS.items())
        if not inside and not on_start_route(initial):
            angles = ', '.join(f'{name}={value:.1f}°' for name, value in initial.items())
            raise SessionError('The arm is outside the approved ranges and not on the start route, so it will not '
                               'be sent home automatically. Measured: ' + angles, 400)
        current = dict(measured)
        plan = []
        for stage in HOME_STAGES:
            goal = {name: round(2048 + HOME_POSE[name] * UNITS_PER_DEGREE) for name in stage}
            steps = max(1, math.ceil(max(abs(goal[name] - current[name]) for name in stage)
                                     / UNITS_PER_DEGREE / START_STEP_DEGREES))
            for step in range(1, steps + 1):
                plan.append({name: round(current[name] + (goal[name] - current[name]) * step / steps) for name in stage})
            current.update(goal)
        self.check_route_clear(measured, plan)
        return plan

    def _launch(self, robot, measured, plan, kind):
        with robot._lock:
            for name, sid in self.joint_ids().items():
                if (self.checked(robot.servo.read1ByteTxRx(sid, 33), name) != 0 or
                        self.checked(robot.servo.read1ByteTxRx(sid, 40), name) != 1 or
                        self.checked(robot.servo.ReadMoving(sid), name) != 0):
                    raise SessionError('Enable motors and wait for a stationary arm before the start pose: ' + name)
                lo = self.checked(robot.servo.read2ByteTxRx(sid, 9), name, True)
                hi = self.checked(robot.servo.read2ByteTxRx(sid, 11), name, True)
                if lo >= hi or not lo <= measured[name] <= hi or any(name in point and not lo <= point[name] <= hi for point in plan):
                    raise SessionError('Start pose path exceeds servo hardware limits: ' + name)
        self.fault = None
        self.managed = True
        self.armed = False  # a home move runs with the sliders off
        self.starting = True
        self.abort = threading.Event()
        self.route = ('home position', 'Send arm home') if kind == 'home' else ('start pose', 'Move to start pose')
        self.start_state = {'running': True, 'done': False, 'step': 0, 'steps': len(plan), 'kind': kind}
        threading.Thread(target=self._run_start, args=(plan, self.abort), daemon=True).start()

    def _fail_start(self, message):
        self.release_after = False
        self.fault = message
        self.starting = False
        self.start_state['running'] = False
        try:
            self._hold()
            self.start_fault = message
        except Exception:
            self.fault += ' The hold failed too: switch off the servo power.'

    def read_health(self, robot, wait=True):
        """Supply voltage, temperature, load and error flags for each joint. None if the bus is busy."""
        if not robot._lock.acquire(timeout=1 if wait else 0.2):
            return None
        try:
            health = {}
            for name, sid in self.joint_ids().items():
                values = {}
                for key, read, address in (('volts', 'read1ByteTxRx', VOLTAGE), ('celsius', 'read1ByteTxRx', TEMPERATURE),
                                           ('flags', 'read1ByteTxRx', STATUS), ('load', 'read2ByteTxRx', LOAD),
                                           ('current', 'read2ByteTxRx', CURRENT)):
                    value, comm, _ = getattr(robot.servo, read)(sid, address)
                    if comm == 0 and type(value) is int:
                        values[key] = value
                if 'volts' in values:
                    values['volts'] = values['volts'] / 10
                if 'load' in values:
                    values['load'] = (values['load'] & 0x3FF) / 10  # percent of full torque; bit 10 is the direction
                if 'current' in values:
                    values['amps'] = round((values['current'] & 0x7FFF) * 0.0065, 2)  # 6.5 mA per unit
                    del values['current']
                if 'flags' in values:
                    values['errors'] = [label for bit, label in ERROR_FLAGS.items() if values['flags'] >> bit & 1]
                    del values['flags']
                health[name] = values
            return health
        finally:
            robot._lock.release()

    def stall_note(self, robot, joints):
        """What the lagging servos report, to add to a stop message: load, voltage and any protection flags."""
        try:
            health = self.read_health(robot, wait=True) or {}
        except Exception:
            return ''
        parts = []
        for name in joints:
            servo = health.get(name, {})
            details = []
            if 'load' in servo:
                details.append(f"{servo['load']:.0f}% load")
            if 'volts' in servo:
                details.append(f"{servo['volts']:.1f} V")
            if 'amps' in servo:
                details.append(f"{servo['amps']:.2f} A")
            if servo.get('errors'):
                details.append('protection: ' + ', '.join(servo['errors']))
            if details:
                parts.append(f"{name.replace('_', ' ')} reads " + ', '.join(details))
        note = (' ' + '; '.join(parts) + '.') if parts else ''
        volts = [servo['volts'] for servo in health.values() if 'volts' in servo]
        if volts and min(volts) < LOW_VOLTAGE:
            note += f' The servo supply is down to {min(volts):.1f} V, close to the 4.0 V cut-off.'
        return note

    def _write_waypoint(self, waypoint):
        robot = self.connected()
        ids = self.joint_ids()
        with robot._lock, self.permission():
            for name, raw in waypoint.items():
                for attempt in range(5):
                    try:
                        result = robot.servo.WritePosEx(ids[name], raw, START_SPEED, START_ACC)
                        break
                    except SessionError:
                        if attempt == 4:
                            raise
                        time.sleep(0.05)
                if result != (0, 0):
                    return False
        return True

    def _run_start(self, plan, abort):
        try:
            for index, waypoint in enumerate(plan):
                with self.lock:
                    if abort.is_set():
                        return
                    if not self._write_waypoint(waypoint):
                        self._fail_start(f'Servo command failed during the move to the {self.route[0]}; '
                                         'switch off the servo power and check the robot')
                        return
                stage_end = index + 1 == len(plan) or set(plan[index + 1]) != set(waypoint)
                within = STAGE_END_WITHIN if stage_end else LEAD
                arrive_by = time.monotonic() + ARRIVE_SECONDS
                while True:
                    with self.lock:
                        if abort.is_set():
                            return
                        positions = self.read_positions(self.connected())
                    if all(abs(positions[name] - raw) <= within for name, raw in waypoint.items()):
                        break
                    if time.monotonic() > arrive_by:
                        with self.lock:
                            if not abort.is_set():
                                behind = ', '.join(
                                    f"{name.replace('_', ' ')} {abs(positions[name] - raw) / UNITS_PER_DEGREE:.0f}° short"
                                    for name, raw in waypoint.items() if abs(positions[name] - raw) > within)
                                note = self.stall_note(self.connected(), [
                                    name for name, raw in waypoint.items() if abs(positions[name] - raw) > within])
                                self._fail_start(f'The arm stopped following the move to the {self.route[0]} ({behind}) and is '
                                                 f'holding. Check that nothing is in the way, then press {self.route[1]} '
                                                 'again to continue from here.' + note)
                        return
                    time.sleep(0.15)
                self.start_state['step'] = index + 1
            with self.lock:
                if not abort.is_set():
                    self.positions = self.read_positions(self.connected())
                    self.targets = dict(self.positions)
                    self.starting = False
                    self.start_state.update(running=False, done=True)
                    if self.release_after:
                        self.release_after = False
                        try:
                            self._release_torque(self.connected())
                        except Exception as error:
                            self.fault = self.start_fault = ('The arm is home but its torque was not released: '
                                                             + getattr(error, 'message', str(error)))
        except Exception as error:
            with self.lock:
                if not abort.is_set():
                    self._fail_start(f'Moving to the {self.route[0]} failed: ' + str(error))

    def return_local(self):
        self.stop()
        # A start pose that stopped and held safely can be handed back. A failed hold can't.
        if self.fault and self.fault != self.start_fault:
            raise SessionError(self.fault, 503)
        self.fault = self.start_fault = None
        self.managed = False
        self.bounds = {}
        self.start_state = {'running': False, 'done': False, 'step': 0, 'steps': 0}

    def current_health(self, robot):
        """Health read at most every HEALTH_SECONDS, never waiting long for the bus."""
        if not (robot and robot.connected and robot.servo):
            self.health, self.health_at = {}, float('-inf')
        elif time.monotonic() - self.health_at >= HEALTH_SECONDS:
            try:
                health = self.read_health(robot, wait=False)
            except Exception:
                health = None
            if health is not None:
                self.health, self.health_at = health, time.monotonic()
        return self.health

    def status(self):
        robot = self.robot()
        return {'health': self.current_health(robot), 'lowVoltage': LOW_VOLTAGE,
                'armed': self.armed, 'managed': self.managed, 'fault': self.fault, 'motorsEnabled': self.motors_enabled,
                'armConnected': bool(robot and robot.connected and robot.servo),
                'start': dict(self.start_state), 'startPoseDegrees': dict(START_POSE),
                'joints': list(self.bounds), 'stepDegrees': 1,
                'limitsDegrees': {name: list(limits) for name, limits in JOINT_LIMITS.items()},
                'positionsDegrees': {name: round((pos - 2048) / UNITS_PER_DEGREE, 1) for name, pos in self.positions.items()},
                'targetsDegrees': {name: round((pos - 2048) / UNITS_PER_DEGREE, 1) for name, pos in self.targets.items()}}
