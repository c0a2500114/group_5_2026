"""巡回中に見つけた箱へ近づき、同じ色のゴミ箱へ入れるための behavior。

ゴミ箱の位置は BINS_FILE から読み、マップが変わっても tree を書き換えずに済むようにする。
"""
import math
import types

import py_trees
import yaml
from geometry_msgs.msg import Twist

from pytwb.common import behavior
from ros_actor import run_actor, run_actor_async
from lib.actor_bt import ActorBT

BINS_FILE = '/root/practice_ws/maps/bins.yaml'

# 縁の高さ約25cmのゴミ箱の上で、手先（end_effector_link）が床から34cm・base_link から前方30cmに来て水平を向く関節角 [deg]。
# URDF の寸法から計算した値なので、縁に当たるなら tree の joints 属性で上書きして調整する。
DROP_JOINTS_DEG = (0.0, 29.0, 47.2, 0.0, 13.8, 0.0)


def load_bins():
    # 実行中に座標を直してもプログラムの再起動が要らないよう、使うたびに読み直す。
    with open(BINS_FILE) as f:
        return yaml.safe_load(f) or {}


@behavior
class SetBinDestination(py_trees.behaviour.Behaviour):
    desc = 'set target_pose in front of the bin of the given color, and bin_point at its center'

    def __init__(self, name, color):
        super().__init__(name)
        self.bb = py_trees.blackboard.Blackboard()
        self.color = color
        self.pose = None

    def initialise(self):
        self.pose = None
        try:
            conf = load_bins()
            spec = conf['bins'][self.color]
            x, y = float(spec['x']), float(spec['y'])
            heading = math.radians(float(spec.get('approach_deg', 0.0)))
            standoff = float(conf.get('standoff', 0.65))
        except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as e:
            self.logger.error(f'{BINS_FILE}: "{self.color}" のゴミ箱の座標を読めない ({e!r})')
            return
        self.pose = (x - standoff * math.cos(heading), y - standoff * math.sin(heading), heading)
        self.bb.set('target_pose', self.pose)
        self.bb.set('bin_point', types.SimpleNamespace(x=x, y=y))
        self.logger.info(f'{self.color} bin: go to {self.pose}')

    def update(self):
        if self.pose is None:
            return py_trees.common.Status.FAILURE
        return py_trees.common.Status.SUCCESS


@behavior
class Spot(py_trees.behaviour.Behaviour):
    desc = 'succeed if the current detector finds its color in the next camera frame; sets a rough found_point'

    def __init__(self, name, node):
        super().__init__(name)
        self.bb = py_trees.blackboard.Blackboard()
        self.point = None
        self.running = False

    def initialise(self):
        # 走行中は Watch が成功しない（カメラの遅れで1枚ごとの位置がずれ、10cm 以内に3回そろわない）ので、見えたかどうかだけを判定する。
        self.point = None
        self.running = True
        run_actor_async('find_object', self._callback)

    def _callback(self, point):
        self.point = point
        self.running = False

    def update(self):
        if self.running:
            return py_trees.common.Status.RUNNING
        if not self.point:
            return py_trees.common.Status.FAILURE
        self.point.setTransform(run_actor('map_trans').transform)
        self.bb.set('found_point', self.point)
        self.logger.info(f'seen around ({self.point.x:.2f}, {self.point.y:.2f})')
        return py_trees.common.Status.SUCCESS


@behavior
class MeasureRel(py_trees.behaviour.Behaviour):
    desc = 'while stopped, measure where the current detector target is from base_link; sets rel_point (median of samples)'

    def __init__(self, name, node, samples=3):
        super().__init__(name)
        self.bb = py_trees.blackboard.Blackboard()
        self.samples = int(samples)
        self.points = []
        self.pending = False
        self.failed = False

    def initialise(self):
        # 自己位置推定は地図に無い物の近くで数十cm跳ぶことがあるので、寄るときは地図座標を経ずにロボットから見た位置を使う。
        self.points = []
        self.failed = False
        self.to_base = run_actor('var_trans', 'base_link').transform
        self._request()

    def _request(self):
        self.pending = True
        run_actor_async('find_object', self._callback)

    def _callback(self, point):
        if point:
            point.setTransform(self.to_base)
            self.points.append((point.x, point.y))
        else:
            self.failed = True
        self.pending = False

    def update(self):
        if self.pending:
            return py_trees.common.Status.RUNNING
        if self.failed:
            return py_trees.common.Status.FAILURE
        if len(self.points) < self.samples:
            self._request()
            return py_trees.common.Status.RUNNING
        x = sorted(p[0] for p in self.points)[len(self.points) // 2]
        y = sorted(p[1] for p in self.points)[len(self.points) // 2]
        self.bb.set('rel_point', types.SimpleNamespace(x=x, y=y, frame='base_link'))
        self.logger.info(f'object at ({x:.2f}, {y:.2f}) from base_link')
        return py_trees.common.Status.SUCCESS


@behavior
class NotBin(py_trees.behaviour.Behaviour):
    desc = 'fail if found_point is within exclude_radius + margin [m] of a bin'

    def __init__(self, name, margin=0.0):
        super().__init__(name)
        self.bb = py_trees.blackboard.Blackboard()
        self.margin = float(margin)

    def update(self):
        point = self.bb.get('found_point')
        try:
            conf = load_bins()
        except (OSError, yaml.YAMLError) as e:
            self.logger.warning(f'{BINS_FILE} を読めないので、ゴミ箱との判別をしない ({e!r})')
            return py_trees.common.Status.SUCCESS
        radius = float(conf.get('exclude_radius', 0.45)) + self.margin
        distances = [
            (math.hypot(point.x - float(spec['x']), point.y - float(spec['y'])), color)
            for color, spec in (conf.get('bins') or {}).items()
            if spec.get('x') is not None and spec.get('y') is not None
        ]
        if distances and min(distances)[0] < radius:
            self.logger.info(f'({point.x:.2f}, {point.y:.2f}) is the {min(distances)[1]} bin, ignored')
            return py_trees.common.Status.FAILURE
        return py_trees.common.Status.SUCCESS


@behavior
class SetObjApproach(py_trees.behaviour.Behaviour):
    desc = 'set target_pose standoff [m] short of found_point (set by Watch), facing it from where the robot is now'

    def __init__(self, name, node, standoff=0.45):
        super().__init__(name)
        self.bb = py_trees.blackboard.Blackboard()
        self.standoff = float(standoff)
        self.pose = None

    def initialise(self):
        # GetObjFront は止まる向きを地図の原点から見た箱の方角で決めるので、原点から離れると箱がカメラに映らない向きで止まる。
        self.pose = None
        try:
            point = self.bb.get('found_point')
        except KeyError:
            point = None
        if point is None:
            self.logger.error('found_point が無い。Watch の後に置く')
            return
        robot = run_actor('map_trans').transform.translation
        heading = math.atan2(point.y - robot.y, point.x - robot.x)
        self.pose = [
            point.x - self.standoff * math.cos(heading),
            point.y - self.standoff * math.sin(heading),
            heading,
        ]
        self.bb.set('target_pose', self.pose)
        self.logger.info(
            f'object ({point.x:.2f}, {point.y:.2f}) seen from ({robot.x:.2f}, {robot.y:.2f}): '
            f'go to ({self.pose[0]:.2f}, {self.pose[1]:.2f}, {math.degrees(heading):.0f}deg)'
        )

    def update(self):
        if self.pose is None:
            return py_trees.common.Status.FAILURE
        return py_trees.common.Status.SUCCESS


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def _angle_diff(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _odom_pose():
    pose = run_actor('odom').pose.pose
    return pose.position.x, pose.position.y, _yaw(pose.orientation)


def _move(linear, angular=0.0):
    twist = Twist()
    twist.linear.x = linear
    twist.angular.z = angular
    run_actor('motor', twist)


@behavior
class DriveStraight(py_trees.behaviour.Behaviour):
    desc = 'drive straight for distance [m] measured by odometry (negative = backward)'

    SPEED = 0.06

    def __init__(self, name, node, distance):
        super().__init__(name)
        self.distance = float(distance)
        self.start = None

    def initialise(self):
        # Walk は実時間で進む時間を決めるため、シミュレーションが実時間より遅いと距離が足りなくなる。
        self.start = _odom_pose()

    def update(self):
        x, y, _ = _odom_pose()
        if math.hypot(x - self.start[0], y - self.start[1]) >= abs(self.distance):
            _move(0.0)
            return py_trees.common.Status.SUCCESS
        _move(math.copysign(self.SPEED, self.distance))
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        _move(0.0)


@behavior
class FaceObj(py_trees.behaviour.Behaviour):
    desc = 'turn in place to face the point in blackboard key (map, or base_link if from MeasureRel); with standoff [m], then drive straight until it is that far'

    TURN_SPEED = 0.4
    MIN_TURN_SPEED = 0.1
    YAW_TOLERANCE = math.radians(3)
    DRIVE_SPEED = 0.06

    def __init__(self, name, node, standoff=None, key='found_point'):
        super().__init__(name)
        self.bb = py_trees.blackboard.Blackboard()
        self.standoff = None if standoff is None else float(standoff)
        self.key = key
        self.phase = None

    def initialise(self):
        # Nav2 は目標から 0.25m ずれても到着とみなすので、近くの箱へ向き直るときは使わない。
        self.phase = None
        try:
            point = self.bb.get(self.key)
        except KeyError:
            point = None
        if point is None:
            self.logger.error(f'{self.key} が無い。Watch・MeasureRel・SetBinDestination のどれかの後に置く')
            return
        if getattr(point, 'frame', 'map') == 'base_link':
            dx, dy, yaw = point.x, point.y, 0.0
        else:
            base = run_actor('map_trans', 'base_link').transform
            dx, dy, yaw = point.x - base.translation.x, point.y - base.translation.y, _yaw(base.rotation)
        self.turn = _angle_diff(math.atan2(dy, dx), yaw)
        self.drive = 0.0 if self.standoff is None else math.hypot(dx, dy) - self.standoff
        self.start = _odom_pose()
        self.phase = 'turn'
        self.logger.info(f'object ({point.x:.2f}, {point.y:.2f}) is {math.hypot(dx, dy):.2f} m away: '
                         f'turn {math.degrees(self.turn):.0f}deg, then drive {self.drive:.2f} m')

    def update(self):
        if self.phase is None:
            return py_trees.common.Status.FAILURE
        x, y, yaw = _odom_pose()
        if self.phase == 'turn':
            remaining = self.turn - _angle_diff(yaw, self.start[2])
            if abs(remaining) > self.YAW_TOLERANCE:
                speed = min(self.TURN_SPEED, max(self.MIN_TURN_SPEED, abs(remaining)))
                _move(0.0, math.copysign(speed, remaining))
                return py_trees.common.Status.RUNNING
            _move(0.0)
            self.start = (x, y, yaw)
            self.phase = 'drive'
        if math.hypot(x - self.start[0], y - self.start[1]) >= abs(self.drive):
            _move(0.0)
            return py_trees.common.Status.SUCCESS
        _move(math.copysign(self.DRIVE_SPEED, self.drive))
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        _move(0.0)


@behavior
class ArmDrop(ActorBT):
    desc = 'raise the arm over a bin, keeping the gripper closed'

    def __init__(self, name, node, joints=None):
        super().__init__(name, (
            ('move_joint', tuple(math.radians(v) for v in (joints or DROP_JOINTS_DEG))),
            ('sleep', (1,)),
        ))
