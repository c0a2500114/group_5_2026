"""巡回中に見つけた箱へ近づき、同じ色のゴミ箱へ入れるための behavior。

ゴミ箱の位置は BINS_FILE から読み、マップが変わっても tree を書き換えずに済むようにする。
"""
import math

import py_trees
import yaml
from geometry_msgs.msg import Twist

from pytwb.common import behavior
from ros_actor import run_actor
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
    desc = 'set target_pose in front of the bin of the given color'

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
        self.logger.info(f'{self.color} bin: go to {self.pose}')

    def update(self):
        if self.pose is None:
            return py_trees.common.Status.FAILURE
        return py_trees.common.Status.SUCCESS


@behavior
class NotBin(py_trees.behaviour.Behaviour):
    desc = 'fail if found_point (set by Watch) is a bin, not an object'

    def __init__(self, name):
        super().__init__(name)
        self.bb = py_trees.blackboard.Blackboard()

    def update(self):
        point = self.bb.get('found_point')
        try:
            conf = load_bins()
        except (OSError, yaml.YAMLError) as e:
            self.logger.warning(f'{BINS_FILE} を読めないので、ゴミ箱との判別をしない ({e!r})')
            return py_trees.common.Status.SUCCESS
        radius = float(conf.get('exclude_radius', 0.45))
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
        self.start = self._position()

    def update(self):
        x, y = self._position()
        if math.hypot(x - self.start[0], y - self.start[1]) >= abs(self.distance):
            self._move(0.0)
            return py_trees.common.Status.SUCCESS
        self._move(math.copysign(self.SPEED, self.distance))
        return py_trees.common.Status.RUNNING

    def terminate(self, new_status):
        self._move(0.0)

    @staticmethod
    def _position():
        pos = run_actor('odom').pose.pose.position
        return pos.x, pos.y

    @staticmethod
    def _move(speed):
        twist = Twist()
        twist.linear.x = speed
        run_actor('motor', twist)


@behavior
class ArmDrop(ActorBT):
    desc = 'raise the arm over a bin, keeping the gripper closed'

    def __init__(self, name, node, joints=None):
        super().__init__(name, (
            ('move_joint', tuple(math.radians(v) for v in (joints or DROP_JOINTS_DEG))),
            ('sleep', (1,)),
        ))
