"""PyBullet simulation: maze, differential drive robot, noisy sensors.

The estimator/planner side of the project only ever sees the *noisy* outputs
of read_encoders(), read_gyro() and read_lidar(). true_pose() is used only
for evaluation and plotting.
"""
import os
import time
import numpy as np
import pybullet as p
import pybullet_data

from . import config as C
from .world import WALL_H

URDF = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "assets", "diffbot.urdf")


class Simulator:
    def __init__(self, world, gui=False, realtime=False, seed=0):
        self.world = world
        self.gui, self.realtime = gui, realtime
        self.rng = np.random.default_rng(seed)
        self.cid = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / C.PHYSICS_HZ)
        self.plane = p.loadURDF("plane.urdf")
        p.changeDynamics(self.plane, -1, lateralFriction=1.0)

        self.wall_ids = []
        for cx, cy, hx, hy in world.walls:
            half = [hx, hy, WALL_H / 2]
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                      rgbaColor=[0.75, 0.72, 0.65, 1])
            self.wall_ids.append(p.createMultiBody(0, col, vis, [cx, cy, WALL_H / 2]))

        x, y, th = world.start_pose
        self.robot = p.loadURDF(URDF, [x, y, C.WHEEL_RADIUS + 0.001],
                                p.getQuaternionFromEuler([0, 0, th]))
        self.joints = {}
        for j in range(p.getNumJoints(self.robot)):
            info = p.getJointInfo(self.robot, j)
            self.joints[info[1].decode()] = j
        self.jl, self.jr = self.joints["left_wheel_joint"], self.joints["right_wheel_joint"]
        for j in (self.jl, self.jr):
            p.changeDynamics(self.robot, j, lateralFriction=1.2)
        for name in ("front_caster_joint", "rear_caster_joint"):
            p.changeDynamics(self.robot, self.joints[name], lateralFriction=0.0)
        p.changeDynamics(self.robot, -1, lateralFriction=0.3)

        if gui:
            p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
            p.resetDebugVisualizerCamera(
                cameraDistance=1.05 * max(world.width, world.height), cameraYaw=0,
                cameraPitch=-80, cameraTargetPosition=[world.width / 2, world.height / 2, 0])

        self.time = 0.0
        self.collision_ticks = 0
        self.collision_events = 0
        self._in_contact = False
        self._enc_true_prev = np.zeros(2)
        self._enc_meas = np.zeros(2)
        for _ in range(60):
            p.stepSimulation()
        self._enc_true_prev = self._wheel_angles()


    def step(self, v, w):
        wl = (v - w * C.WHEEL_BASE / 2) / C.WHEEL_RADIUS
        wr = (v + w * C.WHEEL_BASE / 2) / C.WHEEL_RADIUS
        p.setJointMotorControlArray(self.robot, [self.jl, self.jr], p.VELOCITY_CONTROL,targetVelocities=[wl, wr],forces=[C.MAX_WHEEL_TORQUE] * 2)
        contact = False
        for _ in range(C.PHYSICS_HZ // C.CONTROL_HZ):
            p.stepSimulation()
            for cp in p.getContactPoints(bodyA=self.robot):
                if cp[2] != self.plane:
                    contact = True
        if contact:
            self.collision_ticks += 1
            if not self._in_contact:
                self.collision_events += 1
        self._in_contact = contact
        self.time += 1.0 / C.CONTROL_HZ
        if self.gui and self.realtime:
            time.sleep(1.0 / C.CONTROL_HZ)

    #sensors
    def _wheel_angles(self):
        st = p.getJointStates(self.robot, [self.jl, self.jr])
        return np.array([st[0][0], st[1][0]])

    def read_encoders(self):
        true = self._wheel_angles()
        d = true - self._enc_true_prev
        self._enc_true_prev = true
        d_noisy = d * (1 + self.rng.normal(0, C.ENC_SIGMA_REL, 2)) \
            + self.rng.normal(0, C.ENC_SIGMA_ABS, 2)
        self._enc_meas = self._enc_meas + d_noisy
        return self._enc_meas.copy()

    def read_gyro(self):
        _, ang = p.getBaseVelocity(self.robot)
        return ang[2] + C.GYRO_BIAS + self.rng.normal(0, C.GYRO_SIGMA)

    def read_lidar(self):
        x, y, th = self.true_pose()
        ang = th + C.LIDAR_ANGLES
        n = len(ang)
        start = np.column_stack([np.full(n, x), np.full(n, y), np.full(n, C.LIDAR_HEIGHT)])
        end = start.copy()
        end[:, 0] += C.LIDAR_MAX_RANGE * np.cos(ang)
        end[:, 1] += C.LIDAR_MAX_RANGE * np.sin(ang)
        res = p.rayTestBatch(start.tolist(), end.tolist())
        frac = np.array([r[2] for r in res])
        hit = np.array([r[0] >= 0 for r in res])
        rng = frac * C.LIDAR_MAX_RANGE + self.rng.normal(0, C.LIDAR_SIGMA, n)
        rng[~hit] = np.inf
        return rng

    def true_pose(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot)
        return np.array([pos[0], pos[1], p.getEulerFromQuaternion(orn)[2]])

    def draw_path(self, path, color=(0, 0.7, 0)):
        if not self.gui:
            return
        for a, b in zip(path[:-1], path[1:]):
            p.addUserDebugLine([a[0], a[1], 0.05], [b[0], b[1], 0.05], color, 3, lifeTime=60)

    def close(self):
        p.disconnect(self.cid)
