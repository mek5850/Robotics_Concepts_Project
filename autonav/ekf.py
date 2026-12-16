"""EKF that fuses wheel odometry with the IMU gyro.State  x = [x, y, theta, v, w]  pose in the odometry frame, body velocities """
import numpy as np
from . import config as C
from .utils import wrap


class OdometryEKF:
    def __init__(self, pose0):
        self.x = np.array([pose0[0], pose0[1], pose0[2], 0.0, 0.0])
        self.P = np.diag([1e-6, 1e-6, 1e-6, 1e-4, 1e-4])
        self.q_v, self.q_w = 1.5, 6.0
        self.R_gyro = np.array([[(2 * C.GYRO_SIGMA) ** 2]])
        self._enc_prev = None
        self.gyro_bias = 0.0

    @property
    def pose(self):
        return self.x[:3].copy()

    def predict(self, dt):
        x, y, th, v, w = self.x
        self.x = np.array([x + v * np.cos(th) * dt, y + v * np.sin(th) * dt,
                           wrap(th + w * dt), v, w])
        F = np.eye(5)
        F[0, 2], F[0, 3] = -v * np.sin(th) * dt, np.cos(th) * dt
        F[1, 2], F[1, 3] = v * np.cos(th) * dt, np.sin(th) * dt
        F[2, 4] = dt
        Q = np.diag([1e-8, 1e-8, 1e-8, (self.q_v * dt) ** 2, (self.q_w * dt) ** 2])
        self.P = F @ self.P @ F.T + Q

    def _update(self, z, H, R):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = wrap(self.x[2])
        I_KH = np.eye(5) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # Joseph form

    def update_encoders(self, enc, dt):
        if self._enc_prev is None:
            self._enc_prev = enc.copy()
            return
        d = enc - self._enc_prev
        self._enc_prev = enc.copy()
        r, b = C.WHEEL_RADIUS, C.WHEEL_BASE
        z = np.array([r * (d[0] + d[1]) / 2 / dt, r * (d[1] - d[0]) / b / dt]) # measurement noise from per-wheel noise, propagated through the kinematics
        s = (C.ENC_SIGMA_ABS + C.ENC_SIGMA_REL * np.abs(d)) / dt
        J = np.array([[r / 2, r / 2], [-r / b, r / b]])
        R = J @ np.diag(s ** 2) @ J.T + np.diag([1e-5, 4e-3])  # slip allowance on w
        H = np.zeros((2, 5)); H[0, 3] = 1; H[1, 4] = 1
        self._update(z, H, R)

    def update_gyro(self, gyro_z):
        H = np.zeros((1, 5)); H[0, 4] = 1
        self._update(np.array([gyro_z - self.gyro_bias]), H, self.R_gyro)
