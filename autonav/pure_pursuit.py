"""Pure pursuit path tracker for a differential drive robot."""
import numpy as np
from . import config as C
from .utils import densify, wrap


class PurePursuit:
    def __init__(self, lookahead=C.LOOKAHEAD, v_max=C.V_MAX, goal_tol=C.GOAL_TOL):
        self.L, self.v_max, self.tol = lookahead, v_max, goal_tol
        self.path = None
        self.idx = 0

    def set_path(self, path):
        self.path = densify(path, 0.03)
        self.idx = 0

    def remaining(self):
        return self.path[self.idx:] if self.path is not None else None

    def control(self, pose):
        if self.path is None:
            return 0.0, 0.0, True
        xy = pose[:2]
        win = self.path[self.idx:self.idx + 60]
        self.idx += int(np.argmin(np.linalg.norm(win - xy, axis=1)))
        d_goal = np.linalg.norm(self.path[-1] - xy)
        if d_goal < self.tol:
            return 0.0, 0.0, True
        ahead = self.path[self.idx:]
        far = np.nonzero(np.linalg.norm(ahead - xy, axis=1) >= self.L)[0]
        target = ahead[far[0]] if len(far) else self.path[-1]
        dx, dy = target - xy
        c, s = np.cos(pose[2]), np.sin(pose[2])
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        alpha = np.arctan2(ly, lx)
        if abs(alpha) > 0.9:
            return 0.0, float(np.clip(2.5 * alpha, -C.W_MAX, C.W_MAX)), False
        ld2 = lx * lx + ly * ly
        kappa = 2.0 * ly / max(ld2, 1e-6)
        v = self.v_max * max(0.25, np.cos(alpha)) ** 2
        v = min(v, 0.06 + 1.2 * d_goal) # slow down near the goal
        v = min(v, C.W_MAX / max(abs(kappa), 1e-6))
        return float(v), float(np.clip(v * kappa, -C.W_MAX, C.W_MAX)), False
