import numpy as np
from scipy import ndimage
from . import config as C
from .utils import wrap

class ParticleFilter:
    def __init__(self, grid, pose0, rng, n=C.PF_PARTICLES, init_sigma=(0.08, 0.08, 0.05)):
        self.rng = rng
        self.n = n
        self.res, self.origin, self.size = grid.res, grid.origin.copy(), grid.n
        # distance (m) from every cell to the nearest occupied cell
        self.dist = ndimage.distance_transform_edt(~grid.occupied).astype(np.float32) * grid.res
        self.p = np.array(pose0) + rng.normal(0, init_sigma, (n, 3))
        self.w = np.full(n, 1.0 / n)
        self.beams = np.arange(0, C.LIDAR_BEAMS, C.LIDAR_BEAMS // C.PF_BEAMS)

    def predict(self, delta): #delta = odometry increment (dx, dy, dtheta) in the robot frame."""
        dist, rot = np.hypot(delta[0], delta[1]), abs(delta[2])
        sig_xy = 0.002 + 0.10 * dist + 0.01 * rot
        sig_th = 0.002 + 0.10 * rot + 0.05 * dist
        d = delta + self.rng.normal(0, [sig_xy, sig_xy, sig_th], (self.n, 3))
        c, s = np.cos(self.p[:, 2]), np.sin(self.p[:, 2])
        self.p[:, 0] += c * d[:, 0] - s * d[:, 1]
        self.p[:, 1] += s * d[:, 0] + c * d[:, 1]
        self.p[:, 2] = wrap(self.p[:, 2] + d[:, 2])

    def update(self, ranges):
        r = ranges[self.beams]
        ok = np.isfinite(r) & (r < C.LIDAR_MAX_RANGE)
        if ok.sum() < 5:
            return
        r, a = r[ok], C.LIDAR_ANGLES[self.beams][ok]
        ang = self.p[:, 2:3] + a[None, :]
        ex = self.p[:, 0:1] + r[None, :] * np.cos(ang)
        ey = self.p[:, 1:2] + r[None, :] * np.sin(ang)
        ix = np.clip(((ex - self.origin[0]) / self.res).astype(int), 0, self.size - 1)
        iy = np.clip(((ey - self.origin[1]) / self.res).astype(int), 0, self.size - 1)
        d = np.minimum(self.dist[iy, ix], 0.5)
        logw = np.sum(np.log(np.exp(-0.5 * (d / C.PF_SIGMA) ** 2) + 0.05), axis=1) * 0.3
        w = self.w * np.exp(logw - logw.max())
        self.w = w / w.sum()
        if 1.0 / np.sum(self.w ** 2) < 0.5 * self.n:
            self._resample()

    def _resample(self):
        pos = (self.rng.random() + np.arange(self.n)) / self.n
        idx = np.minimum(np.searchsorted(np.cumsum(self.w), pos), self.n - 1)
        self.p = self.p[idx] + self.rng.normal(0, [0.003, 0.003, 0.002], (self.n, 3))
        self.w = np.full(self.n, 1.0 / self.n)

    def estimate(self):
        x, y = self.w @ self.p[:, 0], self.w @ self.p[:, 1]
        th = np.arctan2(self.w @ np.sin(self.p[:, 2]), self.w @ np.cos(self.p[:, 2]))
        return np.array([x, y, th])
