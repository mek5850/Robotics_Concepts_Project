"""Point-to-line ICP scan matcher (own implementation, SciPy only for the k-d tree)."""
import numpy as np
from scipy.spatial import cKDTree
from . import config as C
from .utils import transform_points, wrap


class Scan:
    """A lidar scan as a local-frame point cloud with surface normals."""
    def __init__(self, ranges):
        ok = np.isfinite(ranges) & (ranges < C.LIDAR_MAX_RANGE) & (ranges > 0.05)
        a = C.LIDAR_ANGLES[ok]
        pts = np.column_stack([ranges[ok] * np.cos(a), ranges[ok] * np.sin(a)])
        self.ranges = ranges
        self.pts, self.normals = self._with_normals(pts)
        self.tree = cKDTree(self.pts) if len(self.pts) else None

    @staticmethod
    def _with_normals(pts, k=7, radius=0.30):
        if len(pts) < k:
            return np.zeros((0, 2)), np.zeros((0, 2))
        d, idx = cKDTree(pts).query(pts, k=k)
        nb = pts[idx] # (N, k, 2)
        w = (d < radius)[..., None]
        cnt = w.sum(axis=1)
        mean = (nb * w).sum(axis=1) / np.maximum(cnt, 1)
        dev = (nb - mean[:, None, :]) * w
        cov = np.einsum("nki,nkj->nij", dev, dev)
        evals, evecs = np.linalg.eigh(cov)
        normals = evecs[:, :, 0]  # smallest eigenvalue direction keep points on a locally straight surface with enough support
        good = (cnt[:, 0] >= 4) & (evals[:, 0] < 0.2 * evals[:, 1] + 1e-9)
        return pts[good], normals[good]


def icp(src, tgt, init, max_dist=0.4, max_iter=40):
    pose = np.array(init, float)
    if src.tree is None or tgt.tree is None or len(src.pts) < 30 or len(tgt.pts) < 30:
        return pose, np.zeros((3, 3)), 0.0, np.inf
    prior = np.diag([1.0, 1.0, 1.0]) * 1e-3 * len(src.pts)   # weak pull to the initial guess
    md = max_dist
    H = np.eye(3)
    for _ in range(max_iter):
        p = transform_points(pose, src.pts)
        d, idx = tgt.tree.query(p, distance_upper_bound=md)
        m = np.isfinite(d)
        if m.sum() < 30:
            return pose, np.zeros((3, 3)), 0.0, np.inf
        n = tgt.normals[idx[m]]
        r = np.sum(n * (p[m] - tgt.pts[idx[m]]), axis=1)
        c, s = np.cos(pose[2]), np.sin(pose[2])
        sx, sy = src.pts[m, 0], src.pts[m, 1]
        dth = n[:, 0] * (-s * sx - c * sy) + n[:, 1] * (c * sx - s * sy)
        J = np.column_stack([n[:, 0], n[:, 1], dth])
        H = J.T @ J
        g = J.T @ r + prior @ (pose - init)
        delta = -np.linalg.solve(H + prior, g)
        pose = pose + delta
        pose[2] = wrap(pose[2])
        md = max(0.15, md * 0.85)
        if np.linalg.norm(delta[:2]) < 1e-4 and abs(delta[2]) < 1e-4:
            break
    p = transform_points(pose, src.pts)
    d, idx = tgt.tree.query(p)
    inl = d < 0.10
    fitness = float(inl.mean())
    if inl.sum() < 30:
        return pose, np.zeros((3, 3)), fitness, np.inf
    r = np.sum(tgt.normals[idx[inl]] * (p[inl] - tgt.pts[idx[inl]]), axis=1)
    rmse = float(np.sqrt(np.mean(r ** 2)))
    info = H / C.ICP_SIGMA ** 2
    return pose, info, fitness, rmse
