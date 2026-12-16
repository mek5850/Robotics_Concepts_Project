
import numpy as np
from scipy import ndimage
from . import config as C
class OccupancyGrid:
    def __init__(self, center_xy, half_size=C.GRID_HALF_SIZE, res=C.GRID_RES):
        self.res = res
        self.n = int(round(2 * half_size / res))
        self.origin = np.asarray(center_xy, float) - half_size  # world xy of cell (0, 0) corner
        self.logodds = np.zeros((self.n, self.n), np.float32) # indexed [iy, ix]
        self._steps = np.arange(0.0, C.LIDAR_MAX_RANGE, res * 0.7)

    def clear(self):
        self.logodds[:] = 0

    def integrate_scan(self, pose, ranges):
        hit = np.isfinite(ranges) & (ranges < C.LIDAR_MAX_RANGE)
        r = np.where(hit, ranges, C.LIDAR_MAX_RANGE)
        ang = pose[2] + C.LIDAR_ANGLES
        ca, sa = np.cos(ang), np.sin(ang)
        K = 3
        r_next = np.roll(r, -1)
        r_sub = np.repeat(np.minimum(r, r_next), K).reshape(-1, K)
        r_sub[:, 0] = r
        step = C.LIDAR_ANGLES[1] - C.LIDAR_ANGLES[0]
        a_sub = (ang[:, None] + step * np.arange(K)[None, :] / K).ravel()
        r_sub = r_sub.ravel()
        d = self._steps[None, :]
        free_mask = d < (r_sub[:, None] - self.res)                # stop one cell short of the hit
        fx = ((pose[0] + d * np.cos(a_sub)[:, None] - self.origin[0]) / self.res).astype(np.int64)
        fy = ((pose[1] + d * np.sin(a_sub)[:, None] - self.origin[1]) / self.res).astype(np.int64)
        free_mask &= (fx >= 0) & (fx < self.n) & (fy >= 0) & (fy < self.n)
        free = np.unique(fy[free_mask] * self.n + fx[free_mask])
        hx = ((pose[0] + r[hit] * ca[hit] - self.origin[0]) / self.res).astype(np.int64)
        hy = ((pose[1] + r[hit] * sa[hit] - self.origin[1]) / self.res).astype(np.int64)
        ok = (hx >= 0) & (hx < self.n) & (hy >= 0) & (hy < self.n)
        occ = np.unique(hy[ok] * self.n + hx[ok])
        free = np.setdiff1d(free, occ, assume_unique=True)
        flat = self.logodds.ravel()
        flat[free] += C.L_FREE
        flat[occ] += C.L_OCC
        np.clip(flat, -C.L_CLAMP, C.L_CLAMP, out=flat)

    @property
    def occupied(self):
        return self.logodds > C.L_OCC_THRESH

    @property
    def free(self):
        return self.logodds < C.L_FREE_THRESH

    @property
    def unknown(self):
        return ~(self.occupied | self.free)

    def nav_map(self, inflation=C.INFLATION, unknown_margin=C.UNKNOWN_MARGIN):
        nav = NavMap.from_occupancy(self.occupied, self.origin, self.res, inflation,
                                    known_free=self.free)
        # ignore 1-cell-wide unknown slivers, they are sensor noise rather than unexplored space
        unknown = ndimage.binary_opening(self.unknown, structure=np.ones((2, 2)))
        nav.trav &= ndimage.distance_transform_edt(~unknown) * self.res > unknown_margin
        return nav


class NavMap:
    """Boolean traversability raster shared by RRT*, A* and frontier search."""
    def __init__(self, traversable, origin, res):
        self.trav = traversable
        self.origin = np.asarray(origin, float)
        self.res = res
        self.ny, self.nx = traversable.shape
        self._free_xy = None

    @classmethod
    def from_occupancy(cls, occ, origin, res, inflation, known_free=None):
        dist = ndimage.distance_transform_edt(~occ) * res
        trav = dist > inflation
        if known_free is not None:
            trav &= known_free
        return cls(trav, origin, res)

    def to_cell(self, xy):
        ij = np.floor((np.asarray(xy) - self.origin) / self.res).astype(int)
        return ij[..., 0], ij[..., 1]                       # ix, iy

    def to_world(self, ix, iy):
        return np.stack([self.origin[0] + (np.asarray(ix) + 0.5) * self.res,
                         self.origin[1] + (np.asarray(iy) + 0.5) * self.res], axis=-1)

    def is_free(self, pts):
        ix, iy = self.to_cell(pts)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        out = np.zeros(ok.shape, bool)
        out[ok] = self.trav[iy[ok], ix[ok]]
        return out

    def segments_free(self, P, q): #Collision check the segments
        P = np.atleast_2d(P)
        L = np.linalg.norm(P - q, axis=1).max() if len(P) else 0.0
        n = max(2, int(np.ceil(L / (self.res * 0.5))) + 1)
        t = np.linspace(0, 1, n)[None, :, None]
        pts = P[:, None, :] + t * (np.asarray(q) - P)[:, None, :]
        return self.is_free(pts).all(axis=1)

    def segment_free(self, a, b):
        return bool(self.segments_free(np.asarray(a)[None], np.asarray(b))[0])

    def path_free(self, path):
        return all(self.segment_free(a, b) for a, b in zip(path[:-1], path[1:]))

    def free_xy(self):
        if self._free_xy is None:
            iy, ix = np.nonzero(self.trav)
            self._free_xy = self.to_world(ix, iy)
        return self._free_xy

    def nearest_free(self, xy): #Closest traversable cell centre to xy, xy itself if already free).
        if self.is_free(np.asarray(xy)):
            return np.asarray(xy, float)
        f = self.free_xy()
        if len(f) == 0:
            return None
        return f[np.argmin(np.sum((f - xy) ** 2, axis=1))]
