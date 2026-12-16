"""Frontier exploratio where should the robot drive next?"""
import numpy as np
from scipy import ndimage
from . import config as C
from .astar import cost_to_go


def find_frontier_goal(grid, nav, robot_xy, blacklist=()):
    """Pick the cheapestto reach frontier. """
    free, unknown = grid.free, grid.unknown
    nb_unknown = np.zeros_like(unknown)
    nb_unknown[1:, :] |= unknown[:-1, :]; nb_unknown[:-1, :] |= unknown[1:, :]
    nb_unknown[:, 1:] |= unknown[:, :-1]; nb_unknown[:, :-1] |= unknown[:, 1:]
    frontier = free & nb_unknown
    labels, k = ndimage.label(frontier, structure=np.ones((3, 3)))
    if k == 0:
        return None, 0
    sizes = ndimage.sum(frontier, labels, index=np.arange(1, k + 1))
    dist = cost_to_go(nav, robot_xy)
    reach = np.isfinite(dist)
    grow = int(round(0.45 / grid.res))
    best, best_cost, n_valid = None, np.inf, 0
    slices = ndimage.find_objects(labels)
    for lab in range(1, k + 1):
        if sizes[lab - 1] < C.FRONTIER_MIN_CELLS:
            continue
        sl = slices[lab - 1]
        y0, y1 = max(sl[0].start - grow, 0), min(sl[0].stop + grow, grid.n)
        x0, x1 = max(sl[1].start - grow, 0), min(sl[1].stop + grow, grid.n)
        near = ndimage.binary_dilation(labels[y0:y1, x0:x1] == lab, iterations=grow)
        near &= reach[y0:y1, x0:x1]
        if not near.any():
            continue
        # goal = reachable cell closest to the cluster centroid (drive to its middle not to its nearest edge), cost = driving distance to that cell
        cy, cx = ndimage.center_of_mass(labels[y0:y1, x0:x1] == lab)
        ys, xs = np.nonzero(near)
        k_best = np.argmin((ys - cy) ** 2 + (xs - cx) ** 2)
        iy, ix = ys[k_best], xs[k_best]
        sub = dist[y0:y1, x0:x1]
        xy = nav.to_world(ix + x0, iy + y0)
        if any(np.linalg.norm(xy - b) < 0.3 for b in blacklist):
            continue
        n_valid += 1
        if sub[iy, ix] < best_cost:
            best, best_cost = xy, sub[iy, ix]
    return best, n_valid
