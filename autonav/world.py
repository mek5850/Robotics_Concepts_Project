
from collections import deque
import numpy as np
WALL_T = 0.12
WALL_H = 0.50

class World:
    def __init__(self, name, nx, ny, cell, seed, n_loops, goal_cells):
        self.name, self.nx, self.ny, self.cell = name, nx, ny, cell
        self.width, self.height = nx * cell, ny * cell
        rng = np.random.default_rng(seed)
        self.h = np.ones((nx, ny + 1), bool)
        self.v = np.ones((nx + 1, ny), bool)
        self._carve(rng)
        self._braid(rng, n_loops)
        self.start_pose = np.array([0.5 * cell, 0.5 * cell, self._open_heading(0, 0)])
        self.goals = np.array([[(i + 0.5) * cell, (j + 0.5) * cell] for i, j in goal_cells])
        self.walls = self._wall_boxes()

    def _neighbors(self, i, j):
        if i > 0:            yield i - 1, j, self.v, (i, j)
        if i < self.nx - 1:  yield i + 1, j, self.v, (i + 1, j)
        if j > 0:            yield i, j - 1, self.h, (i, j)
        if j < self.ny - 1:  yield i, j + 1, self.h, (i, j + 1)

    def _carve(self, rng):
        seen = np.zeros((self.nx, self.ny), bool)
        stack = [(0, 0)]
        seen[0, 0] = True
        while stack:
            i, j = stack[-1]
            opts = [n for n in self._neighbors(i, j) if not seen[n[0], n[1]]]
            if not opts:
                stack.pop()
                continue
            ni, nj, arr, idx = opts[rng.integers(len(opts))]
            arr[idx] = False
            seen[ni, nj] = True
            stack.append((ni, nj))

    def _maze_dist(self, src):
        d = -np.ones((self.nx, self.ny), int)
        d[src] = 0
        q = deque([src])
        while q:
            i, j = q.popleft()
            for ni, nj, arr, idx in self._neighbors(i, j):
                if not arr[idx] and d[ni, nj] < 0:
                    d[ni, nj] = d[i, j] + 1
                    q.append((ni, nj))
        return d

    def _braid(self, rng, n_loops):
        for _ in range(n_loops):
            cands = []
            for i in range(self.nx):
                for j in range(self.ny):
                    d = self._maze_dist((i, j))
                    for ni, nj, arr, idx in self._neighbors(i, j):
                        if arr[idx] and d[ni, nj] >= 8:
                            cands.append((arr is self.h, idx))
            if not cands:
                break
            is_h, idx = cands[rng.integers(len(cands))]
            (self.h if is_h else self.v)[idx] = False

    def _open_heading(self, i, j):
        if not self.v[i + 1, j]: return 0.0
        if not self.h[i, j + 1]: return np.pi / 2
        return 0.0

    def _wall_boxes(self):
        c, t = self.cell, WALL_T
        boxes = []
        for i in range(self.nx):
            for j in range(self.ny + 1):
                if self.h[i, j]:
                    boxes.append(((i + 0.5) * c, j * c, c / 2 + t / 2, t / 2))
        for i in range(self.nx + 1):
            for j in range(self.ny):
                if self.v[i, j]:
                    boxes.append((i * c, (j + 0.5) * c, t / 2, c / 2 + t / 2))
        return boxes

    def true_occupancy(self, res):
        margin = 0.5
        origin = np.array([-margin, -margin])
        nx = int(round((self.width + 2 * margin) / res))
        ny = int(round((self.height + 2 * margin) / res))
        xs = origin[0] + (np.arange(nx) + 0.5) * res
        ys = origin[1] + (np.arange(ny) + 0.5) * res
        X, Y = np.meshgrid(xs, ys)
        occ = np.zeros((ny, nx), bool)
        for cx, cy, hx, hy in self.walls:
            occ |= (np.abs(X - cx) <= hx + res / 2) & (np.abs(Y - cy) <= hy + res / 2)
        occ |= (X < 0) | (X > self.width) | (Y < 0) | (Y > self.height)
        return occ, origin

def make_world(which):
    if which == 1:
        return World("world1", nx=6, ny=5, cell=1.5, seed=3, n_loops=2,
                     goal_cells=[(5, 4), (0, 4), (5, 0), (2, 2), (0, 2)])
    if which == 2:
        return World("world2", nx=7, ny=6, cell=1.5, seed=11, n_loops=3,
                     goal_cells=[(6, 5), (0, 5), (6, 0), (3, 3), (1, 2)])
    raise ValueError("world must be 1 or 2")
