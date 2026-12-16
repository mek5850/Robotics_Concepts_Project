"""RRT* on the inflated occupancy grid (own implementation)."""
import numpy as np
from . import config as C
from .utils import path_length


def rrt_star(nav, start, goal, max_iter=C.RRT_ITERS, rng=None, step=C.RRT_STEP,
             radius=C.RRT_RADIUS, goal_bias=C.RRT_GOAL_BIAS, return_tree=False,
             refine_iters=None):
    rng = rng or np.random.default_rng()
    start = np.asarray(start, float); goal = np.asarray(goal, float)
    free = nav.free_xy()
    if len(free) == 0 or not nav.is_free(goal) or not nav.is_free(start):
        return (None, None) if return_tree else None

    cap = max_iter + 2
    pts = np.zeros((cap, 2)); pts[0] = start
    parent = -np.ones(cap, int)
    cost = np.zeros(cap)
    children = [[] for _ in range(cap)]
    n = 1
    goal_idx = -1 #index of the goal node once connected
    c_best = np.inf
    c_min = np.linalg.norm(goal - start)
    first_solution_it = None

    def set_parent(child, new_parent, new_cost):
        if parent[child] >= 0:
            children[parent[child]].remove(child)
        parent[child] = new_parent
        children[new_parent].append(child)
        delta = new_cost - cost[child]
        stack = [child]
        while stack:                    # propagate the cost change down the subtree
            k = stack.pop()
            cost[k] += delta
            stack.extend(children[k])

    for it in range(max_iter):# sample
        if goal_idx < 0 and rng.random() < goal_bias:
            x_rand = goal
        else:
            for _ in range(20):
                x_rand = free[rng.integers(len(free))] + rng.uniform(-0.5, 0.5, 2) * nav.res # we need to only keep samples that could improve the solution
                if not np.isfinite(c_best) or \
                        np.linalg.norm(x_rand - start) + np.linalg.norm(x_rand - goal) < c_best:
                    break
        # nearest + steer
        d = np.linalg.norm(pts[:n] - x_rand, axis=1)
        i_near = int(np.argmin(d))
        if d[i_near] < 1e-6:
            continue
        x_new = pts[i_near] + (x_rand - pts[i_near]) * min(1.0, step / d[i_near])
        if not nav.segment_free(pts[i_near], x_new):
            continue
        d_new = np.linalg.norm(pts[:n] - x_new, axis=1)
        near = np.nonzero(d_new <= radius)[0]
        ok = nav.segments_free(pts[near], x_new)
        near, dn = near[ok], d_new[near][ok]
        if len(near) == 0:
            continue
        cand = cost[near] + dn
        b = int(np.argmin(cand))
        new = n
        pts[new] = x_new; cost[new] = cand[b]; parent[new] = near[b]
        children[near[b]].append(new)
        n += 1
        better = cost[new] + dn < cost[near] - 1e-9
        for k, dk in zip(near[better], dn[better]):
            if k != 0 and k != goal_idx:
                set_parent(int(k), new, cost[new] + dk)
        dg = np.linalg.norm(x_new - goal)
        if dg <= radius and cost[new] + dg < c_best - 1e-9 and nav.segment_free(x_new, goal):
            if goal_idx < 0:
                goal_idx = n
                pts[goal_idx] = goal; cost[goal_idx] = cost[new] + dg; parent[goal_idx] = new
                children[new].append(goal_idx)
                n += 1
            else:
                set_parent(goal_idx, new, cost[new] + dg)
        if goal_idx >= 0:
            c_best = cost[goal_idx]
            if first_solution_it is None:
                first_solution_it = it
            if c_best < 1.001 * c_min:
                break
            if refine_iters is not None and it - first_solution_it >= refine_iters:
                break

    tree = (pts[:n].copy(), parent[:n].copy())
    if goal_idx < 0:
        return (None, tree) if return_tree else None
    path = [goal_idx]
    while parent[path[-1]] >= 0:
        path.append(parent[path[-1]])
    path = shortcut(nav, pts[path[::-1]])
    return (path, tree) if return_tree else path


def shortcut(nav, path): #Greedy pruning repeated until the length stops improving
    path = np.asarray(path)
    for _ in range(5):
        before = path_length(path)
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            while j > i + 1 and not nav.segment_free(path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        path = np.array(out)
        if path_length(path) > before - 1e-3:
            break
        mids = (path[:-1] + path[1:]) / 2
        dense = np.empty((2 * len(path) - 1, 2))
        dense[0::2], dense[1::2] = path, mids
        path = dense
    return path
