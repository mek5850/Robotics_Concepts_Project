#!/usr/bin/env python3
"""ME 556 project: autonomous exploration, mapping and planning in simulation.

Pipeline
  1. EXPLORE   frontier exploration; pose from EKF (wheel + IMU) + GraphSLAM
  2. MAP       final pose-graph optimisation with loop closures -> occupancy grid
  3. PLAN      RRT* on the robot's own map for five start/goal pairs (A* on the
               true map is the baseline)
  4. DRIVE     particle filter localisation + pure pursuit to each goal

Usage:  python run_project.py --world 1 [--gui] [--realtime] [--seed 0]
"""
import argparse
import json
import os
import time
import numpy as np
import matplotlib

from autonav import config as C
from autonav.astar import astar
from autonav.ekf import OdometryEKF
from autonav.frontier import find_frontier_goal
from autonav.graph_slam import GraphSLAM
from autonav.occupancy_grid import NavMap
from autonav.particle_filter import ParticleFilter
from autonav.pure_pursuit import PurePursuit
from autonav.rrt_star import rrt_star
from autonav.simulator import Simulator
from autonav.utils import between, path_length
from autonav.world import make_world

DT = 1.0 / C.CONTROL_HZ


class Agent:
    """The robot as the software sees it: commands in, noisy sensor data out."""

    def __init__(self, sim):
        self.sim = sim
        # the start pose defines the map frame, so it is known by construction
        self.ekf = OdometryEKF(sim.world.start_pose)
        self.v = self.w = 0.0
        self.k = 0
        self.last_scan = sim.read_lidar()
        # standard IMU start-up calibration: average the gyro for 2 s while standing still
        samples = []
        for _ in range(2 * C.CONTROL_HZ):
            sim.step(0.0, 0.0)
            samples.append(sim.read_gyro())
        self.ekf.gyro_bias = float(np.mean(samples))
        self.log = {"t": [], "true": [], "ekf": []}

    def tick(self, v_cmd, w_cmd):
        """One control period. Returns a new lidar scan every LIDAR_EVERY ticks."""
        v_cmd, w_cmd, brake = self._safety(v_cmd, w_cmd)
        a = C.A_MAX * (4.0 if brake else 1.0)
        self.v += np.clip(v_cmd - self.v, -a * DT, a * DT)
        self.w += np.clip(w_cmd - self.w, -C.ALPHA_MAX * DT, C.ALPHA_MAX * DT)
        self.sim.step(self.v, self.w)
        self.ekf.predict(DT)
        self.ekf.update_encoders(self.sim.read_encoders(), DT)
        self.ekf.update_gyro(self.sim.read_gyro())
        self.k += 1
        self.log["t"].append(self.sim.time)
        self.log["true"].append(self.sim.true_pose())        # logged for evaluation only
        self.log["ekf"].append(self.ekf.pose)
        if self.k % C.LIDAR_EVERY == 0:
            self.last_scan = self.sim.read_lidar()
            return self.last_scan
        return None

    def _safety(self, v, w):
        """Reactive lidar safety layer underneath the path tracker.

        * something closer than SAFETY_ESCAPE anywhere: the chassis corners could touch it
          while turning, so do not turn; creep straight away from it instead.
        * something close ahead: no forward motion (brake hard), turning is still allowed.
        """
        scan = self.last_scan
        k = int(np.argmin(scan))
        if scan[k] < C.SAFETY_ESCAPE:
            return (-0.08 if abs(C.LIDAR_ANGLES[k]) < np.pi / 2 else 0.08), 0.0, True
        a = np.abs(C.LIDAR_ANGLES)
        front = np.min(scan[a < np.radians(25)]) < C.SAFETY_FRONT + 0.5 * max(self.v, 0.0)
        side = np.min(scan[a < np.radians(85)]) < C.SAFETY_SIDE
        if v > 0 and (front or side):
            return 0.0, w, True
        return v, w, False

    def stop(self, ticks=20):
        for _ in range(ticks):
            self.tick(0.0, 0.0)


# --------------------------------------------------------------------------
def explore(agent, slam, rng, verbose=True):
    """Frontier exploration with online GraphSLAM. Ends by driving home."""
    sim = agent.sim
    slam.process_scan(agent.ekf.pose, agent.last_scan, sim.time, sim.true_pose())
    pp = PurePursuit()
    goal, blacklist, returning, stuck, retries = None, [], False, 0, 0
    home = slam.start_pose[:2].copy()
    n_plans = 0
    while sim.time < C.EXPLORE_MAX_TIME:
        pose = slam.current_pose(agent.ekf.pose)
        if goal is None:
            nav = slam.grid.nav_map()
            if not returning:
                goal, n_front = find_frontier_goal(slam.grid, nav, pose[:2], blacklist)
                if goal is None and blacklist and retries < 2:
                    blacklist, retries = [], retries + 1     # give skipped frontiers another try
                    continue
                if goal is None:
                    returning = True
                    if verbose:
                        print(f"  [t={sim.time:6.1f}s] no frontiers left -> returning to start")
            if returning:
                if np.linalg.norm(pose[:2] - home) < 0.15:
                    break
                goal = nav.nearest_free(home)
            start = nav.nearest_free(pose[:2])
            path = rrt_star(nav, start, goal, max_iter=C.EXPLORE_RRT_ITERS, rng=rng,
                            refine_iters=C.EXPLORE_RRT_REFINE)
            n_plans += 1
            if path is None:
                if returning:
                    break
                blacklist.append(goal); goal = None
                continue
            pp.set_path(np.vstack([pose[:2], path]))
            sim.draw_path(pp.path[::5])
            stuck = 0
            if verbose and not returning:
                print(f"  [t={sim.time:6.1f}s] {n_front:2d} frontier(s), driving to "
                      f"({goal[0]:5.2f}, {goal[1]:5.2f}), keyframes={len(slam.scans)}, "
                      f"loop closures={slam.n_loop_closures}")
        v, w, done = pp.control(pose)
        scan = agent.tick(v, w)
        stuck = stuck + 1 if abs(agent.v) < 0.02 and abs(agent.w) < 0.05 else 0
        if stuck > 3 * C.CONTROL_HZ:                         # not moving for 3 s -> replan
            if not returning:
                blacklist.append(goal)
            goal = None
            continue
        if scan is not None and slam.process_scan(agent.ekf.pose, scan, sim.time, sim.true_pose()):
            # the map changed: is the plan still valid / still useful?
            nav = slam.grid.nav_map()
            pose = slam.current_pose(agent.ekf.pose)
            rem = pp.remaining()
            rem = rem[np.linalg.norm(rem - pose[:2], axis=1) > 0.12]
            if len(rem) and not nav.is_free(rem).all():
                goal = None
            elif not returning and not _unknown_near(slam.grid, goal):
                goal = None                                  # frontier already observed
        if done and goal is not None:
            if returning:
                break
            if _unknown_near(slam.grid, goal):
                blacklist.append(goal)                       # cannot be resolved from here
            goal = None
    agent.stop()
    slam.process_scan(agent.ekf.pose, agent.last_scan, sim.time, sim.true_pose())
    return n_plans


def _unknown_near(grid, xy, radius=0.6):
    ix, iy = (int(v) for v in np.floor((xy - grid.origin) / grid.res))
    r = int(radius / grid.res)
    return bool(grid.unknown[max(iy - r, 0):iy + r + 1, max(ix - r, 0):ix + r + 1].sum() >= 4)


# --------------------------------------------------------------------------
def navigate(agent, pf, nav, goal, rng, timeout=240.0):
    """Plan with RRT* on the SLAM map and track the path with pure pursuit,
    using only the particle filter estimate for feedback."""
    sim = agent.sim
    est = pf.estimate()
    t0 = time.time()
    path = rrt_star(nav, nav.nearest_free(est[:2]), goal, rng=rng)
    plan_time = time.time() - t0
    if path is None:
        return None
    path = np.vstack([est[:2], path])
    sim.draw_path(path, color=(0, 0.3, 1))
    pp = PurePursuit()
    pp.set_path(path)
    driven, est_log = [], []
    odom_prev = agent.ekf.pose
    t_end = sim.time + timeout
    coll0 = sim.collision_events
    while sim.time < t_end:
        v, w, done = pp.control(pf.estimate())
        if done:
            break
        scan = agent.tick(v, w)
        odom = agent.ekf.pose
        pf.predict(between(odom_prev, odom))
        odom_prev = odom
        if scan is not None:
            pf.update(scan)
        driven.append(sim.true_pose()[:2]); est_log.append(pf.estimate()[:2])
    for _ in range(20):                                      # brake and settle
        agent.tick(0.0, 0.0)
        odom = agent.ekf.pose
        pf.predict(between(odom_prev, odom)); odom_prev = odom
    driven.append(sim.true_pose()[:2])
    return {"rrt": path, "driven": np.array(driven), "plan_time": plan_time,
            "collisions": sim.collision_events - coll0,
            "loc_rms": float(np.sqrt(np.mean(np.sum(
                (np.array(est_log) - np.array(driven[:-1])) ** 2, axis=1)))) if est_log else 0.0}


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--world", type=int, default=1, choices=[1, 2])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gui", action="store_true", help="open the PyBullet 3D window")
    ap.add_argument("--realtime", action="store_true", help="with --gui: run at real-time speed")
    ap.add_argument("--no-loop-closure", action="store_true", help="ablation: disable loop closure")
    ap.add_argument("--ekf-only", action="store_true",
                    help="fallback from the proposal: build the map from EKF poses only")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if not args.gui:
        matplotlib.use("Agg")
    from autonav import plotting

    rng = np.random.default_rng(args.seed)
    world = make_world(args.world)
    out = os.path.join(args.out, world.name)
    os.makedirs(out, exist_ok=True)
    sim = Simulator(world, gui=args.gui, realtime=args.realtime, seed=args.seed)
    agent = Agent(sim)
    slam = GraphSLAM(world.start_pose, use_scan_matching=not args.ekf_only,
                     use_loop_closure=not (args.no_loop_closure or args.ekf_only))
    wall0 = time.time()

    # ---------------- 1. explore + SLAM ----------------
    print(f"=== {world.name}: {world.width:.1f} m x {world.height:.1f} m maze, seed {args.seed} ===")
    print("[1/4] Frontier exploration with online GraphSLAM")
    n_plans = explore(agent, slam, rng)
    t_explore = sim.time
    coll_explore = sim.collision_events

    # ---------------- 2. final optimisation + evaluation ----------------
    print("[2/4] Final pose-graph optimisation and map rebuild")
    slam.finalize()
    X_noloop = slam.graph.optimize(max_iter=50, kinds={"odom", "scan"}, in_place=False)
    X_ekf = np.array(slam.kf_odom)
    rms = {"slam": slam.rms_error(), "noloop": slam.rms_error(X_noloop), "ekf": slam.rms_error(X_ekf)}
    n_edges = {k: sum(e[4] == k for e in slam.graph.edges) for k in ("odom", "scan", "loop")}
    print(f"      keyframes={len(slam.scans)}  edges={n_edges}  rejected closures={slam.n_rejected}")
    print(f"      trajectory RMS error:  EKF only {rms['ekf']:.3f} m | "
          f"no loop closure {rms['noloop']:.3f} m | GraphSLAM {rms['slam']:.3f} m")
    tag = f"{world.name} (seed {args.seed})"
    plotting.plot_map(os.path.join(out, "map_and_trajectory.png"), world, slam, agent.log,
                      f"SLAM map vs ground truth - {tag}")
    plotting.plot_errors(os.path.join(out, "trajectory_error.png"), slam, X_noloop, X_ekf, rms,
                         f"Trajectory error during exploration - {tag}")

    # ---------------- 3 + 4. plan with RRT*, localise with PF, drive ----------------
    print("[3/4] RRT* planning on the SLAM map   [4/4] particle filter + pure pursuit")
    nav = slam.grid.nav_map()
    occ_true, origin_true = world.true_occupancy(C.GRID_RES)
    nav_true = NavMap.from_occupancy(occ_true, origin_true, C.GRID_RES, C.INFLATION)
    pf = ParticleFilter(slam.grid, slam.current_pose(agent.ekf.pose), rng)
    pf.update(agent.last_scan)
    legs = []
    for k, goal in enumerate(world.goals):
        true_start = sim.true_pose()[:2]
        pa = astar(nav_true, true_start, goal)
        leg = navigate(agent, pf, nav, goal, rng)
        if leg is None:
            print(f"      pair {k + 1}: RRT* found no path"); continue
        leg.update(goal=goal, astar=pa, len_astar=path_length(pa), len_rrt=path_length(leg["rrt"]),
                   goal_error=float(np.linalg.norm(sim.true_pose()[:2] - goal)))
        leg["ratio"] = leg["len_rrt"] / leg["len_astar"]
        legs.append(leg)
        print(f"      pair {k + 1}: A* {leg['len_astar']:6.2f} m | RRT* {leg['len_rrt']:6.2f} m "
              f"({100 * (leg['ratio'] - 1):+5.1f}%) | goal error {leg['goal_error']:.3f} m | "
              f"collisions {leg['collisions']} | PF RMS {leg['loc_rms']:.3f} m")
    plotting.plot_paths(os.path.join(out, "paths.png"), world, slam, legs,
                        f"RRT* on SLAM map vs A* on true map - {tag}")

    # ---------------- summary ----------------
    c1 = rms["slam"] <= 0.15
    c2 = len(legs) == 5 and all(l["ratio"] <= 1.10 for l in legs)
    c3 = len(legs) == 5 and all(l["goal_error"] <= 0.20 for l in legs) and sim.collision_events == 0
    print("\n================ SUCCESS CRITERIA ================")
    print(f" 1. SLAM trajectory RMS <= 0.15 m          : {rms['slam']:.3f} m   {'PASS' if c1 else 'FAIL'}")
    print(f" 2. RRT* within 10% of A* (5 pairs)        : worst "
          f"{100 * (max([l['ratio'] for l in legs], default=np.nan) - 1):+.1f}%   {'PASS' if c2 else 'FAIL'}")
    print(f" 3. goals within 0.2 m, zero collisions    : worst "
          f"{max([l['goal_error'] for l in legs], default=np.nan):.3f} m, {sim.collision_events} collisions   "
          f"{'PASS' if c3 else 'FAIL'}")
    print(f" simulated time {sim.time:.0f} s (exploration {t_explore:.0f} s), "
          f"wall time {time.time() - wall0:.0f} s, exploration plans {n_plans}")
    metrics = {
        "world": world.name, "seed": args.seed,
        "mode": "ekf-only" if args.ekf_only else "no-loop-closure" if args.no_loop_closure else "graphslam",
        "exploration_time_s": t_explore, "keyframes": len(slam.scans), "edges": n_edges,
        "rejected_loop_closures": slam.n_rejected, "rms_error_m": rms,
        "collisions_exploration": coll_explore, "collisions_total": sim.collision_events,
        "pairs": [{k: (float(v) if np.isscalar(v) else np.asarray(v).round(3).tolist())
                   for k, v in l.items() if k in ("goal", "len_astar", "len_rrt", "ratio",
                                                   "goal_error", "collisions", "loc_rms", "plan_time")}
                  for l in legs],
        "criteria_pass": {"slam_rms": bool(c1), "rrt_vs_astar": bool(c2), "goals_no_collision": bool(c3)},
    }
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f" figures + metrics.json written to {out}/")
    if args.gui:
        input("Press Enter to close the simulator...")
    sim.close()


if __name__ == "__main__":
    main()
