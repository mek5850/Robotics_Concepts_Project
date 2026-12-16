#!/usr/bin/env python3
"""Record a demo video of the full pipeline (no screen recorder needed).

Left : PyBullet 3D chase camera (software renderer, works headless).
Right: the robot's own SLAM map as it is built, estimated vs true pose,
       current plan, and the particle cloud during the navigation phase.

Usage:  python make_video.py --world 1 [--seed 0] [--every 6] [--fps 30]
Output: results/<world>/demo.mp4   (needs: pip install imageio-ffmpeg)
"""
import argparse
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import shutil

# Use ffmpeg from the system if it is installed, otherwise the copy that
# `pip install imageio-ffmpeg` downloads (no separate Windows install needed).
if shutil.which("ffmpeg") is None:
    try:
        import imageio_ffmpeg
        matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        sys.exit("ffmpeg not found. Run:  pip install imageio-ffmpeg")
import pybullet as p

import run_project as R
from autonav import config as C
from autonav.simulator import Simulator
from autonav.world import make_world

S = {"phase": "Exploring (frontier exploration + online GraphSLAM)", "agent": None,
     "slam": None, "pf": None, "plan": None, "goal_k": 0, "goals_done": []}


# ---- capture the objects run_project.main() creates ----
class Agent(R.Agent):
    def __init__(self, sim):
        super().__init__(sim); S["agent"] = self


class GraphSLAM(R.GraphSLAM):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); S["slam"] = self

    def finalize(self):
        S["phase"] = "Final pose-graph optimisation"
        super().finalize()


class ParticleFilter(R.ParticleFilter):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); S["pf"] = self


R.Agent, R.GraphSLAM, R.ParticleFilter = Agent, GraphSLAM, ParticleFilter
_navigate = R.navigate


def navigate(agent, pf, nav, goal, rng, **k):
    S["goal_k"] += 1
    S["phase"] = f"Goal {S['goal_k']}/5: RRT* on SLAM map, particle filter + pure pursuit"
    out = _navigate(agent, pf, nav, goal, rng, **k)
    S["goals_done"].append(np.asarray(goal))
    return out


R.navigate = navigate
_draw = Simulator.draw_path


def draw_path(self, path, color=(0, 0.7, 0)):
    S["plan"] = np.asarray(path)
    _draw(self, path, color)


Simulator.draw_path = draw_path


# ---- video ----
class Recorder:
    def __init__(self, world, path, fps, every):
        self.world, self.every, self.tick = world, every, 0
        self.fig = plt.figure(figsize=(16, 9), dpi=80)
        self.ax3d = self.fig.add_axes([0.01, 0.12, 0.48, 0.76])
        self.ax = self.fig.add_axes([0.53, 0.14, 0.45, 0.74])
        self.ax3d.axis("off")
        self.im3d = self.ax3d.imshow(np.zeros((360, 480, 3), np.uint8))
        self.ax3d.set_title("PyBullet simulation (chase camera)")
        self.title = self.fig.suptitle("", fontsize=17, fontweight="bold")
        self.info = self.fig.text(0.5, 0.015, "", ha="center", fontsize=12)
        a = self.ax
        self.im = a.imshow(np.full((10, 10), 0.6), origin="lower", cmap="gray", vmin=0, vmax=1,
                           interpolation="nearest")
        a.set_xlim(-0.6, world.width + 0.6); a.set_ylim(-0.6, world.height + 0.6)
        a.set_aspect("equal"); a.set_title("What the robot knows: its own SLAM map")
        a.set_xlabel("x (m)"); a.set_ylabel("y (m)")
        self.l_true, = a.plot([], [], color="#222222", lw=1.2, label="true path")
        self.l_plan, = a.plot([], [], color="#1f77b4", lw=2, label="current plan (RRT*)")
        self.parts = a.scatter([], [], s=2, color="#2ca02c", alpha=0.5, label="particles")
        self.p_est, = a.plot([], [], "o", color="#d95f02", ms=9, label="estimated pose")
        self.head, = a.plot([], [], color="#d95f02", lw=2.5)
        self.goals, = a.plot([], [], "*", color="#cc0000", ms=16, label="goals")
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=5, fontsize=10, frameon=False)
        self.writer = FFMpegWriter(fps=fps, bitrate=4000)
        self.writer.setup(self.fig, path, dpi=80)

    def camera(self, sim):
        x, y, th = sim.true_pose()
        h = np.array([np.cos(th), np.sin(th)])
        eye = [x - 1.3 * h[0], y - 1.3 * h[1], 1.4]
        tgt = [x + 0.6 * h[0], y + 0.6 * h[1], 0.0]
        view = p.computeViewMatrix(eye, tgt, [0, 0, 1])
        proj = p.computeProjectionMatrixFOV(70, 480 / 360, 0.05, 30)
        img = p.getCameraImage(480, 360, view, proj, renderer=p.ER_TINY_RENDERER)[2]
        return np.reshape(img, (360, 480, 4))[:, :, :3].astype(np.uint8)

    def frame(self, sim):
        self.tick += 1
        if self.tick % self.every:
            return
        slam, agent = S["slam"], S["agent"]
        if slam is None or agent is None:
            return
        g = slam.grid
        img = np.full(g.logodds.shape, 0.6); img[g.free] = 1.0; img[g.occupied] = 0.0
        x0, y0 = g.origin
        self.im.set_data(img); self.im.set_extent([x0, x0 + g.n * g.res, y0, y0 + g.n * g.res])
        T = np.array(agent.log["true"])
        self.l_true.set_data(T[:, 0], T[:, 1])
        nav_phase = S["pf"] is not None and S["goal_k"] > 0
        est = S["pf"].estimate() if nav_phase else slam.current_pose(agent.ekf.pose)
        self.p_est.set_data([est[0]], [est[1]])
        self.head.set_data([est[0], est[0] + 0.4 * np.cos(est[2])],
                           [est[1], est[1] + 0.4 * np.sin(est[2])])
        plan = S["plan"]
        self.l_plan.set_data(*(plan.T if plan is not None else ([], [])))
        self.parts.set_offsets(S["pf"].p[:, :2] if nav_phase else np.zeros((0, 2)))
        G = self.world.goals[:S["goal_k"]] if nav_phase else np.zeros((0, 2))
        self.goals.set_data(G[:, 0], G[:, 1])
        self.im3d.set_data(self.camera(sim))
        err = np.linalg.norm(est[:2] - sim.true_pose()[:2])
        self.title.set_text(S["phase"])
        self.info.set_text(f"sim time {sim.time:6.1f} s   |   keyframes {len(slam.scans)}   |   "
                           f"loop closures {slam.n_loop_closures}   |   pose error {err:.3f} m   |   "
                           f"collisions {sim.collision_events}")
        self.writer.grab_frame()

    def close(self):
        self.writer.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", type=int, default=1, choices=[1, 2])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=6, help="record every N control ticks (6 = 5 fps sim)")
    ap.add_argument("--fps", type=int, default=30, help="video fps (30 with --every 6 = 6x speed)")
    a = ap.parse_args()
    world = make_world(a.world)
    out = f"results/{world.name}/demo.mp4"
    import os; os.makedirs(os.path.dirname(out), exist_ok=True)
    rec = None
    _step = Simulator.step

    def step(self, v, w):
        nonlocal rec
        _step(self, v, w)
        if rec is None:
            rec = Recorder(self.world, out, a.fps, a.every)
        rec.frame(self)

    Simulator.step = step
    sys.argv = ["run_project.py", "--world", str(a.world), "--seed", str(a.seed)]
    try:
        R.main()
    finally:
        if rec is not None:
            rec.close()
            print(f"video written to {out}")


if __name__ == "__main__":
    main()
