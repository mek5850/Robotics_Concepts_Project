#matlab plots for the vid
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

C_TRUE, C_SLAM, C_EKF, C_LOOP = "#222222", "#1f77b4", "#d95f02", "#2ca02c"

def _show_grid(ax, grid, world):
    img = np.full(grid.logodds.shape, 0.6)
    img[grid.free] = 1.0
    img[grid.occupied] = 0.0
    x0, y0 = grid.origin
    ext = [x0, x0 + grid.n * grid.res, y0, y0 + grid.n * grid.res]
    ax.imshow(img, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax.set_xlim(-0.6, world.width + 0.6); ax.set_ylim(-0.6, world.height + 0.6)
    ax.set_aspect("equal"); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")

def _true_walls(ax, world):
    for k, (cx, cy, hx, hy) in enumerate(world.walls):
        ax.add_patch(Rectangle((cx - hx, cy - hy), 2 * hx, 2 * hy, fill=False, ec="#cc0000",
                               lw=0.6, label="true walls" if k == 0 else None))

def plot_map(path, world, slam, log, title):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    _show_grid(ax, slam.grid, world)
    _true_walls(ax, world)
    X = slam.trajectory()
    first = True
    for i, j, _, _, kind in slam.graph.edges:
        if kind == "loop":
            ax.plot(X[[i, j], 0], X[[i, j], 1], color=C_LOOP, lw=1.0, alpha=0.8,
                    label="loop closures" if first else None)
            first = False
    T, E = np.array(log["true"]), np.array(log["ekf"])
    ax.plot(T[:, 0], T[:, 1], color=C_TRUE, lw=1.6, label="ground truth")
    ax.plot(E[:, 0], E[:, 1], color=C_EKF, lw=1.2, ls="--", label="EKF odometry (wheel + IMU)")
    ax.plot(X[:, 0], X[:, 1], color=C_SLAM, lw=1.2, marker=".", ms=3, label="GraphSLAM keyframes")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=3, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_errors(path, slam, X_noloop, X_ekf_kf, rms, title):
    T = np.array(slam.kf_true); t = np.array(slam.kf_time)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for X, c, name, key in [(X_ekf_kf, C_EKF, "EKF odometry only", "ekf"),
                            (X_noloop, "#7570b3", "pose graph, no loop closure", "noloop"),
                            (slam.trajectory(), C_SLAM, "GraphSLAM with loop closure", "slam")]:
        e = np.linalg.norm(X[:, :2] - T[:, :2], axis=1)
        ax.plot(t, e, color=c, lw=1.6, label=f"{name}  (RMS {rms[key]:.3f} m)")
    ax.axhline(0.15, color="#cc0000", lw=1, ls=":", label="0.15 m target")
    ax.set_xlabel("simulated time (s)"); ax.set_ylabel("position error (m)")
    ax.set_title(title); ax.grid(alpha=0.3); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_paths(path, world, slam, legs, title):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    _show_grid(ax, slam.grid, world)
    for k, leg in enumerate(legs):
        lab = k == 0
        ax.plot(leg["astar"][:, 0], leg["astar"][:, 1], color=C_EKF, lw=1.4, ls="--",
                label="A* on true map (baseline)" if lab else None)
        ax.plot(leg["rrt"][:, 0], leg["rrt"][:, 1], color=C_SLAM, lw=1.8,
                label="RRT* on SLAM map" if lab else None)
        d = np.array(leg["driven"])
        ax.plot(d[:, 0], d[:, 1], color=C_TRUE, lw=1.0, alpha=0.8,
                label="driven (ground truth)" if lab else None)
        g = leg["goal"]
        ax.plot(g[0], g[1], marker="*", color="#cc0000", ms=14, ls="none",
                label="goals" if lab else None)
        ax.annotate(f"G{k + 1}", g, textcoords="offset points", xytext=(8, 6), color="#cc0000",
                    fontweight="bold")
    ax.set_title(title)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=4, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
