"""GraphSLAM  algo
Nodes : keyframe poses.
Edges: (1) odometry from the EKF, (2) lidar scan matching between consecutive keyframes, (3) loop closures found by scan matching against old keyframes that are nearby in the current estimate.
Loop closures are gated by scan-match score (fitness, residual) and by pose distance (the correction ICP applies must be small relative to the prediction), which is what protects the map from false matches in look-alike corridors.
"""
import numpy as np
from . import config as C
from .icp import Scan, icp
from .occupancy_grid import OccupancyGrid
from .pose_graph import PoseGraph
from .utils import between, compose, wrap


class GraphSLAM:
    def __init__(self, start_pose, use_scan_matching=True, use_loop_closure=True):
        self.graph = PoseGraph()
        self.scans = []
        self.kf_odom = []
        self.kf_time = []
        self.kf_true = []
        self.grid = OccupancyGrid(start_pose[:2])
        self.start_pose = np.array(start_pose, float)
        self.use_scan_matching = use_scan_matching
        self.use_loop_closure = use_loop_closure
        self.n_loop_closures = 0
        self.n_rejected = 0
        self.map_version = 0

    # ---------- pose output ----------
    def current_pose(self, odom_pose):
        if not self.graph.poses:
            return self.start_pose.copy()
        return compose(self.graph.poses[-1], between(self.kf_odom[-1], odom_pose))

    # ---------- front end ----------
    def process_scan(self, odom_pose, ranges, t=0.0, true_pose=None):
        """Feed every lidar scan here. Returns True if a keyframe was added."""
        if self.graph.poses:
            d = between(self.kf_odom[-1], odom_pose)
            if np.hypot(d[0], d[1]) < C.KF_DIST and abs(d[2]) < C.KF_ANGLE:
                return False
        self._add_keyframe(odom_pose, ranges, t, true_pose)
        return True

    def _add_keyframe(self, odom_pose, ranges, t, true_pose):
        scan = Scan(ranges)
        if not self.graph.poses:
            self.graph.add_node(self.start_pose)
        else:
            i = len(self.graph.poses) - 1
            z_odom = between(self.kf_odom[-1], odom_pose)
            dist, rot = np.hypot(z_odom[0], z_odom[1]), abs(z_odom[2])
            sig = np.array(C.ODOM_SIGMA) + C.ODOM_SIGMA_REL * np.array([dist, dist, rot + dist])
            self.graph.add_edge(i, i + 1, z_odom, np.diag(1.0 / sig ** 2), "odom")
            z_best = z_odom
            if self.use_scan_matching:
                z_icp, info, fit, rmse = icp(scan, self.scans[-1], z_odom, max_dist=0.3)
                dz = between(z_odom, z_icp)
                if fit > C.ICP_MIN_FITNESS and np.hypot(dz[0], dz[1]) < 0.3 and abs(dz[2]) < 0.3:
                    self.graph.add_edge(i, i + 1, z_icp, info, "scan")
                    z_best = z_icp
            self.graph.add_node(compose(self.graph.poses[i], z_best))
        self.scans.append(scan)
        self.kf_odom.append(np.array(odom_pose, float))
        self.kf_time.append(t)
        self.kf_true.append(None if true_pose is None else np.array(true_pose))

        if self.use_loop_closure and self._detect_loop_closures():
            before = np.array(self.graph.poses)
            after = self.graph.optimize()
            moved = np.abs(after[:, :2] - before[:, :2]).max()
            if moved > 0.5 * C.GRID_RES:
                self.rebuild_map()
                return
        self.grid.integrate_scan(self.graph.poses[-1], ranges)
        self.map_version += 1

    def _detect_loop_closures(self):
        j = len(self.graph.poses) - 1
        if j < C.LC_MIN_INDEX_GAP:
            return False
        X = np.array(self.graph.poses)
        d = np.linalg.norm(X[: j - C.LC_MIN_INDEX_GAP + 1, :2] - X[j, :2], axis=1)
        cands = np.nonzero(d < C.LC_SEARCH_RADIUS)[0]
        if len(cands) == 0:
            return False
        found = False
        for i in cands[np.argsort(d[cands])][:2]: # two nearest old keyframes
            pred = between(X[i], X[j])
            z, info, fit, rmse = icp(self.scans[j], self.scans[i], pred, max_dist=0.5)
            dz = between(pred, z)
            ok = (fit >= C.LC_MIN_FITNESS and rmse <= C.LC_MAX_RMSE
                  and np.hypot(dz[0], dz[1]) <= C.LC_MAX_CORRECTION[0]
                  and abs(dz[2]) <= C.LC_MAX_CORRECTION[1])
            if ok:
                self.graph.add_edge(int(i), j, z, info, "loop")
                self.n_loop_closures += 1
                found = True
            else:
                self.n_rejected += 1
        return found


    def rebuild_map(self):
        self.grid.clear()
        for pose, scan in zip(self.graph.poses, self.scans):
            self.grid.integrate_scan(pose, scan.ranges)
        self.map_version += 1

    def finalize(self):
        """Final batch optimisation and map rebuild."""
        self.graph.optimize(max_iter=50)
        self.rebuild_map()

    def trajectory(self):
        return np.array(self.graph.poses)
    def rms_error(self, X=None):
        X = self.trajectory() if X is None else X
        T = np.array(self.kf_true)
        return float(np.sqrt(np.mean(np.sum((X[:, :2] - T[:, :2]) ** 2, axis=1))))
