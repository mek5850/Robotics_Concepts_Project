"""Pose graph + sparse Gauss-Newton solver (nonlinear least squares). Minimises  sum_k  e_k^T Omega_k  e_k with e_k = t2v( Z_k^-1 * (X_i^-1 * X_j) using analytic Jacobians and scipy.sparse for the normal equations.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from .utils import wrap


class PoseGraph:
    def __init__(self):
        self.poses = [] # list of (3,) arrays
        self.edges = []    # (i, j, z(3,), info(3,3), kind)

    def add_node(self, pose):
        self.poses.append(np.array(pose, float))
        return len(self.poses) - 1

    def add_edge(self, i, j, z, info, kind):
        self.edges.append((i, j, np.array(z, float), np.array(info, float), kind))

    def _linearize(self, X, I, J, Z, Om):
        ti, tj = X[I, :2], X[J, :2]
        thi, thj = X[I, 2], X[J, 2]
        d = tj - ti
        ci, si = np.cos(thi), np.sin(thi)
        cz, sz = np.cos(Z[:, 2]), np.sin(Z[:, 2])
        # Ri^T d  and its derivative w.r.t. theta_i
        rx, ry = ci * d[:, 0] + si * d[:, 1], -si * d[:, 0] + ci * d[:, 1]
        drx, dry = ry, -rx
        ex, ey = rx - Z[:, 0], ry - Z[:, 1]
        e = np.column_stack([cz * ex + sz * ey, -sz * ex + cz * ey,wrap(thj - thi - Z[:, 2])])
        c, s = np.cos(thi + Z[:, 2]), np.sin(thi + Z[:, 2])   # Rz^T Ri^T = R(thi+thz)^T
        E = len(I)
        A = np.zeros((E, 3, 3)); B = np.zeros((E, 3, 3))
        A[:, 0, 0], A[:, 0, 1] = -c, -s
        A[:, 1, 0], A[:, 1, 1] = s, -c
        A[:, 0, 2] = cz * drx + sz * dry
        A[:, 1, 2] = -sz * drx + cz * dry
        A[:, 2, 2] = -1
        B[:, 0, 0], B[:, 0, 1] = c, s
        B[:, 1, 0], B[:, 1, 1] = -s, c
        B[:, 2, 2] = 1
        return e, A, B

    def chi2(self, X=None, kinds=None):
        X = np.array(self.poses) if X is None else X
        I, J, Z, Om = self._arrays(kinds)
        e, _, _ = self._linearize(X, I, J, Z, Om)
        return float(np.einsum("ei,eij,ej->", e, Om, e))

    def _arrays(self, kinds=None):
        ed = [k for k in self.edges if kinds is None or k[4] in kinds]
        I = np.array([k[0] for k in ed]); J = np.array([k[1] for k in ed])
        Z = np.array([k[2] for k in ed]); Om = np.array([k[3] for k in ed])
        return I, J, Z, Om

    def optimize(self, max_iter=20, kinds=None, in_place=True):
        X = np.array(self.poses)
        N = len(X)
        if N < 2 or not self.edges:
            return X
        I, J, Z, Om = self._arrays(kinds)
        k3 = np.arange(3)
        rI = (3 * I[:, None] + k3)
        rJ = (3 * J[:, None] + k3)

        def cost(Xc):
            e, _, _ = self._linearize(Xc, I, J, Z, Om)
            return float(np.einsum("ei,eij,ej->", e, Om, e))

        f = cost(X)
        for _ in range(max_iter):
            e, A, B = self._linearize(X, I, J, Z, Om)
            AtO = np.einsum("eji,ejk->eik", A, Om)
            BtO = np.einsum("eji,ejk->eik", B, Om)
            blocks = [(rI, rI, AtO @ A), (rI, rJ, AtO @ B), (rJ, rI, BtO @ A), (rJ, rJ, BtO @ B)]
            rows = np.concatenate([np.repeat(r[:, :, None], 3, 2).ravel() for r, _, _ in blocks])
            cols = np.concatenate([np.repeat(c[:, None, :], 3, 1).ravel() for _, c, _ in blocks])
            vals = np.concatenate([v.ravel() for _, _, v in blocks])
            H = sp.coo_matrix((vals, (rows, cols)), shape=(3 * N, 3 * N)).tocsc()
            b = np.zeros(3 * N)
            np.add.at(b, rI.ravel(), np.einsum("eij,ej->ei", AtO, e).ravel())
            np.add.at(b, rJ.ravel(), np.einsum("eij,ej->ei", BtO, e).ravel())
            H = H + sp.diags(np.r_[np.full(3, 1e9), np.full(3 * N - 3, 1e-6)]).tocsc()  # gauge
            dx = spsolve(H, -b).reshape(N, 3)
            step = 1.0
            while step > 1e-3:
                Xn = X + step * dx
                Xn[:, 2] = wrap(Xn[:, 2])
                fn = cost(Xn)
                if fn <= f:
                    break
                step *= 0.5
            else:
                break
            X, converged = Xn, (f - fn) < 1e-6 * max(f, 1e-9) or np.abs(dx).max() < 1e-5
            f = fn
            if converged:
                break
        if in_place:
            self.poses = [x for x in X]
        return X
