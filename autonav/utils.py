import numpy as np
def wrap(a):
    return (np.asarray(a) + np.pi) % (2.0 * np.pi) - np.pi

def compose(a, b):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1],a[1] + s * b[0] + c * b[1],wrap(a[2] + b[2])])

def inverse(a):
    c, s = np.cos(a[2]), np.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2]])

def between(a, b):
    return compose(inverse(a), b)

def transform_points(pose, pts):
    c, s = np.cos(pose[2]), np.sin(pose[2])
    R = np.array([[c, -s], [s, c]])
    return pts @ R.T + pose[:2]

def path_length(path):
    path = np.asarray(path)
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))

def densify(path, spacing=0.05):
    path = np.asarray(path, dtype=float)
    out = [path[0]]
    for a, b in zip(path[:-1], path[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
        for k in range(1, n + 1):
            out.append(a + (b - a) * k / n)
    return np.array(out)
