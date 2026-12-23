"""Vertical rays against triangles, many at once (numpy only)."""
import numpy as np


class Rays:
    """highest triangle under many vertical rays at once (triangles bucketed in 3 m cells)"""
    C = 3.0

    def __init__(self, T, kind):
        self.T = T; self.kind = kind
        lo = np.floor(T[:, :, [0, 2]].min(1) / self.C).astype(np.int64); hi = np.floor(T[:, :, [0, 2]].max(1) / self.C).astype(np.int64)
        nx = hi[:, 0] - lo[:, 0] + 1; nz = hi[:, 1] - lo[:, 1] + 1; n = nx * nz
        t = np.repeat(np.arange(len(T)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        key = self._key(lo[t, 0] + k % nx[t], lo[t, 1] + k // nx[t]); o = np.argsort(key, kind='stable')
        self.key = key[o]; self.tri = t[o]

    @staticmethod
    def _key(a, b): return (a + (1 << 20)) * (1 << 22) + (b + (1 << 20))

    def hits(self, x, z):
        """every triangle crossed by every ray: (ray, triangle, height)"""
        q = self._key(np.floor(x / self.C).astype(np.int64), np.floor(z / self.C).astype(np.int64))
        a = np.searchsorted(self.key, q, 'left'); n = np.searchsorted(self.key, q, 'right') - a
        r = np.repeat(np.arange(len(x)), n); t = self.tri[np.repeat(a, n) + np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)]
        A, B, D = self.T[t, 0], self.T[t, 1], self.T[t, 2]
        m00, m01, m10, m11 = B[:, 0] - A[:, 0], D[:, 0] - A[:, 0], B[:, 2] - A[:, 2], D[:, 2] - A[:, 2]
        det = m00 * m11 - m01 * m10; ok = np.abs(det) > 1e-9; det = np.where(ok, det, 1.0)
        rx, rz = x[r] - A[:, 0], z[r] - A[:, 2]; u = (rx * m11 - m01 * rz) / det; w = (m00 * rz - rx * m10) / det
        ok &= (u >= -1e-5) & (w >= -1e-5) & (u + w <= 1 + 1e-5)
        return r[ok], t[ok], (A[:, 1] + u * (B[:, 1] - A[:, 1]) + w * (D[:, 1] - A[:, 1]))[ok]

    def top(self, X, Z):
        """(height, kind index, -1 = nothing) of the highest one for every ray"""
        y = np.full(len(X), -np.inf); kd = np.full(len(X), -1)
        for s in range(0, len(X), 40000):
            r, t, yy = self.hits(X[s:s + 40000], Z[s:s + 40000]); o = np.lexsort((yy, r)); r, yy, t = r[o], yy[o], t[o]
            last = np.r_[r[1:] != r[:-1], True] if len(r) else np.zeros(0, bool)
            y[s + r[last]] = yy[last]; kd[s + r[last]] = self.kind[t[last]]
        return y, kd
