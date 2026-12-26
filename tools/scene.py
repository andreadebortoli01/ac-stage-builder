"""What has been built, as triangles that can be asked questions: rays in any direction, height of the ground.
Used on the nodes of the builder and on a finished .kn5 (check_race.py), so both see the same thing."""
import numpy as np
from rays import Rays

# drawn, but nothing that hides a car or that a camera or a car can be inside of
THIN = ('TUFTS_', 'FAR_TERRAIN', 'GRASS_UNDER', 'COURSE_LINES', 'COURSE_REPAIRS', 'SIDE_LINES', 'RING_LINES', 'RING_GIVEWAY', 'LIFE_LINES', 'RACE_LINES', 'LINE_', 'SKIRT_', 'SIDE_SKIRT', 'RING_EDGE', 'TREE_SHADOW')
GROUND, WALL, THING, TREE = 0, 1, 2, 3          # drivable or walkable ground, invisible wall, something that is drawn, leaves


def kind_of(name, mat, drawn):
    """class of a mesh, None if it does not count"""
    if name[:1].isdigit(): return WALL if name.lstrip('0123456789').startswith('WALL') else GROUND
    if not drawn or name.startswith(THIN) or mat == 'tree_shadow': return None
    return TREE if mat in ('trees', 'vines') else THING


def of_kn5(k):
    """(name, points, indices, material, drawn) of every mesh of a file read with kn5.read(..., with_geo=...)"""
    import kn5
    for n, _, _ in kn5.walk(k['root']):
        if n['cls'] == 2: yield n['name'], n['v'][:, :3], n['idx'].astype(np.int64), k['mats'][n['mat']]['name'], bool(n['renderable'])


def of_nodes(nodes):
    """the same of the nodes of the builder"""
    for n in nodes:
        if n.mesh is not None: yield n.name, n.mesh.pos, n.mesh.idx, n.mesh.mat, bool(n.mesh.renderable)


class Scene:
    """triangles within `reach` metres of the points Q"""
    C = 4.0

    def __init__(self, meshes, Q, reach):
        from scipy.spatial import cKDTree
        kd = cKDTree(np.asarray(Q, float)[:, :2]); T, K, N = [], [], []; self.names = []
        for name, pos, idx, mat, drawn in meshes:
            k = kind_of(name, mat, drawn)
            if k is None or not len(idx): continue
            p = np.asarray(pos, np.float32); lo, hi = p.min(0), p.max(0); c = (lo + hi) / 2
            if kd.query(c[[0, 2]])[0] > reach + np.hypot(hi[0] - lo[0], hi[2] - lo[2]) / 2: continue
            t = p[np.asarray(idx).reshape(-1, 3)]; c = t.mean(1)[:, [0, 2]]; r = np.linalg.norm(t[:, :, [0, 2]] - c[:, None], axis=2).max(1); m = kd.query(c)[0] < reach + r
            if m.any(): T.append(t[m]); K.append(np.full(int(m.sum()), k, np.int8)); N.append(np.full(int(m.sum()), len(self.names), np.int32)); self.names.append(name)
        self.T = np.concatenate(T); self.K = np.concatenate(K); self.N = np.concatenate(N); self._idx()
        g = self.K == GROUND; self.G = Rays(self.T[g].astype(float), self.N[g])

    def _idx(self):
        self.lo, self.hi = self.T[..., 1].min(1), self.T[..., 1].max(1); xz = self.T[:, :, [0, 2]]; lo = np.floor(xz.min(1) / self.C).astype(np.int64); hi = np.floor(xz.max(1) / self.C).astype(np.int64); nx = hi[:, 0] - lo[:, 0] + 1; n = nx * (hi[:, 1] - lo[:, 1] + 1)
        t = np.repeat(np.arange(len(n)), n); k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n); key = Rays._key(lo[t, 0] + k % nx[t], lo[t, 1] + k // nx[t]); o = np.argsort(key, kind='stable'); self.key, self.tri = key[o], t[o].astype(np.int32)

    def cast(self, A, B, kinds, batch=1500):
        """how far along A -> B (0..1) the first triangle of these kinds is, inf if nothing is in between"""
        A, B = np.atleast_2d(np.asarray(A, float)), np.atleast_2d(np.asarray(B, float)); out = np.full(len(A), np.inf); want = np.zeros(4, bool); want[list(kinds)] = True
        for s in range(0, len(A), batch):
            a, d = A[s:s + batch], B[s:s + batch] - A[s:s + batch]; n = np.maximum(np.ceil(np.hypot(d[:, 0], d[:, 2]) / 1.0).astype(int), 1) + 1; r = np.repeat(np.arange(len(a)), n); u = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)) / np.repeat(n - 1, n)
            p = a[r] + d[r] * u[:, None]; key = Rays._key(np.floor(p[:, 0] / self.C).astype(np.int64), np.floor(p[:, 2] / self.C).astype(np.int64)); new = np.r_[True, (key[1:] != key[:-1]) | (r[1:] != r[:-1])]; r, key = r[new], key[new]
            i0 = np.searchsorted(self.key, key, 'left'); m = np.searchsorted(self.key, key, 'right') - i0; r = np.repeat(r, m); t = self.tri[np.repeat(i0, m) + np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m)]; k = want[self.K[t]]; r, t = r[k], t[k]
            y0 = np.minimum(a[r, 1], a[r, 1] + d[r, 1]); k = (self.hi[t] >= y0) & (self.lo[t] <= y0 + np.abs(d[r, 1])); r, V = r[k], self.T[t[k]].astype(float)
            if not len(r): continue
            e1, e2, D = V[:, 1] - V[:, 0], V[:, 2] - V[:, 0], d[r]; h = np.cross(D, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-12; f = 1 / np.where(ok, det, 1); q = a[r] - V[:, 0]; u = f * (q * h).sum(1); g = np.cross(q, e1); v = f * (D * g).sum(1); w = f * (e2 * g).sum(1)
            ok &= (u >= 0) & (v >= 0) & (u + v <= 1) & (w > 1e-6) & (w <= 1); np.minimum.at(out, s + r[ok], w[ok])
        return out

    def ground(self, x, z, y=None, up=1.5):
        """(height, index in names) of the ground under the points: the highest one, or the highest not more than `up` over y; -inf, -1 where there is none"""
        x, z = np.asarray(x, float), np.asarray(z, float); h = np.full(len(x), -np.inf); k = np.full(len(x), -1)
        for s in range(0, len(x), 40000):
            r, t, yy = self.G.hits(x[s:s + 40000], z[s:s + 40000])
            if y is not None: m = yy <= np.asarray(y)[s:s + 40000][r] + up; r, t, yy = r[m], t[m], yy[m]
            o = np.lexsort((yy, r)); h[s + r[o]] = yy[o]; k[s + r[o]] = self.G.kind[t[o]]
        return h, k

    def surface(self, k):
        """names of the meshes with these indices ('' for -1)"""
        return np.array(self.names + [''], dtype=object)[k]
