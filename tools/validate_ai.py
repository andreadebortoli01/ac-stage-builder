"""Emulates AC's AISpline::calculateNormals rays on a built track: for every fast_lane.ai point a vertical ray from
2 m above the point and two more 0.6 m to the sides must first hit a 1ROAD... physics mesh, otherwise AC crashes.
usage: python tools/validate_ai.py <track_id> [--fix]"""
import sys, os, struct, re
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import kn5

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WORK as ROOT


def load_phys(path, near):
    """physics triangles with their middle within 40 m of these points (x, z), and their kind"""
    k = kn5.read(path, with_geo='map')
    from scipy.spatial import cKDTree
    tris, kinds = [], []; kd = cKDTree(near)
    for n, W, d in kn5.walk(k['root']):
        if n['cls'] != 2: continue
        m = re.match(r'^(\d+)([A-Z]+)', n['name'])
        if not m: continue
        v = n['v']; P = (np.c_[v[:, :3], np.ones(len(v))] @ W)[:, :3]
        t = P[n['idx'].reshape(-1, 3).astype(int)]; t = t[kd.query(t[:, :, [0, 2]].mean(1), distance_upper_bound=40.0)[0] < 40]
        tris.append(t); kinds += [m.group(2)] * len(t)
    return np.concatenate(tris), np.array(kinds)


def read_ai(path):
    b = open(path, 'rb').read(); ver, n, _, _ = struct.unpack_from('<4i', b, 0)
    P = np.array([struct.unpack_from('<3f', b, 16 + i * 20) for i in range(n)])
    return P


def first_hit(tris, kinds, grid, cell, x, z, y_from):
    key = (int(np.floor(x / cell)), int(np.floor(z / cell)))
    cand = grid.get(key, [])
    best, kind = None, None
    for ti in cand:
        a, b_, c = tris[ti]
        # barycentric in XZ
        v0, v1, v2 = c - a, b_ - a, np.array([x, 0, z]) - a
        d00 = v0[0] * v0[0] + v0[2] * v0[2]; d01 = v0[0] * v1[0] + v0[2] * v1[2]; d11 = v1[0] * v1[0] + v1[2] * v1[2]
        d20 = v2[0] * v0[0] + v2[2] * v0[2]; d21 = v2[0] * v1[0] + v2[2] * v1[2]
        den = d00 * d11 - d01 * d01
        if abs(den) < 1e-12: continue
        u = (d11 * d20 - d01 * d21) / den; v = (d00 * d21 - d01 * d20) / den
        if u < -1e-6 or v < -1e-6 or u + v > 1 + 1e-6: continue
        y = a[1] + u * (c[1] - a[1]) + v * (b_[1] - a[1])
        if y <= y_from and (best is None or y > best): best, kind = y, kinds[ti]
    return best, kind


def main(tid):
    T = os.path.join(ROOT, 'build', 'tracks', tid)
    P = read_ai(os.path.join(T, 'ai', 'fast_lane.ai'))
    tris, kinds = load_phys(os.path.join(T, tid + '.kn5'), P[:, [0, 2]])
    cell = 4.0; grid = {}
    lo = np.floor(tris[:, :, [0, 2]].min(1) / cell).astype(int); hi = np.floor(tris[:, :, [0, 2]].max(1) / cell).astype(int)
    for ti in range(len(tris)):
        for gx in range(lo[ti, 0], hi[ti, 0] + 1):
            for gz in range(lo[ti, 1], hi[ti, 1] + 1):
                grid.setdefault((gx, gz), []).append(ti)
    bad = []
    for i in range(len(P)):
        a = P[max(i - 1, 0)]; b = P[min(i + 1, len(P) - 1)]
        t = np.array([b[0] - a[0], b[2] - a[2]]); t /= np.linalg.norm(t) + 1e-9
        nrm = np.array([t[1], -t[0]])
        for off in (0.0, 0.6, -0.6):
            x, z = P[i, 0] + nrm[0] * off, P[i, 2] + nrm[1] * off
            y, kind = first_hit(tris, kinds, grid, cell, x, z, P[i, 1] + 2.0)
            if kind != 'ROAD':
                bad.append((i, off, kind, None if y is None else round(y - P[i, 1], 2)))
    print('%s: %d AI points, %d bad rays' % (tid, len(P), len(bad)))
    for b_ in bad[:25]: print('   point %d offset %+.1f hit %s (dy %s)' % b_)
    return bad


if __name__ == '__main__':
    bad = main(sys.argv[1])
    if bad and '--fix' in sys.argv:
        T = os.path.join(ROOT, 'build', 'tracks', sys.argv[1], 'ai')
        for f in ('fast_lane.ai', 'pit_lane.ai'):
            if os.path.exists(os.path.join(T, f)): os.remove(os.path.join(T, f))
        print('WARNING: AI line removed for safety (%d rays not on asphalt): no crash, but no AI / minimap dot' % len(bad))
    elif not bad:
        print('AI line verified: ok')
