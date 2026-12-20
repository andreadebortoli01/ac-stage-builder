"""Ground quality check of a built track (reads the final .kn5, so it sees exactly what AC loads).
usage: python tools/check_terrain.py <id>   -> build/tracks/<id>_terrain_report.txt

- terrain triangles: spikes (a vertex above / below all its neighbours by > 1 m), steep faces away from the roads,
  long slivers from a bad triangulation
- holes: no physics surface under a vertical ray (grid every 8 m within 120 m of the course)
- course and side roads: ground on top of the asphalt, edges floating over the ground (> 35 cm)
- buildings (from <id>_qa.json written by build_track.py): wall bottom above the ground (floating) or
  base buried more than 1 m under the ground
"""
import sys, os, re, json, numpy as np
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kn5
from paths import WORK as ROOT
from scipy.spatial import cKDTree

sid = sys.argv[1]
TR = os.path.join(ROOT, 'build', 'tracks')
d = np.load(os.path.join(TR, sid + '_centerline.npz'))
CX, CZ, H, HW, S = d['CX'], d['CZ'], d['H'], d['HW'], d['S']
I0, I1 = int(d['I_START']), int(d['I_FINISH'])
kdc = cKDTree(np.c_[CX, CZ])
qa_p = os.path.join(TR, sid + '_qa.json')
QA = json.load(open(qa_p)) if os.path.exists(qa_p) else {'buildings': [], 'side_roads': []}
k = kn5.read(os.path.join(TR, sid, sid + '.kn5'), with_geo=True)


def walk(n):
    yield n
    for ch in n['ch']: yield from walk(ch)


class Rays:
    """top hit of a vertical ray on a set of triangles (bucketed in 4 m cells)"""
    def __init__(self, tris, kinds):
        self.T = tris; self.K = np.asarray(kinds)
        self.lo = tris[:, :, [0, 2]].min(1); self.hi = tris[:, :, [0, 2]].max(1)
        self.g = defaultdict(list); C = 4.0; self.C = C
        gx0 = np.floor(self.lo / C).astype(int); gx1 = np.floor(self.hi / C).astype(int)
        for ti in range(len(tris)):
            for a in range(gx0[ti, 0], gx1[ti, 0] + 1):
                for b in range(gx0[ti, 1], gx1[ti, 1] + 1):
                    self.g[(a, b)].append(ti)
        self.g = {key: np.array(v) for key, v in self.g.items()}

    def top(self, x, z):
        c = self.g.get((int(np.floor(x / self.C)), int(np.floor(z / self.C))))
        if c is None: return np.nan, ''
        lo, hi = self.lo[c], self.hi[c]
        c = c[(lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= z) & (hi[:, 1] >= z)]
        if not len(c): return np.nan, ''
        a, b, cc = self.T[c, 0], self.T[c, 1], self.T[c, 2]
        m00, m01 = b[:, 0] - a[:, 0], cc[:, 0] - a[:, 0]; m10, m11 = b[:, 2] - a[:, 2], cc[:, 2] - a[:, 2]
        det = m00 * m11 - m01 * m10; ok = np.abs(det) > 1e-12; det = np.where(ok, det, 1)
        rx, rz = x - a[:, 0], z - a[:, 2]
        u = (rx * m11 - m01 * rz) / det; w = (m00 * rz - rx * m10) / det
        ins = ok & (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6)
        if not ins.any(): return np.nan, ''
        y = a[:, 1] + u * (b[:, 1] - a[:, 1]) + w * (cc[:, 1] - a[:, 1])
        y = np.where(ins, y, -np.inf); j = int(np.argmax(y))
        return float(y[j]), self.K[c[j]]


# ---- collect meshes near the course
phys, pk, terr, side_v = [], [], [], []
for n in walk(k['root']):
    if 'v' not in n: continue
    v = n['v'][:, :3]; t = n['idx'].reshape(-1, 3); tv = v[t]
    near = kdc.query(tv.mean(1)[:, [0, 2]], distance_upper_bound=400)[0] < 400
    if not near.any(): continue
    m = re.match(r'^\d+([A-Z]+)', n['name'])
    if m:
        phys.append(tv[near]); pk += [m.group(1)] * int(near.sum())
    if n['name'].startswith('1GRASS_T_'): terr.append((v, t))
    if n['name'].startswith(('1ROAD_SIDE', '1DIRT_SIDE')): side_v.append(v)
PH = Rays(np.concatenate(phys), pk)
ground_idx = np.where(np.isin(PH.K, ['GRASS']))[0]
GO = Rays(PH.T[ground_idx], PH.K[ground_idx])
road_idx = np.where(PH.K == 'ROAD')[0]
RO = Rays(PH.T[road_idx], PH.K[road_idx])
out = ['Ground check %s' % sid]

# ---- terrain triangles
spikes = 0; steep = 0; slivers = 0; worst = []
for v, t in terr:
    P = v; tri = t
    e1 = P[tri[:, 1]] - P[tri[:, 0]]; e2 = P[tri[:, 2]] - P[tri[:, 0]]
    nrm = np.cross(e1, e2); A = np.linalg.norm(nrm, axis=1) / 2
    cosy = np.abs(nrm[:, 1]) / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)
    cen = P[tri].mean(1); dc = kdc.query(cen[:, [0, 2]])[0]
    st = (cosy < 0.5) & (A > 1.0) & (dc > 15)                     # > 60 degrees, away from the road cuts
    steep += int(st.sum())
    L = np.stack([np.linalg.norm(P[tri[:, a]] - P[tri[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 1)
    sl = (L.max(1) > 30) & (2 * A / np.maximum(L.max(1), 1e-9) < 0.5)   # > 30 m long and < 0.5 m high
    slivers += int(sl.sum())
    # spikes: a vertex above or below all of its neighbours by more than 1 m
    # (relative to the spacing: more than 1 m AND more than half the longest edge to a neighbour; a mountain top on
    #  the 40 m grid is not a spike, a 1 m step between points 2 m apart is)
    nb_min = np.full(len(P), np.inf); nb_max = np.full(len(P), -np.inf); nb_d = np.zeros(len(P))
    for a, b in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
        np.minimum.at(nb_min, tri[:, a], P[tri[:, b], 1]); np.maximum.at(nb_max, tri[:, a], P[tri[:, b], 1])
        np.maximum.at(nb_d, tri[:, a], np.hypot(P[tri[:, b], 0] - P[tri[:, a], 0], P[tri[:, b], 2] - P[tri[:, a], 2]))
    used = np.isfinite(nb_min)
    dev = np.where(P[:, 1] > nb_max, P[:, 1] - nb_max, nb_min - P[:, 1])
    sp = used & (dev > 1.0) & (dev > 0.5 * nb_d)
    dv = kdc.query(P[:, [0, 2]])[0]
    sp &= dv > HW.max() + 2
    spikes += int(sp.sum())
    for j in np.where(sp)[0][:5]: worst.append(('spike', P[j]))
    for j in np.where(st)[0][:3]: worst.append(('steep', cen[j]))
out.append('terrain: %d spikes (> 1 m and > half the spacing), %d steep faces (> 60 deg, > 15 m from the course), %d slivers' % (spikes, steep, slivers))

# ---- holes
holes = []
idx = np.arange(I0, I1, 4)
for i in idx:
    tg = np.array([CX[min(i + 1, len(CX) - 1)] - CX[i], CZ[min(i + 1, len(CX) - 1)] - CZ[i]]); tg /= np.linalg.norm(tg) + 1e-9
    lf = np.array([tg[1], -tg[0]])
    for o in (-120, -90, -60, -40, -25, -15, -9, -5, 5, 9, 15, 25, 40, 60, 90, 120):
        x, z = CX[i] + lf[0] * o, CZ[i] + lf[1] * o
        y, kk = PH.top(x, z)
        if not kk: holes.append((S[i] - S[I0], o, x, z))
out.append('holes (no surface under a ray, every 8 m up to 120 m from the course): %d' % len(holes))

# ---- course: ground on the asphalt
gr_on_course = 0
for i in range(I0, I1, 2):
    tg = np.array([CX[min(i + 1, len(CX) - 1)] - CX[i], CZ[min(i + 1, len(CX) - 1)] - CZ[i]]); tg /= np.linalg.norm(tg) + 1e-9
    lf = np.array([tg[1], -tg[0]])
    for o in np.linspace(-HW[i] + 0.3, HW[i] - 0.3, 5):
        y, kk = PH.top(CX[i] + lf[0] * o, CZ[i] + lf[1] * o)
        if kk and kk != 'ROAD': gr_on_course += 1
out.append('course: %d rays with ground (not asphalt) on top of the carriageway' % gr_on_course)

# ---- side roads (vertices of the side-road meshes against the ground under them)
fl = 0; bur = 0; on_top = 0; nside = 0; side_bad = []
for v in side_v:
    for x, y, z in v[::2]:
        yt, kt = PH.top(x, z)
        nside += 1
        if kt and kt != 'ROAD' and yt > y + 0.03: on_top += 1; side_bad.append(('ground on top %.2f m' % (yt - y), (x, y, z)))
        yg, kg = GO.top(x, z)
        if not kg: continue
        if y - yg > 0.35: fl += 1; side_bad.append(('edge floating %.2f m' % (y - yg), (x, y, z)))
out.append('side roads: %d edge vertices checked; ground on top of the asphalt %d, edge floating > 35 cm over the ground %d'
           % (nside, on_top, fl))

# ---- buildings
nb = len(QA.get('buildings', [])); floating = []; buried = []; old_float = 0; hill = 0
for b in QA.get('buildings', []):
    ol = np.array(b['outline'])
    gy = np.array([GO.top(x, z)[0] for x, z in ol])
    ok = np.isfinite(gy)
    if not ok.any(): continue
    gap = b['y0'] - gy[ok]
    if gap.max() > 0.05: floating.append((b['id'], float(gap.max()), ol[ok][int(np.argmax(gap))]))
    if gy[ok].min() - b['ybase'] > 0.3: buried.append((b['id'], float(gy[ok].min() - b['ybase']), ol[0]))   # sunk all round
    if gy[ok].max() - b['ybase'] > 1.0: hill += 1            # one side cut into a slope (normal on a hillside)
    if 'y0_corners' in b and (b['y0_corners'] - gy[ok]).max() > 0.05: old_float += 1
out.append('buildings: %d checked, %d with a wall bottom above the ground (floating), %d sunk (base > 30 cm under the ground all round), %d cut into a slope'
           % (nb, len(floating), len(buried), hill) + ('  [corner-only base of the old builder: %d would float]' % old_float if nb else '  [no %s_qa.json]' % sid))

# ---- details
def km_of(x, z):
    i = kdc.query([x, z])[1]; return (S[i] - S[I0]) / 1000
for lab, lst in (('hole', [(f'{o:+.0f} m', (x, z)) for s_, o, x, z in holes]), ('side road', [(a, (p[0], p[2])) for a, p in side_bad]),
                 ('floating building', [('osm %s gap %.2f m' % (i_, g), (p[0], p[1])) for i_, g, p in sorted(floating, key=lambda t: -t[1])]),
                 ('buried building', [('osm %s %.2f m' % (i_, g), (p[0], p[1])) for i_, g, p in buried]),
                 ('terrain', [(a, (p[0], p[2])) for a, p in worst])):
    for a, (x, z) in lst[:8]:
        out.append('  %-17s km %5.2f  (%.0f, %.0f)  %s' % (lab, km_of(x, z), x, z, a))
bad = len(holes) + gr_on_course + on_top + fl + len(floating) + spikes
out.append('OK: ground looks clean' if bad == 0 else 'points to check: %d' % bad)
open(os.path.join(TR, sid + '_terrain_report.txt'), 'w', encoding='utf8').write('\n'.join(out) + '\n')
print('\n'.join(out))
