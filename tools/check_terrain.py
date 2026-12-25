"""Ground quality check of a built track (reads the final .kn5, so it sees exactly what AC loads).
usage: python tools/check_terrain.py <id>   -> build/tracks/<id>_terrain_report.txt

- terrain triangles: spikes (a vertex above / below all its neighbours by > 1 m), steep faces away from the roads,
  long slivers from a bad triangulation
- holes: no physics surface under a vertical ray (grid every 8 m within 120 m of the course)
- course and side roads: ground on top of the asphalt, edges floating over the ground (> 35 cm)
- buildings (from <id>_qa.json written by build_track.py): wall bottom above the ground (floating) or
  base buried more than 1 m under the ground
- open world ("zone" in <id>_centerline.npz): all of it over the whole square, and the houses with a wall standing on a road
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
k = kn5.read(os.path.join(TR, sid, sid + '.kn5'), with_geo='map')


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


def terrain_faults(P, tri, kd, clear, sel=None):
    """spikes, steep faces, slivers and the first places; kd: points of the roads, clear: metres from them without spikes"""
    e1 = P[tri[:, 1]] - P[tri[:, 0]]; e2 = P[tri[:, 2]] - P[tri[:, 0]]
    nrm = np.cross(e1, e2); A = np.linalg.norm(nrm, axis=1) / 2
    cosy = np.abs(nrm[:, 1]) / np.maximum(np.linalg.norm(nrm, axis=1), 1e-9)
    cen = P[tri].mean(1); dc = kd.query(cen[:, [0, 2]])[0]
    st = (cosy < 0.5) & (A > 1.0) & (dc > 15)                     # > 60 degrees, away from the road cuts
    L = np.stack([np.linalg.norm(P[tri[:, a]] - P[tri[:, b]], axis=1) for a, b in ((0, 1), (1, 2), (2, 0))], 1)
    sl = (L.max(1) > 30) & (2 * A / np.maximum(L.max(1), 1e-9) < 0.5)   # > 30 m long and < 0.5 m high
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
    dv = kd.query(P[:, [0, 2]])[0]
    sp &= dv > clear
    if sel is not None: st &= sel(cen); sl &= sel(cen); sp &= sel(P)
    return P, cen, st, sl, sp, dev


def km_of(x, z):
    i = kdc.query([x, z])[1]; return (S[i] - S[I0]) / 1000


def write_report(out, bad):
    out.append('OK: ground looks clean' if bad == 0 else 'points to check: %d' % bad)
    open(os.path.join(TR, sid + '_terrain_report.txt'), 'w', encoding='utf8').write('\n'.join(out) + '\n')
    print('\n'.join(out))


def zone_check():
    """open world: the same checks over the whole square, all the rays at once"""
    from rays import Rays as Many; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
    x0, x1, z0, z1 = d['zone']; inside = lambda P, m=0.0: (P[:, 0] > x0 + m) & (P[:, 0] < x1 - m) & (P[:, -1] > z0 + m) & (P[:, -1] < z1 - m)
    side = [(np.array(r['q'])[:, :2], r['wdt'], r['bridge']) for r in QA['side_roads'] if len(r['q'])]; kinds = ['GRASS', 'ROAD', 'DIRT']
    kdr = cKDTree(np.concatenate([np.c_[CX, CZ]] + [q for q, _, _ in side])); hwr = np.concatenate([HW] + [np.full(len(q), w) for q, w, _ in side])
    T, K, terr, edge, walls = [], [], [], [], []
    for n in walk(k['root']):
        m = re.match(r'^\d+([A-Z]+)', n['name'])
        if 'v' not in n or not m or 'AIFIX' in n['name'] or (m.group(1) == 'WALL' and not n['name'].startswith('1WALL_HOUSE')): continue
        v = n['v'][:, :3]; tv = v[n['idx'].reshape(-1, 3)]; lo, hi = tv.min(1), tv.max(1); tv = tv[(hi[:, 0] > x0) & (lo[:, 0] < x1) & (hi[:, 2] > z0) & (lo[:, 2] < z1)].astype(np.float64)
        if not len(tv): continue
        if m.group(1) == 'WALL': walls.append(tv); continue
        T.append(tv); K.append(np.full(len(tv), kinds.index(m.group(1)) if m.group(1) in kinds else 3))
        if n['name'].startswith('1GRASS_T_'): terr.append(tv)
        if n['name'].startswith(('1ROAD_SIDE', '1DIRT_SIDE')): edge.append(v[inside(v, 2.0)].astype(np.float64))
    k.clear(); T, K = np.concatenate(T), np.concatenate(K); ALL = Many(T, K); GO, RO = (Many(T[m], K[m]) for m in (K == 0, (K == 1) | (K == 2))); out = ['Ground check %s' % sid]; places = []

    # ---- terrain triangles: the pieces of the ground welded first, or every border between two of them has false spikes
    P = np.concatenate(terr).reshape(-1, 3); _, i, j = np.unique(np.round(P * 100).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    P, cen, st, sl, sp, dev = terrain_faults(P[i], j.reshape(-1, 3), kdr, HW.max() + 2, inside)
    out.append('terrain: %d spikes (> 1 m and > half the spacing), %d steep faces (> 60 deg, > 15 m from the roads), %d slivers' % (sp.sum(), st.sum(), sl.sum()))
    places.append(('terrain', [(dev[a], 'spike %.1f m' % dev[a], P[a]) for a in np.where(sp)[0]] + [(0, 'steep', cen[a]) for a in np.where(st)[0]]))

    # ---- holes
    step = max(4.0, (x1 - x0) / 750); g = np.stack(np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(z0 + step / 2, z1, step)), -1).reshape(-1, 2); hole = g[ALL.top(g[:, 0], g[:, 1])[1] < 0]
    out.append('holes (no surface under a ray, every %.0f m over the whole square): %d' % (step, len(hole))); a = np.arange(8) * np.pi / 4
    q = (hole[:, None] + np.c_[np.cos(a), np.sin(a)]).reshape(-1, 2); wide = (ALL.top(q[:, 0], q[:, 1])[1] < 0).reshape(-1, 8).sum(1) > 4          # all round at 1 m: open, else a crack beside a road
    places.append(('hole', [(int(b), 'open, more than 1 m wide' if b else 'crack narrower than 1 m', p) for p, b in zip(hole, wide)]))

    # ---- course: ground on the asphalt (what is over 2.5 m higher is a bridge or a tunnel, the road goes on below)
    tg = np.gradient(np.c_[CX, CZ], axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; o = np.linspace(-1, 1, 5)[None] * (HW - 0.3)[:, None]
    q = np.c_[(CX[:, None] + tg[:, 1:] * o).ravel(), (CZ[:, None] - tg[:, :1] * o).ravel()]; h = np.repeat(H, 5); m = inside(q); q, h = q[m], h[m]; y, kk = ALL.top(q[:, 0], q[:, 1])
    on = (kk >= 0) & (kk != 1) & (y < h + 2.5); out.append('course: %d rays with ground (not asphalt) on top of the carriageway' % on.sum()); places.append(('course', [(0, 'ground on the asphalt', p) for p in q[on]]))

    # ---- side roads
    V = np.unique(np.concatenate(edge).round(3), axis=0) if edge else np.zeros((0, 3)); yt, kt = ALL.top(V[:, 0], V[:, 2]); yg, kg = GO.top(V[:, 0], V[:, 2]); up = yt - V[:, 1]; gap = V[:, 1] - yg
    on = (kt >= 0) & (kt != 1) & (up > 0.03) & (up < 2.5); fl = (kg >= 0) & (gap > 0.35); br = [(q, w) for q, w, b in side if b]
    if br: fl &= cKDTree(np.concatenate([q for q, _ in br])).query(V[:, [0, 2]])[0] > max(w for _, w in br) + 2          # in the air because it is a bridge
    out.append('side roads: %d edge vertices checked; ground on top of the asphalt %d, edge floating > 35 cm over the ground %d' % (len(V), on.sum(), fl.sum()))
    places.append(('side road', [(up[a], 'ground on top %.2f m' % up[a], V[a]) for a in np.where(on)[0]] + [(gap[a], 'edge floating %.2f m' % gap[a], V[a]) for a in np.where(fl)[0]]))

    # ---- buildings
    B = [b for b in QA['buildings'] if inside(np.array(b['outline'])).all()]; floating = sunk = hill = 0; pf, ps = [], []
    if B:
        ol = [np.array(b['outline']) for b in B]; n = np.array([len(q) for q in ol]); a = np.r_[0, np.cumsum(n)[:-1]]; Q = np.concatenate(ol); w = np.repeat(np.arange(len(B)), n)
        y0, yb = (np.array([b[c] for b in B]) for c in ('y0', 'ybase')); gy, kg = GO.top(Q[:, 0], Q[:, 1]); ok = kg >= 0
        lo, hi = np.minimum.reduceat(np.where(ok, gy, np.inf), a), np.maximum.reduceat(np.where(ok, gy, -np.inf), a); fin = np.isfinite(lo); gap, deep = y0 - lo, lo - yb
        eav = np.array([np.percentile(gy[a[c]:a[c] + n[c]], 90) - b['yt'] if 'yt' in b and fin[c] and ok[a[c]:a[c] + n[c]].all() else -99 for c, b in enumerate(B)]); deep = np.where(eav > -1, np.maximum(deep, 0.31), deep)          # the uphill side is under the ground up to the roof
        fb = fin & (gap > 0.05); bu = fin & (deep > 0.3); floating, sunk, hill = fb.sum(), bu.sum(), (fin & (hi - yb > 1.0)).sum()
        pf = [(gap[c], 'osm %s gap %.2f m' % (B[c]['id'], gap[c]), ol[c][0]) for c in np.where(fb)[0]]; ps = [(deep[c], 'osm %s %.2f m' % (B[c]['id'], deep[c]), ol[c][0]) for c in np.where(bu)[0]]
        lab = lambda c: 'osm %s' % B[c]['id']; bot, top = y0[w] - 1.0, yb[w] + 2.5
    elif walls:                             # no outlines: the walls themselves, each triangle along its longest horizontal side
        W = np.concatenate(walls); e = np.roll(W, -1, 1) - W; j = np.argmax(np.hypot(e[..., 0], e[..., 2]), 1); r = np.arange(len(W)); f = np.linspace(0, 1, 9)[:, None, None]
        Q = (W[r, j] + e[r, j] * f)[..., [0, 2]].reshape(-1, 2); bot, top = np.tile(W[..., 1].min(1) - 0.4, 9), np.tile(W[..., 1].max(1), 9); lab = lambda c: 'walls'
    out.append('buildings: %d checked, %d with a wall bottom above the ground (floating), %d sunk (base > 30 cm under the ground all round, or eaves less than 1 m out of the slope), %d cut into a slope' % (len(B), floating, sunk, hill) + ('' if B else '  [no outlines in %s_qa.json]' % sid))
    places += [('floating building', pf), ('buried building', ps)]; nh = 0; hs = []
    if B or walls:                          # walls on a road at their own height: a bridge above the roof or a road in a cutting do not count
        on = np.full(len(Q), -1)
        for c in range(0, len(Q), 40000): r, t, y = RO.hits(Q[c:c + 40000, 0], Q[c:c + 40000, 1]); r += c; ok = (y > bot[r]) & (y < top[r]); on[r[ok]] = np.maximum(on[r[ok]], 2 - RO.kind[t[ok]])
        m = (on >= 0) & inside(Q); P, on = Q[m], on[m]
        if B: w = w[m]
        else: w = connected_components(coo_matrix(cKDTree(P).sparse_distance_matrix(cKDTree(P), 6.0)))[1] if len(P) else P[:, 0]       # one house = what stands within 6 m
        for c in np.unique(w):
            p = P[w == c]; e, j = kdr.query(p); e = hwr[j] - e; j = int(np.argmax(e))
            hs.append((e[j], '%s, %d m of wall on %s, up to %.1f m into it' % (lab(c), len(np.unique(p.round(), axis=0)), 'the asphalt' if (on[w == c] == 1).any() else 'a dirt road', max(e[j], 0)), p[j]))
        nh = len(hs); out.append('houses on the road: %d with a wall standing on it, %d of them on the asphalt' % (nh, sum('asphalt' in h_[1] for h_ in hs)) + ('' if B else '  [only the solid walls near the roads: no outlines in %s_qa.json]' % sid)); places.append(('house on the road', hs))

    # ---- the worst places, one every 50 m
    for lab_, lst in places:
        seen = []
        for _, t, p in sorted(lst, key=lambda e: -e[0]):
            if len(seen) == 8: break
            if any(np.hypot(p[0] - a, p[-1] - b) < 50 for a, b in seen): continue
            seen.append((p[0], p[-1])); out.append('  %-17s km %5.2f  (%.0f, %.0f)  %s' % (lab_, km_of(p[0], p[-1]), p[0], p[-1], t))
    write_report(out, int(sum(len(l_) for a, l_ in places if a not in ('terrain', 'buried building'))) + int(sp.sum()))


if 'zone' in d.files: zone_check(); sys.exit()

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
# (the pieces of the ground welded first: at the border between two of them every vertex would look like a spike; cuts beside the side roads are no faults)
P = np.concatenate([v[t].reshape(-1, 3) for v, t in terr]).astype(np.float64); _, i, j = np.unique(np.round(P * 100).astype(np.int64), axis=0, return_index=True, return_inverse=True)
kdr = cKDTree(np.concatenate([np.c_[CX, CZ]] + [np.array(r['q'], float)[:, :2] for r in QA.get('side_roads', []) if len(r['q'])]))
P, cen, st, sl, sp, dev = terrain_faults(P[i], j.reshape(-1, 3), kdr, HW.max() + 2); spikes, steep, slivers = int(sp.sum()), int(st.sum()), int(sl.sum())
near_ = lambda p: kdc.query(p[[0, 2]])[0]; worst = [('spike %.1f m, %.0f m from the course' % (dev[a], near_(P[a])), P[a]) for a in np.where(sp)[0]] + [('steep, %.0f m from the course' % near_(cen[a]), cen[a]) for a in np.where(st)[0]]
worst.sort(key=lambda w: near_(w[1]))
out.append('terrain: %d spikes (> 1 m and > half the spacing), %d steep faces (> 60 deg, > 15 m from the roads), %d slivers' % (spikes, steep, slivers))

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
        if kt == 'GRASS' and yt > y + 0.03: on_top += 1; side_bad.append(('ground on top %.2f m' % (yt - y), (x, y, z)))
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
    if 'yt' in b and b['yt'] - np.percentile(gy[ok], 90) < 1.0: buried.append((b['id'] + ' eaves in the slope', float(np.percentile(gy[ok], 90) - b['yt']), ol[0]))          # the uphill side is under the ground up to the roof
    elif gy[ok].min() - b['ybase'] > 0.3: buried.append((b['id'], float(gy[ok].min() - b['ybase']), ol[0]))   # sunk all round
    if gy[ok].max() - b['ybase'] > 1.0: hill += 1            # one side cut into a slope (normal on a hillside)
    if 'y0_corners' in b and (b['y0_corners'] - gy[ok]).max() > 0.05: old_float += 1
out.append('buildings: %d checked, %d with a wall bottom above the ground (floating), %d sunk (base > 30 cm under the ground all round, or eaves less than 1 m out of the slope), %d cut into a slope'
           % (nb, len(floating), len(buried), hill) + ('  [corner-only base of the old builder: %d would float]' % old_float if nb else '  [no %s_qa.json]' % sid))

# ---- details
for lab, lst in (('hole', [(f'{o:+.0f} m', (x, z)) for s_, o, x, z in holes]), ('side road', [(a, (p[0], p[2])) for a, p in side_bad]),
                 ('floating building', [('osm %s gap %.2f m' % (i_, g), (p[0], p[1])) for i_, g, p in sorted(floating, key=lambda t: -t[1])]),
                 ('buried building', [('osm %s %.2f m' % (i_, g), (p[0], p[1])) for i_, g, p in buried]),
                 ('terrain', [(a, (p[0], p[2])) for a, p in worst])):
    for a, (x, z) in lst[:8]:
        out.append('  %-17s km %5.2f  (%.0f, %.0f)  %s' % (lab, km_of(x, z), x, z, a))
bad = len(holes) + gr_on_course + on_top + fl + len(floating) + spikes
write_report(out, bad)
