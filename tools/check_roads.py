"""Road continuity check of a built track: drives every road with vertical rays, on the final .kn5 (what AC loads).
usage: python tools/check_roads.py <id>   -> build/tracks/<id>_roads_report.txt

- the roads are the raw OpenStreetMap lines (not what the builder thinks it has built), so a road that was dropped,
  cut short or left with a gap at a junction is found
- interruption: something else than asphalt / dirt road under the ray
- step: the height jumps by more than 3 cm within 5 cm (the slope taken out): what a wheel feels as a kerb
- sharp crest / dip: the slope changes by more than 10 % within 50 cm (not a step; steep village lanes have them)
- open world ("zone" in <id>_centerline.npz): every road of the square is driven, up to 15 m from its edge
"""
import sys, os, re, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kn5
from rays import Rays
from paths import WORK as ROOT
from scipy.spatial import cKDTree

DS = 0.5; STEP_H = 0.05; RANGE = 200.0; EDGE = 15.0
ROADS = ('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'service', 'living_street', 'track',
         'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link')


def walk(n):
    yield n
    for c in n['ch']: yield from walk(c)


def runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def square_roads(d, qa):
    """open world: the roads the builder has laid inside the square, main road first: [(points x z, half width at each, main road?)]"""
    x0, x1, z0, z1 = d['zone']; L = [(np.c_[d['CX'], d['CZ']], d['HW'], True)] + [(np.array(r['q'], float)[:, :2], np.full(len(r['q']), float(r['wdt'])), False) for r in qa.get('side_roads', []) if len(r['q']) > 1]
    return [(q[a:b], w[a:b], m) for q, w, m in L for a, b in runs((q[:, 0] >= x0) & (q[:, 0] <= x1) & (q[:, 1] >= z0) & (q[:, 1] <= z1)) if b - a > 1]


def road_km(roads): return sum(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q, _, _ in roads) / 1000


def under(R, x, z, cap):
    """like R.top, but blind to everything higher than `cap` (the deck of a bridge over the road)"""
    y = np.full(len(x), -np.inf); kd = np.full(len(x), -1); r, t, yy = R.hits(x, z); ok = yy <= cap; r, t, yy = r[ok], t[ok], yy[ok]
    o = np.lexsort((yy, r)); y[r[o]] = yy[o]; kd[r[o]] = R.kind[t[o]]; return y, kd        # the last one written is the highest


def below_decks(R, q, y, k):
    """road passing under a bridge: where the top surface jumps up by more than 2.5 m and there is a road below it, that road counts.
    A bank across the road has no asphalt under it and stays an interruption"""
    f = np.isfinite(y); v = np.where(f, y, 0); a = np.where(f[1:] & f[:-1] & (np.abs(np.diff(v)) > 2.5))[0]
    if not len(a): return y, k
    y, k = y.copy(), k.copy(); e = np.r_[0, a + 1, len(y)]
    for a, b in zip(e[:-1], e[1:]):
        lo = [v[i] for i, j in ((a - 1, a), (b, b - 1)) if 0 <= i < len(v) and f[i] and v[j] - v[i] > 2.5]
        if len(lo) < (a > 0) + (b < len(v)): continue                       # higher than the road on both sides
        yy, kk = under(R, q[a:b, 0], q[a:b, 1], max(lo) + 2.0)
        if np.isin(kk, (0, 1)).mean() > 0.5: y[a:b], k[a:b] = yy, kk
    return y, k


def touched(P):
    """picks the triangles whose box touches one of the 3 m cells around the points P: all that the rays can hit, a small part of a zone"""
    C = Rays.C; g0 = np.floor(P.min(0) / C).astype(int) - 2; c = np.floor(P / C).astype(int) - g0; n = c.max(0) + 4; m = np.zeros(n, np.int32)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1): m[c[:, 0] + a, c[:, 1] + b] = 1
    s = np.zeros(n + 1, np.int32); s[1:, 1:] = m.cumsum(0).cumsum(1)

    def pick(t):
        lo, hi = (np.clip(np.floor(v / C).astype(int) - g0, 0, n - 1) for v in (t[:, :, [0, 2]].min(1), t[:, :, [0, 2]].max(1)))
        return t[s[hi[:, 0] + 1, hi[:, 1] + 1] - s[lo[:, 0], hi[:, 1] + 1] - s[hi[:, 0] + 1, lo[:, 1]] + s[lo[:, 0], lo[:, 1]] > 0]
    return pick


def main(sid, tris=None, course_edges=None):
    """tris: (triangles, kinds) to check instead of the .kn5 (quick tests of the builder)"""
    TR = os.path.join(ROOT, 'build', 'tracks'); d = np.load(os.path.join(TR, sid + '_centerline.npz'))
    C = np.c_[d['CX'], d['CZ']]; S, HW = d['S'], d['HW']; S0 = S[int(d['I_START'])]; kd = cKDTree(C)
    Z = d['zone'] if 'zone' in d.files else None      # open world: the whole square instead of the surroundings of the course
    if Z is not None: inside = lambda q: (q[:, 0] > Z[0] + EDGE) & (q[:, 0] < Z[1] - EDGE) & (q[:, 1] > Z[2] + EDGE) & (q[:, 1] < Z[3] - EDGE)
    else: inside = lambda q: kd.query(q)[0] < RANGE
    D = os.path.join(ROOT, 'data', 'stages', sid)
    la0, lo0 = json.load(open(os.path.join(D, 'meta.json')))['origin']; osm = json.load(open(os.path.join(D, 'osm_all.json')))
    mx, my = 111320.0 * math.cos(math.radians(la0)), 110574.0
    xz = {n: ((v[1] - lo0) * mx, -(v[0] - la0) * my) for n, v in osm['nodes'].items()}
    if course_edges is None:             # the stage itself is driven on its own (it is smoother than the OSM line in the hairpins)
        qa = os.path.join(TR, sid + '_qa.json'); course_edges = json.load(open(qa)).get('course_edges', []) if os.path.exists(qa) else []
    own = set(frozenset(map(str, e)) for e in course_edges)
    out = ['Road continuity check %s' % sid]; bad = []

    def drive(lines, label):
        """lines: (points every 50 cm, name)"""
        if not lines: return 0, 0
        n = [len(q) for q, _ in lines]; P = np.concatenate([q for q, _ in lines]); y, k = R.top(P[:, 0], P[:, 1]); o = 0; g_ = s_ = kink = 0; miss = 0.0
        for (q, nm), m in zip(lines, n):
            yy, kk = y[o:o + m], k[o:o + m]; o += m
            if Z is not None: yy, kk = below_decks(R, q, yy, kk)
            road = (kk == 0) | (kk == 1); near = inside(q)
            for a, b in runs(~road & near):
                g_ += 1; miss += (b - a) * DS; bad.append((label + ' interrupted', (b - a) * DS, q[(a + b) // 2], nm))
            j = np.zeros(m); ok = road[:-2] & road[1:-1] & road[2:] if m > 2 else np.zeros(0, bool)
            if m > 2: j[1:-1] = np.where(ok & near[1:-1], np.abs(np.where(np.isfinite(yy), yy, 0)[2:] - 2 * np.where(np.isfinite(yy), yy, 0)[1:-1] + np.where(np.isfinite(yy), yy, 0)[:-2]), 0)
            for a, b in runs(np.convolve(j > STEP_H, np.ones(3), 'same') > 0):
                c0, c1 = max(a - 1, 0), min(b + 1, m); f = np.arange(0, (c1 - c0 - 1) * DS + 1e-9, 0.05); x = np.arange(c0, c1) * DS - c0 * DS
                r = np.c_[np.interp(f, x, q[c0:c1, 0]), np.interp(f, x, q[c0:c1, 1])]; fy, fk = R.top(r[:, 0], r[:, 1]) if Z is None else under(R, r[:, 0], r[:, 1], yy[c0:c1].max() + 1.0); d_ = np.diff(fy); ok_ = (fk[1:] >= 0) & (fk[:-1] >= 0) & (fk[1:] < 2) & (fk[:-1] < 2)
                if not ok_.any(): continue
                d_ = np.where(ok_, np.abs(d_ - np.median(d_[ok_])), 0); h = float(d_.max())
                if h > 0.03: s_ += 1; bad.append((label + ' step', h, r[int(np.argmax(d_))], nm))
                else: kink += 1
        out.append('%-22s %6.1f km driven: %4d interruptions (%.0f m), %4d steps over 3 cm (highest %.0f cm), %4d sharp crests / dips' % (
            label, sum(n) * DS / 1000, g_, miss, s_, 100 * max([b[1] for b in bad if b[0] == label + ' step'], default=0), kink))
        return g_, s_

    def dense(p):
        """polyline -> points every 50 cm with their direction, its vertices kept"""
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; keep = np.r_[True, np.diff(L) > 1e-6]; p, L = p[keep], L[keep]
        s = np.linspace(0, L[-1], max(2, int(round(L[-1] / DS)) + 1)); return np.c_[np.interp(s, L, p[:, 0]), np.interp(s, L, p[:, 1])]

    ds = np.arange(0, S[-1], DS); q = np.c_[np.interp(ds, S, C[:, 0]), np.interp(ds, S, C[:, 1])]; t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True)
    hw = np.interp(ds, S, HW); lf = np.c_[t[:, 1], -t[:, 0]]
    lanes = [(q + lf * (hw * f)[:, None], 'lane %+.1f' % f) for f in (-0.6, 0.0, 0.6)]
    mid = []; lat = []; deg = {}               # roads meeting at every node (1 = dead end, 2 = just a bend)
    for w in osm['ways'].values():
        if w['tags'].get('highway') in ROADS:
            for a, b in zip(w['nodes'], w['nodes'][1:]): deg[str(a)] = deg.get(str(a), 0) + 1; deg[str(b)] = deg.get(str(b), 0) + 1
    vec = lambda a, b: (xz[b][0] - xz[a][0], xz[b][1] - xz[a][1])

    def trim(ns, k, e, bend):
        """metres left out at the end e (0 / 1) of the edge k: a dead end stops there, a sharp bend is rounded on the inside"""
        n = ns[k + e]
        if deg.get(n, 0) < 2: return 1.0
        if not bend or deg[n] > 2 or not 0 < k + e < len(ns) - 1: return 0.0
        u, v = np.array(vec(ns[k + e - 1], n)), np.array(vec(n, ns[k + e + 1])); c = u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        return 4.0 if c < 0.92 else 0.0
    for w in osm['ways'].values():
        t = w['tags']
        if t.get('highway') not in ROADS or t.get('tunnel', 'no') != 'no' or t.get('area') == 'yes': continue
        ns = [str(n) for n in w['nodes'] if str(n) in xz]; nm = t.get('name') or t['highway']; k = 0
        while k < len(ns) - 1:                 # parts of the way that are not the stage
            if frozenset(ns[k:k + 2]) in own: k += 1; continue
            e = k + 1
            while e < len(ns) - 1 and frozenset(ns[e:e + 2]) not in own: e += 1
            p = np.array([xz[n] for n in ns[k:e + 1]]); k0, k = k, e
            if (Z is None and kd.query(p)[0].min() > RANGE) or np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < 2: continue
            m_ = dense(p); a_, b_ = trim(ns, k0, 0, False), trim(ns, e - 1, 1, False); m_ = m_[int(a_ / DS):len(m_) - int(b_ / DS)]
            if len(m_) > 2: mid.append((m_, nm))
            for h, (a, b) in enumerate(zip(p[:-1], p[1:])):
                l_ = np.linalg.norm(b - a)
                if l_ < 4: continue
                u = (b - a) / l_; n_ = np.array([u[1], -u[0]])
                t0, t1 = trim(ns, k0 + h, 0, True), trim(ns, k0 + h, 1, True)
                if l_ - t0 - t1 < 2: continue
                for o in (-0.8, 0.8): lat.append((dense(np.array([a + u * t0, b - u * t1]) + n_ * o), nm))
    if Z is not None:                          # only what is inside the square
        lanes, mid, lat = ([(l_[a:b], nm) for l_, nm in g for a, b in runs(inside(l_)) if b - a > 2] for g in (lanes, mid, lat)); pick = touched(np.concatenate([l_ for l_, _ in lanes + mid + lat]))
    T = []; K = []; names = ['ROAD', 'DIRT', 'other']
    if tris is not None: T, K = [tris[0]], [tris[1]]
    for n in walk(kn5.read(os.path.join(TR, sid, sid + '.kn5'), with_geo=True)['root']) if tris is None else ():
        m = re.match(r'^\d+([A-Z]+)', n['name'])
        if 'v' not in n or not m or m.group(1) == 'WALL' or 'AIFIX' in n['name']: continue          # the invisible patches would hide a real gap
        t = n['v'][:, :3][n['idx'].reshape(-1, 3)]
        if Z is None: t = t.astype(np.float64); t = t[kd.query(t.mean(1)[:, [0, 2]], distance_upper_bound=RANGE + 60)[0] < np.inf]
        else: t = pick(t).astype(np.float64)
        T.append(t); K.append(np.full(len(t), names.index(m.group(1)) if m.group(1) in names[:2] else 2))
    R = Rays(np.concatenate(T), np.concatenate(K))
    tot = drive(lanes, 'course'); r1 = drive(mid, 'side roads, middle'); r2 = drive(lat, 'side roads, +-0.8 m')
    for what in sorted(set(b[0] for b in bad)):
        for _, v, p, nm in sorted((b for b in bad if b[0] == what), key=lambda b: -b[1])[:6]:
            i = kd.query(p)[1]; out.append('  %-32s km %5.2f, %3.0f m away  %.2f m  (%.0f, %.0f)  %s' % (what, (S[i] - S0) / 1000, np.linalg.norm(C[i] - p), v, p[0], p[1], nm))
    n = sum(tot) + sum(r1) + sum(r2); out.append('OK: roads are continuous' if n == 0 else 'points to check: %d' % n)
    open(os.path.join(TR, sid + '_roads_report.txt'), 'w', encoding='utf8').write('\n'.join(out) + '\n'); print('\n'.join(out))
    json.dump([(b[0], round(float(b[1]), 3), [round(float(c), 2) for c in b[2]], b[3]) for b in bad], open(os.path.join(TR, sid + '_roads_points.json'), 'w'))


if __name__ == '__main__': main(sys.argv[1])
