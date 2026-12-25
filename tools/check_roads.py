"""Road continuity check of a built track: drives every road with vertical rays, on the final .kn5 (what AC loads).
usage: python tools/check_roads.py <id>   -> build/tracks/<id>_roads_report.txt

- the roads are the raw OpenStreetMap lines (not what the builder thinks it has built), so a road that was dropped,
  cut short or left with a gap at a junction is found
- interruption: something else than asphalt / dirt road under the ray. Where the road is built a little beside the OSM line (smoothed corners,
  narrow streets between houses) the ray follows the built road, 30 cm inside its edge; where no road is built within 3 m it stays on the line
- a passage under the road that is only a closed mouth is not driven; one that is open is
- junctions: every roundabout and the 40 widest junctions over their whole width: grass, holes, walls and posts on the asphalt, steps
- step: the height jumps by more than 3 cm within 5 cm (the slope taken out): what a wheel feels as a kerb
- twisted roads: pieces of asphalt steeper than 45 %, side roads that lean sideways by more than 15 %, ends that hang in the air (more than 40 cm
  over whatever comes 60 cm further on)
- sharp crest / dip: the slope changes by more than 10 % within 50 cm (not a step; steep village lanes have them)
- open world ("zone" in <id>_centerline.npz): every road of the square is driven, up to 15 m from its edge
"""
import sys, os, re, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kn5
from rays import Rays
from paths import WORK as ROOT, metres_per_degree
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import connected_components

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


def junctions(osm, xz, own, inside, R, WT, built, C, d, HW, bad):
    """full width of every roundabout and of the 40 widest junctions: what stands on the asphalt that the builder says it has laid"""
    G = []; arms = {}; out = []; wd = {'motorway': 9, 'trunk': 8, 'primary': 7, 'secondary': 6, 'tertiary': 5, 'unclassified': 4, 'residential': 4, 'service': 1, 'track': .5}
    for w in osm['ways'].values():
        t = w['tags']; ns = [str(n) for n in w['nodes'] if str(n) in xz]
        if t.get('highway') not in ROADS or not ns: continue
        for k, n in enumerate(ns): arms.setdefault(n, []).append((2 if 0 < k < len(ns) - 1 else 1, wd.get(t['highway'].replace('_link', ''), 3), t.get('name') or t['highway']))
        if t.get('junction') in ('roundabout', 'circular'):
            s = set(ns)
            for g in [g for g in G if g & s]: G.remove(g); s |= g
            G.append(s)
    J = []
    for g in G:
        p = np.array([xz[n] for n in g]); a = np.c_[2 * p, np.ones(len(p))]; s = np.linalg.lstsq(a, (p ** 2).sum(1), rcond=None)[0]; c = s[:2]; r = float(np.sqrt(max(s[2] + c @ c, 1)))
        if len(g) > 3 and 3 < r < 60 and inside(c[None])[0]: J.append(('roundabout', c, r, r + 9))
    L = sorted(((sum(a * b for a, b, _ in v), n, v) for n, v in arms.items() if sum(a for a, _, _ in v) > 2 and any(b > 1 for _, b, _ in v)), key=lambda x: -x[0]); k = 0
    for _, n, v in L:
        p = np.array(xz[n])
        if k >= 40: break
        if not inside(p[None])[0] or any(np.linalg.norm(p - j[1]) < j[3] + 9 for j in J): continue
        J.append((' / '.join(sorted({x[2] for x in v}))[:44], p, 0.0, 13.0)); k += 1
    if not J: return []
    q0 = [np.arange(0, d['S'][-1], 0.5)]; q0 = np.c_[np.interp(q0[0], d['S'], C[:, 0]), np.interp(q0[0], d['S'], C[:, 1])]; t0 = np.gradient(q0, axis=0); t0 /= np.linalg.norm(t0, axis=1, keepdims=True); hw0 = np.interp(np.arange(0, d['S'][-1], 0.5), d['S'], HW); rows = [(q0, t0, hw0, hw0)] + ([built] if built is not None else [])
    WT = np.concatenate(WT) if WT else np.zeros((0, 3, 3)); nb = 0
    for nm, c, r, reach in J:
        P = []
        for Q, T_, wl, wr in rows:
            m = np.linalg.norm(Q - c, axis=1) < reach; m &= (np.linalg.norm(Q - c, axis=1) > r - 1) if r else True
            for o in np.arange(-6, 6.01, 0.5): k = m & (o < wl - 0.35) & (o > -wr + 0.35); P.append(Q[k] + np.c_[T_[k][:, 1], -T_[k][:, 0]] * o)
        if r: a = np.arange(0, 2 * np.pi, 0.5 / r); P += [c + np.c_[np.cos(a), np.sin(a)] * x for x in np.arange(r - 3.0, r + 3.1, 0.5) if x > 0.5]
        P = np.concatenate(P)
        if not len(P): continue
        y, k = R.top(P[:, 0], P[:, 1]); f = np.isfinite(y); y = np.where(f, y, 0); grass = f & (k > 1); hole = ~f; wall = np.zeros(len(P), bool); med = np.median(y[f]) if f.any() else 0
        W_ = WT[np.abs(WT[:, :, [0, 2]].mean(1) - c).max(1) < reach + 12] if len(WT) else WT
        if len(W_):
            top = np.sort(W_[:, :, 1], 1)[:, 2]; t2, z = Rays(W_, None), 0; h = t2.hits(P[:, 0], P[:, 1]); s = (h[2] - y[h[0]] > 0.25) & (h[2] - y[h[0]] < 2.0); wall[h[0][s]] = True
            wall &= ~(np.minimum(*(np.hypot(P[:, 0] - C[i_, 0], P[:, 1] - C[i_, 1]) for i_ in (0, -1))) < 7.0)          # (the row of blocks that closes the course)
        kd = cKDTree(P); pr = kd.query_pairs(0.51, output_type='ndarray'); st = np.zeros(len(P), bool)
        if len(pr): dy = np.abs(y[pr[:, 0]] - y[pr[:, 1]]) / np.maximum(np.linalg.norm(P[pr[:, 0]] - P[pr[:, 1]], axis=1), 0.2); b = (dy > 0.45) & (dy < 6) & ~(grass | hole)[pr].any(1); st[pr[b, 0]] = True
        n = [int(x.sum()) for x in (grass, hole, wall, st)]
        if max(n) > 0: b = np.where(grass | hole | wall | st)[0][0]; bad.append(nm); out.append('  %-44s (%.0f, %.0f)  grass %d, hole %d, wall %d, step %d of %d points, first (%.1f, %.1f)' % (nm, c[0], c[1], *n, len(P), *P[b]))
    nr = sum(j[2] > 0 for j in J); return ['junctions over their whole width: %d roundabouts and %d junctions, %d with something on the asphalt' % (nr, len(J) - nr, len(out))] + out


def twisted(T, K, R, built, inside):
    """-> (lines of the report, list of faults) for asphalt that is rolled over or lifted"""
    A = T[K < 2]; n = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]); s = np.hypot(n[:, 0], n[:, 2]) / np.maximum(np.abs(n[:, 1]), 1e-9); m = (s > 0.45) & (np.linalg.norm(n, axis=1) > 0.3)
    c, s = A[m].mean(1), s[m]; ok = inside(c[:, [0, 2]]) if len(c) else np.zeros(0, bool); c, s = c[ok], s[ok]; F = []

    def places(P, v, what, unit):
        g = connected_components(cKDTree(P).sparse_distance_matrix(cKDTree(P), 8.0))[1] if len(P) else np.zeros(0, int)
        for k in range(g.max() + 1 if len(g) else 0): j = np.where(g == k)[0]; w = j[np.argmax(v[j])]; F.append((what, float(v[w]), P[w], '%d %s' % (len(j), unit)))
        return g.max() + 1 if len(g) else 0
    a = places(c[:, [0, 2]], s, 'steep asphalt', 'pieces'); q_, x_, e_, d_ = [], [], [], []
    for r in built:
        if 'yl' not in r: continue
        q, yl, yr, wl, wr = (np.array(r[k], float) for k in ('q', 'yl', 'yr', 'wl', 'wr')); q_.append(q); x_.append(np.abs(yl - yr) / np.maximum(wl + wr, 1.0))
        if r['bridge']: continue
        for i, j in ((0, 1), (-1, -2)):
            t = q[i] - q[j]; t = t / (np.linalg.norm(t) + 1e-9); lf = np.array([t[1], -t[0]]); w = 0.7 * min(wl[i], wr[i]); y0 = (yl[i] + yr[i]) / 2
            p = np.array([q[i] + t * 0.6 + lf * o for o in (-w, 0.0, w)]); r_, _, y = R.hits(p[:, 0], p[:, 1]); e_.append(q[i])
            d_.append(max(y0 - max((z for z in y[r_ == k] if z < y0 + 0.4), default=y0) for k in range(3)))
    b = h_ = 0
    if q_:
        q_, x_, e_, d_ = np.concatenate(q_), np.concatenate(x_), np.array(e_), np.array(d_); k = (x_ > 0.15) & inside(q_); b = places(q_[k], x_[k], 'leans sideways', 'cross-sections'); k = (d_ > 0.4) & inside(e_); h_ = places(e_[k], d_[k], 'end in the air', 'ends')
    out = ['twisted roads: %d places with asphalt steeper than 45%% (%d pieces), %s' % (a, len(c), '%d that lean sideways by more than 15%%, %d ends in the air' % (b, h_) if len(q_) else 'built before the heights of the edges were saved: lean and ends not checked')]
    for w, v, p, u in [f for w_ in ('steep asphalt', 'leans sideways', 'end in the air') for f in sorted((f for f in F if f[0] == w_), key=lambda f: -f[1])[:6]]:
        out.append('  %-15s %s  (%.0f, %.0f)  %s' % (w, '%.2f m' % v if w == 'end in the air' else '%.0f%%' % (100 * v), p[0], p[1], u))
    return out, F


def main(sid, tris=None, course_edges=None):
    """tris: (triangles, kinds) to check instead of the .kn5 (quick tests of the builder)"""
    TR = os.path.join(ROOT, 'build', 'tracks'); d = np.load(os.path.join(TR, sid + '_centerline.npz'))
    C = np.c_[d['CX'], d['CZ']]; S, HW = d['S'], d['HW']; S0 = S[int(d['I_START'])]; kd = cKDTree(C)
    Z = d['zone'] if 'zone' in d.files else None      # open world: the whole square instead of the surroundings of the course
    if Z is not None: inside = lambda q: (q[:, 0] > Z[0] + EDGE) & (q[:, 0] < Z[1] - EDGE) & (q[:, 1] > Z[2] + EDGE) & (q[:, 1] < Z[3] - EDGE)
    else: inside = lambda q: kd.query(q)[0] < RANGE
    D = os.path.join(ROOT, 'data', 'stages', sid)
    la0, lo0 = json.load(open(os.path.join(D, 'meta.json')))['origin']; osm = json.load(open(os.path.join(D, 'osm_all.json')))
    if os.path.exists(os.path.join(D, 'osm_access.json')):          # the small roads added from the regional map
        import access; N_ = {int(k): v for k, v in osm['nodes'].items()}
        with open(os.path.join(D, 'osm_access.json'), encoding='utf8') as f: access.merge(N_, osm['ways'], json.load(f))
        osm['nodes'] = {str(k): v for k, v in N_.items()}
    mx, my = metres_per_degree(la0)
    xz = {n: ((v[1] - lo0) * mx, -(v[0] - la0) * my) for n, v in osm['nodes'].items()}
    if course_edges is None:             # the stage itself is driven on its own (it is smoother than the OSM line in the hairpins)
        qa = os.path.join(TR, sid + '_qa.json'); course_edges = json.load(open(qa)).get('course_edges', []) if os.path.exists(qa) else []
    own = set(frozenset(map(str, e)) for e in course_edges); qa = os.path.join(TR, sid + '_qa.json'); qa = json.load(open(qa)) if os.path.exists(qa) else {}
    B = [r for r in qa.get('side_roads', []) if len(r['q']) > 1]; built = None; shifted = [0.0]; opened = np.array([u[:2] for u in qa.get('underpasses', [])]).reshape(-1, 2)
    if B:
        q_ = [np.array(r['q'], float) for r in B]; t_ = [np.gradient(q, axis=0) for q in q_]; t_ = np.concatenate(t_); t_ /= np.linalg.norm(t_, axis=1, keepdims=True) + 1e-9; wd = lambda k: np.concatenate([np.array(r.get(k, [r['wdt']] * len(r['q'])), float) for r in B])
        built = (np.concatenate(q_), t_, wd('wl'), wd('wr')); bkd = cKDTree(built[0])

    def onto(q):
        """the points of an OSM line, moved sideways onto the road that has been built along it"""
        if built is None or len(q) < 2: return q
        Q, T_, wl, wr = built; t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; d, j = bkd.query(q, k=min(8, len(Q)), distance_upper_bound=5.0); f = np.isfinite(d); j = np.minimum(j, len(Q) - 1); v = q[:, None] - Q[j]; lf = np.stack([T_[j][..., 1], -T_[j][..., 0]], -1)
        al, la = (v * T_[j]).sum(-1), (v * lf).sum(-1); f &= (np.abs(al) < 1.4) & (np.abs((T_[j] * t[:, None]).sum(-1)) > 0.7) & (np.abs(la) < 3.2); g = np.clip(la, -wr[j] + 0.3, wl[j] - 0.3); mv = np.where(f, np.abs(g - la), np.inf); b = np.argmin(mv, 1); i = np.arange(len(q)); m = f[i, b]
        out_ = q.copy(); out_[m] += (lf[i, b] * (g - la)[i, b][:, None])[m]; shifted[0] += float((mv[i, b][m] > 0.5).sum()) * DS; return out_
    out = ['Road continuity check %s' % sid]; bad = []; crests = []

    corner = [0]

    def sharp_turn(q, a, b):
        i = np.arange(max(a - 1, 2), min(b + 1, len(q) - 2)); u, v = q[i] - q[i - 2], q[i + 2] - q[i]
        return len(i) > 0 and bool((np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))) > np.radians(25)).any())

    def drive(lines, label):
        """lines: (points every 50 cm, name)"""
        if not lines: return 0, 0
        n = [len(q) for q, _ in lines]; P = np.concatenate([q for q, _ in lines]); y, k = R.top(P[:, 0], P[:, 1]); o = 0; g_ = s_ = kink = 0; miss = 0.0
        for (q, nm), m in zip(lines, n):
            yy, kk = y[o:o + m], k[o:o + m]; o += m
            yy, kk = below_decks(R, q, yy, kk)
            road = (kk == 0) | (kk == 1); near = inside(q)
            for a, b in runs(~road & near):
                g_ += 1; miss += (b - a) * DS; bad.append((label + ' interrupted', (b - a) * DS, q[(a + b) // 2], nm))
            j = np.zeros(m); ok = road[:-2] & road[1:-1] & road[2:] if m > 2 else np.zeros(0, bool)
            if m > 2: j[1:-1] = np.where(ok & near[1:-1], np.abs(np.where(np.isfinite(yy), yy, 0)[2:] - 2 * np.where(np.isfinite(yy), yy, 0)[1:-1] + np.where(np.isfinite(yy), yy, 0)[:-2]), 0)
            for a, b in runs(np.convolve(j > STEP_H, np.ones(3), 'same') > 0):
                c0, c1 = max(a - 1, 0), min(b + 1, m); f = np.arange(0, (c1 - c0 - 1) * DS + 1e-9, 0.05); x = np.arange(c0, c1) * DS - c0 * DS
                r = np.c_[np.interp(f, x, q[c0:c1, 0]), np.interp(f, x, q[c0:c1, 1])]; fy, fk = under(R, r[:, 0], r[:, 1], yy[c0:c1].max() + 1.0); d_ = np.diff(fy); ok_ = (fk[1:] >= 0) & (fk[:-1] >= 0) & (fk[1:] < 2) & (fk[:-1] < 2)
                if not ok_.any(): continue
                d_ = np.where(ok_, np.abs(d_ - np.median(d_[ok_])), 0); h = float(d_.max())
                if h > 0.03: s_ += 1; bad.append((label + ' step', h, r[int(np.argmax(d_))], nm))
                elif sharp_turn(q, a, b): corner[0] += 1          # (the OSM line turns on the spot, from a flat road into a steep one: no car does that)
                else: kink += 1; crests.append((label + ' crest / dip', float(j[a:b].max() / DS * 100), q[min((a + b) // 2, m - 1)], nm))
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
    def is_open(w): p = np.array([xz[str(n)] for n in w['nodes'] if str(n) in xz]); return len(opened) and len(p) and np.linalg.norm(opened[:, None] - np.r_[p, [p.mean(0)]][None], axis=2).min() < 9
    tun = {str(n) for w in osm['ways'].values() if w['tags'].get('highway') in ROADS and w['tags'].get('tunnel', 'no') != 'no' and not is_open(w) for n in (w['nodes'][0], w['nodes'][-1])}
    vec = lambda a, b: (xz[b][0] - xz[a][0], xz[b][1] - xz[a][1])

    def trim(ns, k, e, bend):
        """metres left out at the end e (0 / 1) of the edge k: a dead end stops there, a sharp bend is rounded on the inside"""
        n = ns[k + e]
        if n in tun: return 5.0
        if deg.get(n, 0) < 2: return 1.0
        if not bend or deg[n] > 2 or not 0 < k + e < len(ns) - 1: return 0.0
        u, v = np.array(vec(ns[k + e - 1], n)), np.array(vec(n, ns[k + e + 1])); c = u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9)
        return 4.0 if c < 0.92 else 0.0
    for w in osm['ways'].values():
        t = w['tags']
        if t.get('highway') not in ROADS or t.get('tunnel', 'no') != 'no' and not is_open(w) or t.get('area') == 'yes': continue
        ns = [str(n) for n in w['nodes'] if str(n) in xz]; nm = t.get('name') or t['highway']; k = 0
        while k < len(ns) - 1:                 # parts of the way that are not the stage
            if frozenset(ns[k:k + 2]) in own: k += 1; continue
            e = k + 1
            while e < len(ns) - 1 and frozenset(ns[e:e + 2]) not in own: e += 1
            p = np.array([xz[n] for n in ns[k:e + 1]]); k0, k = k, e
            if (Z is None and kd.query(p)[0].min() > RANGE) or np.linalg.norm(np.diff(p, axis=0), axis=1).sum() < 2: continue
            m_ = dense(p); a_, b_ = trim(ns, k0, 0, False), trim(ns, e - 1, 1, False); m_ = m_[int(a_ / DS):len(m_) - int(b_ / DS)]
            if t.get('tunnel', 'no') != 'no': u = (m_[-1] - m_[0]) / (np.linalg.norm(m_[-1] - m_[0]) + 1e-9); x = np.arange(9.0, 0, -DS)[:, None]; m_ = np.r_[m_[0] - u * x, m_, m_[-1] + u * x[::-1]]          # (from the open road to the open road)
            if len(m_) > 2: mid.append((m_, nm))
            for h, (a, b) in enumerate(zip(p[:-1], p[1:])):
                l_ = np.linalg.norm(b - a)
                if l_ < 4: continue
                u = (b - a) / l_; n_ = np.array([u[1], -u[0]])
                t0, t1 = trim(ns, k0 + h, 0, True), trim(ns, k0 + h, 1, True)
                if l_ - t0 - t1 < 2: continue
                for o in (-0.8, 0.8): lat.append((dense(np.array([a + u * t0, b - u * t1]) + n_ * o), nm))
    if Z is not None:                          # only what is inside the square
        lanes, mid, lat = ([(l_[a:b], nm) for l_, nm in g for a, b in runs(inside(l_)) if b - a > 2] for g in (lanes, mid, lat)); pick = touched(np.concatenate([l_ + d_ for l_, _ in lanes + mid + lat for d_ in ([0, 0], [3.5, 3.5], [-3.5, 3.5], [3.5, -3.5], [-3.5, -3.5])]))
    mid, lat = ([(onto(l_), nm) for l_, nm in g] for g in (mid, lat)); T = []; K = []; names = ['ROAD', 'DIRT', 'other']; WT = []
    if tris is not None: T, K = [tris[0]], [tris[1]]
    for n in walk(kn5.read(os.path.join(TR, sid, sid + '.kn5'), with_geo='map')['root']) if tris is None else ():
        m = re.match(r'^\d+([A-Z]+)', n['name'])
        if 'v' in n and m and m.group(1) == 'WALL': WT.append(n['v'][:, :3][n['idx'].reshape(-1, 3)].astype(float))
        if 'v' not in n or not m or m.group(1) == 'WALL' or 'AIFIX' in n['name']: continue          # the invisible patches would hide a real gap
        t = n['v'][:, :3][n['idx'].reshape(-1, 3)]
        if Z is None: t = t.astype(np.float64); t = t[kd.query(t.mean(1)[:, [0, 2]], distance_upper_bound=RANGE + 60)[0] < np.inf]
        else: t = pick(t).astype(np.float64)
        T.append(t); K.append(np.full(len(t), names.index(m.group(1)) if m.group(1) in names[:2] else 2))
    R = Rays(np.concatenate(T), np.concatenate(K))
    tot = drive(lanes, 'course'); r1 = drive(mid, 'side roads, middle'); r2 = drive(lat, 'side roads, +-0.8 m')
    if shifted[0]: out.append('  %.0f m followed on the built road, more than 50 cm beside the OSM line' % shifted[0])
    out += junctions(osm, xz, own, inside, R, WT, built, C, d, HW, tot_bad := [])
    tw, faults = twisted(R.T, R.kind, R, B, inside); out += tw
    if corner[0]: out.append('  %d more changes of slope where the OSM line itself turns by more than 25 degrees within 2 m' % corner[0])
    for _, v, p, nm in sorted(crests, key=lambda b: -b[1])[:8]: out.append('  slope changes by %.0f%% within 50 cm  (%.0f, %.0f)  %s' % (v, p[0], p[1], nm))
    for what in sorted(set(b[0] for b in bad)):
        for _, v, p, nm in sorted((b for b in bad if b[0] == what), key=lambda b: -b[1])[:6]:
            i = kd.query(p)[1]; out.append('  %-32s km %5.2f, %3.0f m away  %.2f m  (%.0f, %.0f)  %s' % (what, (S[i] - S0) / 1000, np.linalg.norm(C[i] - p), v, p[0], p[1], nm))
    n = sum(tot) + sum(r1) + sum(r2) + len(tot_bad); out.append('OK: roads are continuous' if n == 0 else 'points to check: %d' % n)
    open(os.path.join(TR, sid + '_roads_report.txt'), 'w', encoding='utf8').write('\n'.join(out) + '\n'); print('\n'.join(out))
    json.dump([(b[0], round(float(b[1]), 3), [round(float(c), 2) for c in b[2]], b[3]) for b in bad + crests + faults], open(os.path.join(TR, sid + '_roads_points.json'), 'w'))


if __name__ == '__main__': main(sys.argv[1])
