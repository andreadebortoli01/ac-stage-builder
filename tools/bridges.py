"""What holds a bridge up, for the course and for the side roads: edge beams with a drip lip, slab or longitudinal beams, piers with cross-head and
bearings, abutments with wing walls that go down into the ground, bare soil under the deck; stone arches for short bridges of small roads.
Runs on the finished ground of build_track.py (M). Nothing hangs lower than the old flat deck did (1.3 m under the course, 0.9 m under a side road)."""
import math
import numpy as np
from scipy.spatial import cKDTree
import road_network
from facades import bc1, noise, normal_map, photo

UP = np.array([0, 1.0, 0]); LIP = 0.13; OUT = 0.41          # drip lip; side roads: the edge beam stands this far out of the asphalt


def soffit(on=True, what='color'):
    """4 x 4 m of old concrete seen from below: marks of the boards, damp patches with a white rim, rust at the bars that show"""
    S = 1024; y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S * 4; b = (x / 0.2).astype(int) % 20; r = np.random.default_rng(611)
    if what == 'normal': return bc1(normal_map(np.where((x % 0.2 < 0.008) | (y % 2.0 < 0.012), -0.006, 0) + 0.002 * noise(S, S, 0.5, 612), S / 4, S / 4, 512))
    c = np.array((138, 134, 125.)) * (r.uniform(0.93, 1.06, 20)[b] * (1 + 0.05 * noise(S, S, 1.3, 613) + 0.03 * noise(S, S, 0.5, 614, 6.0)))[..., None] * photo('concrete', S, S, (2, 2), 0.9, on)
    c *= np.where((x % 0.2 < 0.007) | (y % 2.0 < 0.012), 0.72, 1)[..., None]; n = noise(S, S, 1.5, 615) + 0.18 * noise(S, S, 0.5, 616); w = np.clip((n - 0.65) * 1.1, 0, 1)[..., None]; rim = np.exp(-((n - 0.74) / 0.10) ** 2)[..., None] * 0.30
    c = c * (1 - w * np.array((.34, .33, .30))) * (1 - rim) + np.array((190, 186, 174.)) * rim; u = np.clip(noise(S, S, 0.9, 617, 3.0) - 1.9, 0, 1)[..., None] * 0.7; return bc1(c * (1 - u) + np.array((128, 78, 46)) * u)


def _len(q): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(q, float), axis=0), axis=1))]


class Build:
    def __init__(self, M):
        self.M = M; self.mb = {k: M.MB() for k in ('wall_conc', 'wall_stone', 'soffit', 'gutter')}; self.phys = M.MB(); self.dirt = []; self.stat = {}
        Q, Y, W = [np.c_[M.CX, M.CZ]], [M.H], [M.HW]
        for s in M.SIDE_STRIPS: Q.append(s['q']); Y.append(s['y5'][2]); W.append(np.maximum(s['wl'], s['wr']))
        self.Y, self.W = np.concatenate(Y), np.concatenate(W); self.kd = cKDTree(np.concatenate(Q))

    def count(self, k): self.stat[k] = self.stat.get(k, 0) + 1

    def under(self, P, y):
        """metres between the points P (x, z) and the edge of the roads that pass well below the height y (inf = none)"""
        d, j = self.kd.query(np.atleast_2d(P), k=min(24, self.kd.n), distance_upper_bound=25.0); ok = np.isfinite(d); j = np.minimum(j, self.kd.n - 1); return np.where(ok & (self.Y[j] < np.atleast_1d(y)[:, None] - 2.5), d - self.W[j], np.inf).min(1)

    # ---- pieces
    def band(self, m, A, B, nr, u, v):
        """strip between the lines A and B; nr: outward normal of every row, u along (metres / tile), v = values at A and at B"""
        n = len(A); nr = np.broadcast_to(np.asarray(nr, float), (n, 3)); P = np.r_[A, B]; col = lambda a: np.broadcast_to(np.asarray(a, float), (n,)); self.mb[m].add(P, np.r_[nr, nr], np.c_[np.r_[u, u], np.r_[col(v[0]), col(v[1])]], self.M.facing(P, self.M.strip_tris(2, n), np.repeat(nr[:-1], 2, 0)))

    def box(self, m, c, f, sz, tile=4.0, bottom=True):
        """block around c, f = forward (level), sz = width, height, depth"""
        f = np.asarray(f, float); r = np.array([f[2], 0, -f[0]]); w, h, d = np.asarray(sz, float) / 2
        for n, a, la, b, lb, o in ((f, r, w, UP, h, d), (-f, r, w, UP, h, d), (r, f, d, UP, h, w), (-r, f, d, UP, h, w), (UP, r, w, f, d, h)) + (((-UP, r, w, f, d, h),) if bottom else ()):
            P = np.array([c + n * o + a * la * s + b * lb * t for s, t in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); self.mb[m].add(P, np.tile(n, (4, 1)), np.array([(-la, lb), (la, lb), (la, -lb), (-la, -lb)]) / tile + 0.5, self.M.facing(P, np.array([0, 1, 2, 0, 2, 3]), n))

    def slab(self, m, A, B, th, low, tile=3.0):
        """standing wall from A to B (x, y of its top, z), th thick, down to the height low; the top may slope"""
        A, B = np.asarray(A, float), np.asarray(B, float); d = (B - A) * [1, 0, 1]; L = np.linalg.norm(d)
        if L < 0.05: return
        d /= L; n = np.array([d[2], 0, -d[0]]); T = [A + n * th / 2, B + n * th / 2, B - n * th / 2, A - n * th / 2]; D = [np.array([p[0], low, p[2]]) for p in T]; top = max(A[1], B[1])
        for i, nr in ((0, n), (1, d), (2, -n), (3, -d)):
            j = (i + 1) % 4; P = np.array([T[i], T[j], D[j], D[i]]); w = L if i % 2 == 0 else th; self.mb[m].add(P, np.tile(nr, (4, 1)), np.array([(0, top - T[i][1]), (w, top - T[j][1]), (w, top - low), (0, top - low)]) / tile, self.M.facing(P, np.array([0, 1, 2, 0, 2, 3]), nr))
        P = np.array(T); self.mb[m].add(P, np.tile(UP, (4, 1)), np.array([(0, .004), (L / tile, .004), (L / tile, .03), (0, .03)]), self.M.orient_up(P, np.array([0, 1, 2, 0, 2, 3])))

    # ---- a whole bridge
    def bridge(self, q, lf, wl, wr, yl, yr, name, tags, deep, small):
        """q centre line, lf left vectors, wl / wr distance of the outer faces, yl / yr height of the upper side there; deep: how far the deck may reach down"""
        s = _len(q); L = s[-1]
        if L < 2: return None
        low = np.stack([(yl if o > 0 else yr) - self.M.terrain_h(*(q + lf * (o * np.where(o > 0, wl, wr))[:, None]).T) for o in (1.0, 0.5, 1e-3, -0.5, -1.0)]).max(0) > 0.7          # only where there is a hollow under it: at its ends the mapped bridge often lies on the ground
        if small and not low.any(): self.count('level with the ground'); return None
        i = np.where(low | (not small))[0]; a, b = max(s[i[0]] - 1.0, 0), min(s[i[-1]] + 1.0, L)
        if b - a > 3 and b - a < L - 1: t = np.unique(np.r_[a, s[(s > a) & (s < b)], b]); f = lambda v: np.interp(t, s, v); q, lf, wl, wr, yl, yr = np.c_[f(q[:, 0]), f(q[:, 1])], np.c_[f(lf[:, 0]), f(lf[:, 1])], f(wl), f(wr), f(yl), f(yr); s = _len(q); L = s[-1]
        t = np.unique(np.r_[np.arange(0, L, 1.0 if small else 2.0), L]); f = lambda a: np.interp(t, s, a); q = np.c_[f(q[:, 0]), f(q[:, 1])]; lf = np.c_[f(lf[:, 0]), f(lf[:, 1])]; lf /= np.linalg.norm(lf, axis=1, keepdims=True); wl, wr, yl, yr = f(wl), f(wr), f(yl), f(yr); n = len(t)
        X = dict(q=q, lf=lf, wl=wl, wr=wr, yl=yl, yr=yr, s=t, n=n); X['tg'] = np.c_[-lf[:, 1], lf[:, 0]]; X['tg'] *= np.sign(((q[-1] - q[0]) * X['tg']).sum(1).mean() or 1)
        def pt(o, dy=0.0, k=slice(None)):
            """points at the offset o (left +) under the plane of the deck"""
            o = np.broadcast_to(np.asarray(o, float), (n,))[k]; a = (o + wr[k]) / (wl[k] + wr[k]); p = q[k] + lf[k] * o[:, None]; return np.c_[p[:, 0], yr[k] + (yl[k] - yr[k]) * a + dy, p[:, 1]]
        G = np.stack([self.M.terrain_h(*pt(o)[:, [0, 2]].T) for o in (wl, wl / 2, np.zeros(n), -wr / 2, -wr)]); road = np.stack([self.under(pt(o)[:, [0, 2]], pt(o)[:, 1]) for o in (wl / 2, np.zeros(n), -wr / 2)]).min(0); y = (yl + yr) / 2; room = y - G.min(0); passes = (road < 0).any(); X.update(pt=pt, G=G, road=road)
        st = tags.get('bridge:structure', ''); wd = float((wl + wr).mean()); arch = (st == 'arch' or not st and wd < 7.4 and tags.get('highway') not in ('primary', 'secondary', 'motorway', 'trunk') and tags.get('bridge:material') not in ('concrete', 'steel', 'wood')) and small and 3.5 < L < 15 and not passes and room.max() > 1.9
        X['m'] = 'wall_stone' if arch else 'wall_conc'
        if room.max() > deep + 0.25: self.arch(X, L, room.max()) if arch else self.deck(X, L, wd, room, deep)
        else: self.edges(X, 0.45)
        self.count('arches' if arch else 'decks'); self.ground(X)
        return X

    def edges(self, X, fall):
        """edge beams: outer face, drip lip, underside of the overhang"""
        n, s, lf, pt = X['n'], X['s'], X['lf'], X['pt']; o3 = np.c_[lf[:, 0], np.zeros(n), lf[:, 1]]
        for w, sg in ((X['wl'], 1), (X['wr'], -1)):
            w = w * sg; self.band(X['m'], pt(w), pt(w, -fall), o3 * sg, s / 3, (0.06, 0.06 + fall / 3)); self.band('soffit', pt(w, -fall), pt(w - LIP * sg, -fall), -UP, s / 4, (0, 0.04)); self.band('soffit', pt(w - LIP * sg, -fall), pt(w - LIP * sg, 0.1 - fall), -o3 * sg, s / 4, (0.04, 0.08))
        self.band('soffit', pt(X['wl'] - LIP, 0.1 - fall), pt(LIP - X['wr'], 0.1 - fall), -UP, s / 4, (0, (X['wl'] + X['wr']) / 4))
        for k, j in ((0, 1), (-1, -2)):          # the two ends
            A = np.array([pt(X['wl'])[k], pt(-X['wr'])[k], pt(-X['wr'], -fall)[k], pt(X['wl'], -fall)[k]]); d = (X['q'][k] - X['q'][j]); d = np.array([d[0], 0, d[1]]) / (np.linalg.norm(d) + 1e-9); self.mb[X['m']].add(A, np.tile(d, (4, 1)), np.array([(0, .06), (1, .06), (1, .2), (0, .2)]), self.M.facing(A, np.array([0, 1, 2, 0, 2, 3]), d))

    def ledge(self, X):
        """side roads: concrete edge between the asphalt and the outer face"""
        for w, sg in ((X['wl'], 1), (X['wr'], -1)): self.band(X['m'], X['pt'](w * sg), X['pt']((w - OUT - 0.04) * sg), UP, X['s'] / 3, (0.004, 0.03))

    def deck(self, X, L, wd, room, deep):
        n, s, pt, lf, tg = X['n'], X['s'], X['pt'], X['lf'], X['tg']; g = X['G']; v3 = lambda d: np.array([d[0], 0.0, d[1]])
        # piers: as far apart as the road below lets them, only where the ground is well under the deck
        inset = min(0.8, L / 8); a, b = inset, L - inset; want = max(0, math.ceil((b - a) / 19.0) - 1); piers = []
        for i in range(want):
            c = a + (b - a) * (i + 1) / (want + 1); T = c + np.array([0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6.0])
            for x in T:
                k = int(np.abs(s - x).argmin())
                if X['road'][k] > 1.6 and room[k] > deep + 1.4 and all(abs(s[k] - p) > 6 for p, _ in piers): piers.append((s[k], k)); break
        stops = sorted([a, b] + [p for p, _ in piers]); span = max(np.diff(stops)); beams = span > 9.0; fall = 0.55 if beams else min(0.62, deep); self.edges(X, fall); low = 0.42 + min(max(span / 17, 0.45), deep - 0.42 if deep > 0.9 else 0.48) if beams else fall - 0.1
        if beams:
            m = max(2, int(round((wd - 0.9) / (1.9 if wd > 6 else 1.6))) + 1); fr = np.linspace(0, 1, m); hw = 0.21; self.count('with beams')
            for u in fr:
                c = (X['wl'] - 0.62) * (1 - u) - (X['wr'] - 0.62) * u; o3 = np.c_[lf[:, 0], np.zeros(n), lf[:, 1]]; dp = low - 0.40; self.band('soffit', pt(c + hw, -low), pt(c - hw, -low), -UP, s / 4, (0.02, 0.125))
                for sg in (1, -1): self.band('soffit', pt(c + hw * sg, 0.1 - fall + 0.03), pt(c + hw * sg, -low), o3 * sg, s / 4, (0.2, 0.2 + dp / 4))
            for x in {p for p, _ in piers} | {(p + r) / 2 for p, r in zip(stops, stops[1:])}:          # cross beams over the piers and in the middle of the spans
                k = int(np.abs(s - x).argmin()); A, B = pt(X['wl'] - 0.62)[k], pt(0.62 - X['wr'])[k]; c = (A + B) / 2; self.cross(A, B, v3(tg[k]), 0.26, 0.42, low - 0.12)
        for _, k in piers:          # cross-head on two or three columns (a single wall under a narrow deck), one bearing under each beam
            A, B = pt(X['wl'] - 0.45)[k], pt(0.45 - X['wr'])[k]; w = np.linalg.norm((A - B)[[0, 2]]); f = v3(tg[k]); r = v3(lf[k]); top = low + 0.12; gy = g[:, k].min(); hh = min(0.85, max(0.4, (A[1] + B[1]) / 2 - top - gy - 1.0)); self.cross(A, B, f, 1.25, top, top + hh)
            for u in (fr if beams else ()): p = pt((X['wl'] - 0.62) * (1 - u) - (X['wr'] - 0.62) * u, -low - 0.055)[k]; self.box('gutter', p, f, (0.42, 0.13, 0.5), bottom=False)
            c = (A + B) / 2; yb = min(A[1], B[1]) - top - hh + 0.06; nc = 1 if w < 5 else 2 if w < 10.5 else 3; cw = (min(w * 0.55, 1.8) if nc == 1 else 0.95) + min(max(A[1] - gy - 8, 0) / 30, 0.7)
            for i in range(nc): p = c + r * (w * 0.6 * (i / max(nc - 1, 1) - 0.5) if nc > 1 else 0); self.box('wall_conc', np.array([p[0], (yb + abs(A[1] - B[1]) / 2 + gy - 1) / 2, p[2]]), f, (cw, yb + abs(A[1] - B[1]) / 2 - gy + 1, 0.9), 3.0, False); self.M.wall_prism(self.phys, np.array([[*(p - r * cw / 2)], [*(p + r * cw / 2)]]) * [1, 0, 1] + [0, gy, 0], -1.0, min(4.0, yb - gy), 0.9)
            self.count('piers')
        self.abutments(X, inset, fall - 0.1, low)

    def cross(self, A, B, f, th, y0, y1):
        """beam across the deck between A and B (points of its upper plane), from y0 to y1 below them; it leans like the deck"""
        for nr, o in ((f, th / 2), (-f, -th / 2)): self.quad('soffit', [A + f * o - UP * y0, B + f * o - UP * y0, B + f * o - UP * y1, A + f * o - UP * y1], nr)
        self.quad('soffit', [A + f * th / 2 - UP * y1, B + f * th / 2 - UP * y1, B - f * th / 2 - UP * y1, A - f * th / 2 - UP * y1], -UP); self.quad('soffit', [A + f * th / 2 - UP * y0, B + f * th / 2 - UP * y0, B - f * th / 2 - UP * y0, A - f * th / 2 - UP * y0], UP)
        for p, e in ((A, A - B), (B, B - A)): e = e * [1, 0, 1]; self.quad('soffit', [p + f * th / 2 - UP * y0, p - f * th / 2 - UP * y0, p - f * th / 2 - UP * y1, p + f * th / 2 - UP * y1], e / np.linalg.norm(e))

    def quad(self, m, P, nr, tile=4.0):
        P = np.array(P); u = np.linalg.norm(P[1] - P[0]) / tile; v = np.linalg.norm(P[2] - P[1]) / tile; self.mb[m].add(P, np.tile(nr, (4, 1)), np.array([(0, 0), (u, 0), (u, v), (0, v)]), self.M.facing(P, np.array([0, 1, 2, 0, 2, 3]), np.asarray(nr, float)))

    def abutments(self, X, inset, up, low):
        """front wall under each end of the deck, walls back along the road and wings that go out and down with the bank. All of them reach under the lowest ground around"""
        s, pt, M = X['s'], X['pt'], self.M; m = X['m']
        for e, sg in ((0, 1), (-1, -1)):
            k = int(np.abs(s - (inset if e == 0 else s[-1] - inset)).argmin()); f = np.array([X['tg'][k][0], 0, X['tg'][k][1]]) * sg; d = inset if e == 0 else s[-1] - inset          # f: towards the span
            A, B = (np.array([np.interp(d, s, pt(o)[:, c]) for c in range(3)]) for o in (X['wl'] - 0.12, 0.12 - X['wr'])); r = (A - B) * [1, 0, 1]; w = np.linalg.norm(r); r /= w; c = np.linspace(0, 1, 7)[:, None]; line = B + (A - B) * c; gh = lambda P: M.terrain_h(P[:, 0], P[:, 2])
            if self.under(line[:, [0, 2]], line[:, 1]).min() < 0.35: continue          # (the road below runs right there: no wall on it)
            G = np.concatenate([gh(line + f * o) for o in (-0.3, 0.3, 1.2)]); lo = G.min() - 0.8; self.slab(m, A - UP * up + f * -0.25, B - UP * up + f * -0.25, 0.5, lo); seat = line[::6] - UP * low
            if low > up + 0.2: self.slab(m, A - UP * (low + 0.02) + f * 0.25, B - UP * (low + 0.02) + f * 0.25, 0.6, lo)          # the step on which the beams rest
            if G.max() < (A[1] + B[1]) / 2 - up - 0.8: M.wall_prism(self.phys, line[::6] * [1, 0, 1] + [0, G.min(), 0], -0.5, float((A[1] + B[1]) / 2 - up - G.min()), 0.6)
            for p, o in ((A, r), (B, -r)):
                T = p - UP * 0.16; back = T - f * (inset + 2.4) - UP * 0.7; g_ = gh(np.array([T + (back - T) * x + o * y for x in (0, .3, .6, 1) for y in (0, .6)])); h = T[1] - up - float(gh((T + o * 0.5)[None])[0])
                if h > -0.2: self.slab(m, T - o * 0.17, back - o * 0.17, 0.34, min(g_.min(), G.min()) - 0.8)          # (hidden in the bank behind the deck)
                if h < 0.9: continue
                w_ = o * 0.82 - f * 0.57; ln = min(1.25 * h, 6.0); P = T + w_ * np.linspace(0, ln, 6)[:, None]
                if M.side_out(P[:, [0, 2]]).min() < 0.6 or self.under(P[:, [0, 2]], P[:, 1]).min() < 0.5 or (lambda q: (q[0] < M.HW[q[1]] + 0.6).any())(M.road_dist(P[1:, 0], P[1:, 2])): continue
                gy = gh(P); end = P[-1].copy(); end[1] = max(gy[-1] + 0.25, min(T[1] - 0.5 * ln, T[1])); st = T - UP * (up - 0.1); self.slab(m, st, np.array([end[0], min(end[1], st[1]), end[2]]), 0.38, gy.min() - 0.7)
        self.count('abutments')

    def arch(self, X, L, room):
        """one stone arch: two faces, the barrel between them, a ring of cut stones that stands out 4 cm"""
        n0, pt = X['n'], X['pt']; s = X['s']; crown = 0.55; top = min((X['yl'].min(), X['yr'].min())) ; g = X['G']; lo = g.min(); edge = np.array([g[:, 0].max(), g[:, -1].max()]); half = L / 2 - 0.35; rise = min(half, max(top - crown - lo - 0.25, 0.6)); spring = top - crown - rise
        x = np.linspace(-1, 1, 25); ts = L / 2 + x * half; yc = spring + rise * np.sqrt(np.maximum(1 - x ** 2, 0)); at = lambda o, t: np.stack([np.interp(t, s, pt(o)[:, c]) for c in range(3)], 1); lfn = np.c_[np.interp(ts, s, X['lf'][:, 0]), np.zeros(25), np.interp(ts, s, X['lf'][:, 1])]
        R = {}
        for w, sg in ((X['wl'], 1), (X['wr'], -1)):
            w = w * sg - 0.03 * sg; E = at(w, ts); C = np.c_[E[:, 0], yc, E[:, 2]]; R[sg] = C; y0 = E[:, 1].max(); self.band('wall_stone', E, C, lfn * sg, ts / 3, ((y0 - E[:, 1]) / 3 + 0.06, (y0 - yc) / 3 + 0.06))
            for t0, t1, i in ((0, ts[0], 0), (ts[-1], L, -1)): A, B = at(w, np.array([t0, t1])); self.quad('wall_stone', [A, B, [B[0], lo - 0.8, B[2]], [A[0], lo - 0.8, A[2]]], lfn[i] * sg, 3.0)          # beside the opening, down into the ground
            ang = np.arctan2(np.maximum(1 - x ** 2, 0) ** .5 * half, x * rise); ex = np.c_[np.cos(ang) * 0.34, np.sin(ang) * 0.34]; O = at(w, ts + ex[:, 0]); O = np.c_[O[:, 0], np.minimum(yc + ex[:, 1], E[:, 1] - 0.03), O[:, 2]]; al = _len(np.c_[ts, yc]); self.band('wall_stone', O + lfn * sg * 0.04, C + lfn * sg * 0.04, lfn * sg, al / 3, (0.45, 0.33)); self.band('wall_stone', C + lfn * sg * 0.04, C, np.c_[-X['tg'][len(s) // 2][0] * ex[:, 0], -ex[:, 1], -X['tg'][len(s) // 2][1] * ex[:, 0]] / 0.34, al / 3, (0.33, 0.32))
        tg = X['tg'][len(s) // 2]; nr = np.c_[-tg[0] * ex[:, 0], -ex[:, 1], -tg[1] * ex[:, 0]] / 0.34; self.band('wall_stone', R[1], R[-1], nr, al / 3, (0.5, 0.5 + (X['wl'] + X['wr']).mean() / 3))
        for i, d in ((0, 1), (-1, -1)): A, B = R[1][i], R[-1][i]; f = np.array([tg[0], 0, tg[1]]) * d; self.quad('wall_stone', [A, B, [B[0], lo - 0.8, B[2]], [A[0], lo - 0.8, A[2]]], f, 3.0)          # under the springing
        self.abutments(X, 0.0, 0.3, 0.3)

    def ground(self, X):
        """the triangles of the ground under the deck once more, 2 cm higher, in bare soil: cut along the edges of the deck, not on a road that passes below"""
        self.dirt.append((X['q'], X['lf'], X['wl'], X['wr'], (X['yl'] + X['yr']) / 2))

    def soil(self):
        M = self.M; mb = M.MB(); T = [n.mesh for n in M.NODES_OUT if n.name.startswith('1GRASS_T_')]
        for q, lf, wl, wr, y in self.dirt:
            lo, hi = q.min(0) - 8, q.max(0) + 8; kd = cKDTree(q); tg = np.c_[-lf[:, 1], lf[:, 0]]
            for m in T:
                p = m.pos[:, [0, 2]]
                if (p.min(0) > hi).any() or (p.max(0) < lo).any(): continue
                I = m.idx.reshape(-1, 3); c = p[I]; I = I[((c.min(1) < hi) & (c.max(1) > lo)).all(1)]
                if not len(I): continue
                P = m.pos[I].reshape(-1, 3).astype(float)          # triangles cut in pieces of a metre or so: the edge of the deck is followed well
                for _ in range(4):
                    V = P.reshape(-1, 3, 3); big = np.linalg.norm(V - np.roll(V, 1, 1), axis=2).max(1) > 1.4; near = kd.query(V.mean(1)[:, [0, 2]])[0] < max(wl.max(), wr.max()) + np.linalg.norm(V - V.mean(1, keepdims=True), axis=2).max(1) + 1; V, big = V[near], big[near]; a, b, c = V[big].transpose(1, 0, 2); ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2; P = np.concatenate([V[~big].reshape(-1, 3), np.stack([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca], 1).reshape(-1, 3)])
                if not len(P): continue
                V = P.reshape(-1, 3, 3); f = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]); C = V.mean(1); _, j = kd.query(C[:, [0, 2]]); V = V[(np.abs(f[:, 1]) > 0.72 * np.linalg.norm(f, axis=1)) & (C[:, 1] < y[j] - 0.5) & (self.under(C[:, [0, 2]], C[:, 1] + 2.6) > 0.7)]          # (not on a steep bank)
                if not len(V): continue
                P, inv = np.unique(np.round(V.reshape(-1, 3), 3), axis=0, return_inverse=True); _, j = kd.query(P[:, [0, 2]]); v = P[:, [0, 2]] - q[j]; la = (v * lf[j]).sum(1); e = np.where(la > 0, wl[j], wr[j]) + 0.15 - np.abs(la) + 0.2 * np.sin(P[:, 0] * 1.3 + P[:, 2] * 1.9); e = np.minimum(e, 1.2 - np.abs((v * tg[j]).sum(1))); P, U, I = road_network.clip(P, P[:, [0, 2]] / 5, inv.reshape(-1), e)
                if len(I): I = M.orient_up(P, np.asarray(I)); mb.add(P + UP * 0.02, M.vnormals(P, I), U, I)
        return mb

    def finish(self):
        M = self.M
        if any(m.nv for m in self.mb.values()):
            M.TEX['soffit.dds'] = soffit(M.PHOTO); M.TEX['soffit_nm.dds'] = soffit(M.PHOTO, 'normal'); M.mat('soffit', 'soffit.dds', normal='soffit_nm.dds', ksAmbient=0.40, ksDiffuse=0.42, ksSpecular=0.02)
        for k, m in self.mb.items():
            if m.nv: M.put_mesh('BRIDGE_PARTS_' + k, m, k, lod_out=1500.0)
        d = self.soil()
        if d.nv: M.put_mesh('BRIDGE_SOIL', d, 'earth', cast_shadows=False, lod_out=500.0)
        if self.phys.nv: M.put_mesh('1WALL_BRIDGE_PARTS', self.phys, 'plinth', cast_shadows=False, renderable=False)
        print('under the bridges: %s; %d triangles' % (', '.join('%d %s' % (v, k) for k, v in self.stat.items()) or 'nothing', sum(len(i) for m in (*self.mb.values(), d) for i in m.i) // 3))
