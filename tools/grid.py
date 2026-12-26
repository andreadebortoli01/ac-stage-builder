"""Places of the cars: starting grid (AC_START_n) and pits (AC_PIT_n), chosen on the finished geometry. Place 0 of the grid is where it has always been,
4 m before the start line in the middle of the road: a stage driven against the clock starts from there. The others stand behind it, on the asphalt,
in two rows where the road is wide enough. The pits go to a car park or to flat ground beside the road close to the start, if all of them fit and a
car can drive out to the course; otherwise they are the places of the grid, as before."""
import math
import numpy as np
from scene import GROUND, WALL, THING, TREE

PLACES, LONG, WIDE = 12, 5.0, 2.0          # places wanted; room of a car (m)
APRON = ('1ROAD_PARK', '1DIRT_RACE_PAD', '1ROAD_PAD', '1DIRT_PAD')          # car parks, lay-bys and flat areas beside the road
FOOT = np.array([(a, b) for a in np.linspace(-.5, .5, 5) for b in np.linspace(-.5, .5, 3)])


def corners(q, f, more=0.0): f = np.asarray(f, float); r = np.stack([-f[..., 1], f[..., 0]], -1); return np.stack([np.asarray(q)[..., :] + f * a * (LONG / 2 + more) + r * b * (WIDE / 2 + more) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))], -2)


def overlap(q, f, Q, F, more=.25):
    """does the place (q, f) touch one of the places (Q, F)? separating axes of two rectangles"""
    if not len(Q): return False
    Q, F = np.asarray(Q, float), np.asarray(F, float); A = np.repeat(corners(q, f, more)[None], len(Q), 0); B = corners(Q, F, more); hit = np.ones(len(Q), bool); f = np.repeat(np.asarray(f, float)[None], len(Q), 0)
    for ax in (f, np.c_[-f[:, 1], f[:, 0]], F, np.c_[-F[:, 1], F[:, 0]]): a, b = np.einsum('nkd,nd->nk', A, ax), np.einsum('nkd,nd->nk', B, ax); hit &= (a.max(1) > b.min(1)) & (b.max(1) > a.min(1))
    return bool(hit.any())


def stand(sc, Q, F, y):
    """for places at Q looking along F, near the height y: height of the middle, slope of the ground along and across, largest bump off that plane, names of the
    ground under 15 points of each, and whether the room of a car over it is free (walls, houses, objects, people, leaves)"""
    Q, F = np.atleast_2d(np.asarray(Q, float)), np.atleast_2d(np.asarray(F, float)); y = np.broadcast_to(np.asarray(y, float), (len(Q),)); R = np.c_[-F[:, 1], F[:, 0]]; n = len(FOOT)
    X = Q[:, None] + F[:, None] * (FOOT[None, :, :1] * LONG) + R[:, None] * (FOOT[None, :, 1:] * WIDE); h, k = sc.ground(X[..., 0].ravel(), X[..., 1].ravel(), np.repeat(y, n), 1.2); h, k = h.reshape(-1, n), k.reshape(-1, n); nm = sc.surface(k)
    A = np.c_[np.ones(n), FOOT[:, 0] * LONG, FOOT[:, 1] * WIDE]; g = np.where(np.isfinite(h), h, -1e3); c = g @ np.linalg.pinv(A).T; bump = np.abs(g - c @ A.T).max(1)
    K = corners(Q, F, .1); at = lambda p, u: np.c_[p[:, 0], c[:, 0] + ((p - Q) * F).sum(1) * c[:, 1] + ((p - Q) * R).sum(1) * c[:, 2] + u, p[:, 1]]; free = np.ones(len(Q), bool)
    for u in (.35, .8, 1.4):
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)): free &= np.isinf(sc.cast(at(K[:, a], u), at(K[:, b], u), (WALL, THING, TREE)))
        for a, b in ((0, 3), (1, 2)): free &= np.isinf(sc.cast(at((K[:, a] + K[:, b]) / 2, u), at((K[:, a] + K[:, b]) / 2, u + .5), (GROUND, WALL, THING, TREE)))
    return c[:, 0], c[:, 1], c[:, 2], bump, nm, free


def starts(sc, c, want=PLACES):
    """grid behind the start line: [(position, direction)], the first one always at c['i0'] - 2"""
    xy, H, HW, T, L, S = (c[k] for k in ('xy', 'H', 'HW', 'T', 'L', 'S')); a = max(c['i0'] - 2, 0); out = [(np.array([xy[a, 0], H[a], xy[a, 1]]), T[a])]; Q, F = [xy[a]], [T[a]]; s, k = S[a], 0
    low = S[5] + LONG / 2 + 2 if c['i0'] > 40 else S[0]; tries = np.arange(S[a] - 6, max(low, S[a] - 260), -1.0); last = S[a]
    for s in tries:
        if len(out) >= want or last - s > 60: break          # (never a grid in pieces far from each other)
        i = int(np.searchsorted(S, s)); two = HW[max(0, i - 2):i + 3].min() >= 2.7; side = (1 if len(out) % 2 else -1) if two else 0
        if last - s < (6.0 if two else 8.0) or c['skip'][max(0, i - 2):i + 3].any(): continue
        u = np.clip((s - S[i - 1]) / (S[i] - S[i - 1]), 0, 1); g = lambda v: v[i - 1] * (1 - u) + v[i] * u; f = g(T); f = f / np.linalg.norm(f); q = g(xy) + g(L) * side * min(1.6, g(HW) - 1.2)
        _, al, ac, bump, nm, free = stand(sc, q, f, g(H))
        if not free[0] or bump[0] > .12 or abs(ac[0]) > .15 or not all(str(v).startswith('1ROAD') for v in nm[0]) or overlap(q, f, Q, F, .2): continue
        out.append((np.array([q[0], g(H), q[1]]), f)); Q.append(q); F.append(f); last = s
    return out


def reach(sc, c, box, step=1.0):
    """cells around the start from which a car can drive to the course (no walls, no steps): (mask, height, x0, z0)"""
    from scipy.ndimage import label
    x = np.arange(box[0], box[1], step); z = np.arange(box[2], box[3], step); X, Z = (v.ravel() for v in np.meshgrid(x, z)); i = c['kd'].query(np.c_[X, Z])[1]; h, _ = sc.ground(X, Z, c['H'][i], 6.0); y = np.where(np.isfinite(h), h, -1e3).reshape(len(z), len(x)); ok = y > -999
    P = np.c_[X, y.ravel() + .45, Z]; r = 1.1          # room for half a car all round
    for dx, dz in ((r, 0), (0, r), (.7 * r, .7 * r), (.7 * r, -.7 * r)): ok &= np.isinf(sc.cast(P - [dx, 0, dz], P + [dx, 0, dz], (WALL, THING))).reshape(ok.shape)
    st = np.zeros(ok.shape); st[:, :-1] = np.abs(np.diff(y, axis=1)); st[:, 1:] = np.maximum(st[:, 1:], st[:, :-1]); v = np.zeros(ok.shape); v[:-1] = np.abs(np.diff(y, axis=0)); v[1:] = np.maximum(v[1:], v[:-1]); ok &= np.maximum(st, v) < .3 * step
    lab = label(ok)[0]; m = (np.abs(c['S'] - c['S'][c['i0']]) < 200) & ~c['skip']; q = c['xy'][m]; a, b = ((q[:, 1] - z[0]) / step).round().astype(int), ((q[:, 0] - x[0]) / step).round().astype(int); k = (a >= 0) & (a < len(z)) & (b >= 0) & (b < len(x)); road = lab[a[k], b[k]]; road = road[road > 0]
    return (lab == np.bincount(road).argmax() if len(road) else np.zeros(ok.shape, bool)), y, x[0], z[0]


def pits(sc, c, grid, sides, want):
    """separate places near the start: [(position, direction)] and where they are, or None. sides: (points, half widths) of the other roads"""
    from scipy.spatial import cKDTree
    S, xy, i0 = c['S'], c['xy'], c['i0']; near = np.where((S > S[i0] - 220) & (S < S[i0] + (220 if c['zone'] else -10)))[0]
    if len(near) < 20: return None
    p = xy[near]; box = (p[:, 0].min() - 45, p[:, 0].max() + 45, p[:, 1].min() - 45, p[:, 1].max() + 45); ok, y, x0, z0 = reach(sc, c, box); ks = cKDTree(sides[0]) if len(sides[0]) else None; GQ, GF = np.array([g[0][[0, 2]] for g in grid]), np.array([g[1] for g in grid])
    cell = lambda q: ok[np.clip((q[:, 1] - z0).round().astype(int), 0, ok.shape[0] - 1), np.clip((q[:, 0] - x0).round().astype(int), 0, ok.shape[1] - 1)]

    def off(q):          # metres from the nearest carriageway
        d, i = c['kd'].query(q); d = d - c['HW'][i]
        if ks is not None: e, j = ks.query(q); d = np.minimum(d, e - sides[1][j])
        return d

    def good(Q, F, hard):
        """places that can be used among these"""
        Q, F = np.asarray(Q), np.asarray(F); i = c['kd'].query(Q)[1]; m = np.isin(i, near) & cell(Q); m[m] = np.array([off(k).min() for k in corners(Q[m], F[m])]) > .35 if m.any() else m[m]
        j = np.where(m)[0]
        if not len(j): return []
        h, al, ac, bump, nm, free = stand(sc, Q[j], F[j], c['H'][i[j]]); k = free & (np.hypot(al, ac) < (.08 if hard else .10)) & (bump < (.10 if hard else .12)) & np.array([all(str(v).startswith(APRON if hard else ('1ROAD', '1DIRT', '1GRASS')) for v in r) for r in nm]); return [(Q[a], F[a], hh, abs(S[i[a]] - S[i0])) for a, hh in zip(j[k], h[k])]

    def pick(C, way):
        """the nearest ones to the start that do not touch each other"""
        out = []
        for q, f, h, d in sorted(C, key=way):
            if len(out) >= want: break
            if overlap(q, f, [o[0] for o in out], [o[1] for o in out]) or overlap(q, f, GQ, GF): continue
            out.append((q, f, h))
        return out
    # a car park or a flat area: every orientation, the one that takes more cars
    names = np.array([n.startswith(APRON) for n in sc.names]); T = sc.G.T[names[sc.G.kind]]
    if len(T):
        ct = T.mean(1)[:, [0, 2]]; m = np.isin(c['kd'].query(ct)[1], near); ct, T = ct[m], T[m]; best = []
        if len(T):
            lo, hi = T[..., [0, 2]].min((0, 1)), T[..., [0, 2]].max((0, 1)); g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], .8), np.arange(lo[1], hi[1], .8)), -1).reshape(-1, 2); h, k = sc.ground(g[:, 0], g[:, 1]); g = g[(k >= 0) & names[k]]
            for a in np.arange(0, math.pi, math.pi / 12):
                f = np.array([math.cos(a), math.sin(a)]); u = g @ f; o = pick(good(g, np.tile(f, (len(g), 1)), True), lambda e: (round(e[3] / 25), round(e[0] @ f / 5.4), e[0] @ [-f[1], f[0]])) if len(g) else []
                if len(o) > len(best): best = o
                if len(best) >= want: break
            if len(best) >= want: return [(np.array([q[0], h, q[1]]), f) for q, f, h in best], 'car park'
    # beside the road: in a line along it or at right angles to it
    j = near; best = None
    for turned in (True, False):
        C = []
        for side in (1, -1):
            for o in ((.8, 1.5, 2.5) if turned else (.6, 1.2, 2.0)): q = xy[j] + c['L'][j] * (side * (c['HW'][j] + o + (LONG if turned else WIDE) / 2))[:, None]; C += good(q, -c['L'][j] * side if turned else c['T'][j], False)
        o = pick(C, lambda e: e[3])
        if len(o) >= want: return [(np.array([q[0], h, q[1]]), f) for q, f, h in o], 'beside the road'
    return None


def plan(sc, c, sides, want=PLACES):
    """(grid, pits, where the pits are)"""
    g = starts(sc, c, want); p = pits(sc, c, g, sides, len(g)) if len(g) > 1 else None
    return (g, *p) if p else (g, [(q.copy(), f) for q, f in g], 'on the grid')
