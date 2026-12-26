"""Television cameras of the replay (data/cameras.ini). plan(): many possible places beside the course are tried on the finished geometry, each with
the stretch of road it really sees (rays against everything that was built); then the cheapest chain of cameras that covers the whole AI line without
a gap is taken. AC changes camera by the position of the car on the AI line (0..1 of its length, not of the timed stage)."""
import math
import numpy as np
from scene import GROUND, WALL, THING, TREE

DS, CUT = 4.0, 3          # a point to look at every 4 m; the change from one camera to the next can be on every third of them
# shot: metres outside the edge, height over the ground, how far it looks back / ahead along the road, stretch it likes, base cost
SHOTS = {'low': ((2.6, 4.5), (1.3,), 110, 80, 120, .35), 'raised': ((5.0, 9.0, 14.0), (3.6, 5.5), 150, 130, 190, 0.0), 'long': ((2.4, 5.0), (2.2, 3.2), 280, 50, 220, 0.0), 'pole': ((.9, 1.8), (3.4, 5.5, 7.0), 150, 120, 140, .9)}
KINDS = list(SHOTS)
HARD = (GROUND, THING, TREE)


class Course:
    """points to look at, every DS metres along the AI line"""
    def __init__(self, ai, hw):
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ai, axis=0), axis=1))]; self.len = L[-1]; n = int(L[-1] // DS) + 1; self.s = np.linspace(0, L[-1], n); g = lambda a: np.interp(self.s, L, a); self.p = np.c_[g(ai[:, 0]), g(ai[:, 1]), g(ai[:, 2])]; self.hw = g(hw); self.eye = self.p + [0, .9, 0]
        t = np.gradient(self.p[:, [0, 2]], axis=0); k = np.ones(5) / 5; t = np.c_[tuple(np.convolve(np.pad(t[:, j], 2, 'edge'), k, 'valid') for j in (0, 1))]; self.t = t / np.linalg.norm(t, axis=1, keepdims=True); self.lf = np.c_[self.t[:, 1], -self.t[:, 0]]
        a = np.unwrap(np.arctan2(self.t[:, 1], self.t[:, 0])); w = 6; b = np.pad(a, w, 'edge'); self.turn = b[2 * w:] - b[:-2 * w]          # over 48 m; the left is -90 degrees here: > 0 = turns right
        self.at = lambda s, off, side: self.p[s] + np.c_[self.lf[s, 0], 0 * off, self.lf[s, 1]] * ((self.hw[s] + off) * side)[:, None]


def places(sc, c, at, shots, steps=1):
    """possible cameras near the points `at` of the course: dict of arrays. Only where a camera can stand: off every road, over the ground, in the open, away from
    walls, leaves and roofs"""
    rows = [(i, sd, k, off, h) for i in at for sd in (1, -1) for k in shots for off in SHOTS[KINDS[k]][0] for h in SHOTS[KINDS[k]][1]]
    if not rows: return None
    i, sd, k, off, h = (np.array(v) for v in zip(*rows)); i = i.astype(int); P = c.at(i, off, sd); y, n = sc.ground(P[:, 0], P[:, 2], P[:, 1], 9.0); nm = sc.surface(n)
    road = np.array([str(v).lstrip('0123456789').startswith(('ROAD', 'DIRT')) for v in nm]); P[:, 1] = np.maximum(y + h, c.p[i, 1] + .8); ok = np.isfinite(y) & (np.abs(y - c.p[i, 1]) < 9) & ~road
    for x, z in ((.7, 0), (-.7, 0), (0, .7), (0, -.7)): ok &= np.array([not str(v).lstrip('0123456789').startswith('ROAD') for v in sc.surface(sc.ground(P[:, 0] + x, P[:, 2] + z, y, 1.5)[1])])          # not on the edge of the asphalt either (the AI line is not always in the middle)
    key = i * 100 + (sd > 0) * 10 + k; todo = np.where(ok)[0]; ok[:] = False
    while len(todo):          # the first good one of each shot on each side
        u = np.unique(key[todo], return_index=True)[1]; t = todo[u]; good = clear(sc, P[t], y[t]); ok[t[good]] = True; todo = np.setdiff1d(todo, t); todo = todo[~np.isin(key[todo], key[t[good]])]
    return dict(i=i[ok], side=sd[ok], kind=k[ok], p=P[ok], off=off[ok], ground=y[ok])


def clear(sc, P, y):
    """is there room for a camera at P (ground at y)?"""
    if not len(P): return np.zeros(0, bool)
    up = np.array([0, 1.0, 0]); d = np.array([(math.cos(a) * math.cos(e), math.sin(e), math.sin(a) * math.cos(e)) for e in (-.5, 0, .6) for a in np.arange(0, 2 * math.pi, math.pi / 4)] + [(0, 1, 0)]); n = len(d); A = np.repeat(P, n, 0); D = np.tile(d, (len(P), 1))
    ok = np.isinf(sc.cast(A, A + D * .9, (GROUND, WALL, THING))).reshape(-1, n).all(1) & np.isinf(sc.cast(A, A + D * 1.5, (TREE,))).reshape(-1, n).all(1)          # nothing within reach of an arm, no leaves within 1.5 m
    ok &= np.isinf(sc.cast(P, P + up * 40, (GROUND, THING)))          # no roof, no bridge, no ground above
    crown = np.isfinite(sc.cast(P, P + up * 25, (TREE,))) & np.isfinite(sc.cast(P, np.c_[P[:, 0], y + .05, P[:, 2]], (TREE,))); return ok & ~crown          # (leaves above and below: inside a crown)


def sight(sc, P, E):
    """does a camera at P see the car at E?"""
    return np.isinf(sc.cast(P, P + (E - P) * .995, HARD))


def look(sc, c, q):
    """first and last point of the course that each camera sees without a break: followed from the place of the camera outwards, both ways"""
    m = len(q['i']); back, ahead = (np.array([SHOTS[k][v] for k in KINDS])[q['kind']] for v in (2, 3)); out = []
    for far, sg in ((back, -1), (ahead, 1)):
        e = q['i'].copy(); live = np.arange(m)
        for step in range(0 if sg < 0 else 1, int(far.max() / DS) + 1):
            t = q['i'][live] + sg * step; k = (step * DS <= far[live]) & (t >= 0) & (t < len(c.s)); live, t = live[k], t[k]
            if not len(live): break
            v = sight(sc, q['p'][live], c.eye[t]); live = live[v]; e[live] = t[v]
        out.append(e)
    q['lo'], q['hi'] = out; return q


def chain(c, q):
    """the cheapest chain of cameras from the first to the last point (dynamic programming over the change points); -1 where nobody sees the road"""
    n = len(c.s); X = np.unique(np.r_[np.arange(0, n - 1, CUT), n - 1]); pos = {}; m = len(X); ST = len(KINDS) * 2
    a = np.searchsorted(X, q['lo']); b = np.searchsorted(X, q['hi'], 'right') - 1; E = [[] for _ in range(m)]
    for j in range(len(a)):
        _, _, _, _, like, base = SHOTS[KINDS[q['kind'][j]]]; i, sd = q['i'][j], q['side'][j]; z = np.arange(a[j], b[j] + 1)
        if len(z) < 3: continue
        x, y = (v.ravel() for v in np.meshgrid(z, z, indexing='ij')); L = c.s[X[y]] - c.s[X[x]]; k = (L >= 40) & (L <= 340); x, y, L = x[k], y[k], L[k]
        w = 1 + base + 1.6 * np.log(L / like) ** 2 + .7 * max(0.0, sd * -c.turn[i]) * 1.2          # (sd * turn > 0: outside of the bend)
        tail = c.s[X[y]] - c.s[i]; w = w + np.maximum(0, tail - .75 * L) / 60          # the car comes towards the camera for most of the shot
        pos[j] = 1
        for u, v, ww in zip(x, y, w): E[v].append((u, j, ww))
    st = q['kind'] * 2 + (q['side'] > 0); tr = np.array([[(.45 if p // 2 == r // 2 else 0) + (.25 if p % 2 != r % 2 else 0) for r in range(ST)] for p in range(ST)])
    B = np.full((m, ST), np.inf); B[0] = 0; F = np.full((m, ST, 3), -1, int)
    for y in range(1, m):
        for s in range(ST): B[y, s] = B[y - 1, s] + 3.0; F[y, s] = (y - 1, -1, s)          # nobody sees this bit
        if not E[y]: continue
        u, j, w = (np.array(v) for v in zip(*E[y])); u, j = u.astype(int), j.astype(int); full = B[u][:, :, None] + tr[None]; full = np.take_along_axis(full, st[j][:, None, None].repeat(ST, 1), 2)[..., 0]; p = full.argmin(1); tot = full[np.arange(len(u)), p] + w
        for s in np.unique(st[j]): z = np.where(st[j] == s)[0]; z = z[tot[z].argmin()]; (B[y, s], F[y, s]) = (tot[z], (u[z], j[z], p[z])) if tot[z] < B[y, s] else (B[y, s], F[y, s])
    y, s, out = m - 1, int(B[-1].argmin()), []
    while y > 0: x, j, p = F[y, s]; out.append((X[x], X[y], j)); y, s = x, p
    return out[::-1]


def plan(sc, c):
    """list of cameras: position, shot, first and last point covered, fields of view"""
    n = len(c.s); q = look(sc, c, places(sc, c, range(0, n, 5), range(3))); ch = chain(c, q)
    gap = [(a, b) for a, b, j in ch if j < 0]
    if gap:          # the difficult bits (woods, streets between houses): every point, higher and closer cameras too
        near = np.zeros(n, bool)
        for a, b in gap: near[max(0, a - 18):b + 19] = True
        more = places(sc, c, np.where(near)[0], range(4))
        if more is not None and len(more['i']): more = look(sc, c, more); q = {k: np.concatenate([q[k], more[k]]) for k in q}; ch = chain(c, q)
    out = []
    for a, b, j in ch:
        if j < 0:
            if out: out[-1]['b'] = b          # (the camera before keeps turning after the car)
            else: first = a
        else: out.append(dict(a=0 if not out else out[-1]['b'], b=b, p=q['p'][j], kind=KINDS[q['kind'][j]], side=int(q['side'][j]), ground=float(q['ground'][j])))
    for o in out:
        d = np.linalg.norm(c.eye[o['a']:o['b'] + 1] - o['p'], axis=1); near, far = max(d.min(), 3.0), d.max(); fov = lambda half, d_: math.degrees(2 * math.atan(half / d_)); o['fov'] = (float(np.clip(fov(4.0, far), 3, 24)), float(np.clip(fov(3.4, near), 10, 45)))
        i = (2 * o['a'] + o['b']) // 3; f = c.eye[i] - o['p']; o['f'] = f / np.linalg.norm(f)
    return out


def write(cams, c):
    """text of cameras.ini"""
    t = ['[HEADER]\nVERSION=3\nCAMERA_COUNT=%d\nSET_NAME=Replay\n' % len(cams)]
    for n, o in enumerate(cams):
        f = o['f']; up = np.array([0, 1.0, 0]) - f * f[1]; up /= np.linalg.norm(up); a, b = (c.s[o[k]] / c.len for k in 'ab'); sh = (15, 80, 350) if o['kind'] == 'long' else (10, 40, 180)
        t.append('''[CAMERA_%d]
NAME=%d
POSITION=%.3f,%.3f,%.3f
FORWARD=%.4f,%.4f,%.4f
UP=%.4f,%.4f,%.4f
MIN_FOV=%.1f
MAX_FOV=%.1f
IN_POINT=%.6f
OUT_POINT=%.6f
SHADOW_SPLIT0=%d
SHADOW_SPLIT1=%d
SHADOW_SPLIT2=%d
NEAR_PLANE=0.5
FAR_PLANE=35000
MIN_EXPOSURE=0.45
MAX_EXPOSURE=0.55
DOF_FACTOR=1
DOF_RANGE=10000
DOF_FOCUS=0
DOF_MANUAL=0
SPLINE=
SPLINE_ROTATION=0
FOV_GAMMA=1
SPLINE_ANIMATION_LENGTH=15
IS_FIXED=0
''' % (n, n + 1, *o['p'], *f, *up, *o['fov'], a, b, *sh))
    return '\n'.join(t)
