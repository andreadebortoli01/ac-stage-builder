"""A stage dressed for a rally or a hill climb: chicanes, barriers, ambulance, parking for the public, spectators, marshals.
Stage file: "event": [{"type": "spectators", "at": [lat, lon] or "km": 1.2, "side": "left|right|both", ...}, ...] and "event_auto": true.
"event_on": false keeps the objects in the file without building them. With event_auto only the chicanes of the list are used: the rest is placed here.
plan() runs before the ground is made (flat areas, AI line through the chicanes), build() after everything else has been built.
check_item() is also used by the page (stage_gui.py) and needs nothing of the builder."""
import math
import numpy as np

SIDES = ('left', 'right', 'both')
BARRIERS = ('bales', 'concrete', 'tyres', 'fence', 'tape')
# option: (least, most, default) or the words allowed, the first is the default
OPT = {'chicane': dict(style=('bales', 'barrier'), gap=(3.2, 6.0, 3.8), length=(24, 120, 40), count=(3, 4, 3), side=('left', 'right')),
       'barrier': dict(style=BARRIERS, length=(4, 400, 30), side=SIDES), 'ambulance': dict(style=('both', 'ambulance', 'rescue'), side=SIDES[:2]), 'parking': dict(cars=(6, 80, 24), side=SIDES[:2]),
       'spectators': dict(count=(3, 60, 14), length=(4, 60, 14), side=SIDES), 'marshal': dict(side=SIDES[:2])}


def check_item(o):
    """one object of the event with every option checked and the missing ones filled in; ValueError (in Italian) if it makes no sense"""
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if not isinstance(o, dict) or o.get('type') not in OPT: raise ValueError('tipo di oggetto sconosciuto')
    k = o['type']; out = {'type': k}; at = o.get('at')
    if at is not None:
        if not (isinstance(at, (list, tuple)) and len(at) == 2 and all(map(num, at)) and abs(at[0]) <= 90 and abs(at[1]) <= 180): raise ValueError('posizione non valida')
        out['at'] = [round(float(v), 6) for v in at]
    elif num(o.get('km')): out['km'] = float(o['km'])
    else: raise ValueError('manca la posizione')
    for n, a in OPT[k].items():
        v = o.get(n)
        if n == 'side' and v is None and at is not None: continue          # the side of the road where the point is
        if isinstance(a[0], str):
            if v is not None and v not in a: raise ValueError('valore non valido (%s)' % n)
            out[n] = v or a[0]
        else:
            if v is not None and not (num(v) and a[0] <= v <= a[1]): raise ValueError('valore non valido (%s: da %g a %g)' % (n, a[0], a[1]))
            out[n] = type(a[2])(a[2] if v is None else v)
    return out


def plan(M):
    """the event of the stage being built, or None"""
    items = M.CFG.get('event') or []; auto = bool(M.CFG.get('event_auto'))
    if auto: items = [o for o in items if isinstance(o, dict) and o.get('type') == 'chicane']
    if not M.CFG.get('event_on', True) or not items and not auto: return None
    import life; return Event(M, life.World(M), items, auto)


class Event:
    def __init__(self, M, W, items, auto):
        self.M, self.W, self.pads, self.todo, self.keep, self.r = M, W, [], [], [], np.random.default_rng(2024); self.roads = [W.course] + W.sides; self.i0, self.i1 = (0, M.NS - 1) if M.ZONE else (M.I_START, M.I_FINISH)
        M.AI_OFF = np.zeros(M.NS)
        for n, o in enumerate(items):
            try: o = check_item(o)
            except ValueError as e: print('event: object %d left out: %s' % (n + 1, e)); continue
            why = self.place(o)
            if not why and self.todo[-1][1] is W.course: s = float(np.mean(self.todo[-1][2])); print('event: %s at km %.2f' % (o['type'], (s - M.S[M.I_START]) / 1000))
            if why: print('event: %s %s left out: %s' % (o['type'], o.get('at', o.get('km')), why))
        if auto: self.auto()
        print('event: %s' % (', '.join('%d %s' % (sum(q[0] == k for q in self.todo), k) for k in dict.fromkeys(q[0] for q in self.todo)) or 'nothing placed'))

    # ---- where things go
    def where(self, o):
        """road, metre along it, side: of a point on the map or of a kilometre of the stage"""
        W, M = self.W, self.M; sd = {'left': 1, 'right': -1}.get(o.get('side'))
        if 'km' in o: return W.course, float(M.S[M.I_START] + o['km'] * 1000), sd or 1
        p = np.array(M.to_xz(*o['at']), float); best = None
        for r in self.roads:
            d = np.linalg.norm(r.q - p, axis=1); i = int(d.argmin())
            if best is None or d[i] - (3 if r is W.course else 0) < best[0]: best = (d[i], r, i)
        d, r, i = best
        if d > 150: return None
        return r, float(r.s[i] + (p - r.q[i]) @ np.array([-r.lf[i][1], r.lf[i][0]])), sd or (1 if (p - r.q[i]) @ r.lf[i] >= 0 else -1)

    def run(self, r, s, L, side, off, room=0.4, step=1.0):
        """free stretches (at least 3 m) of a line `off` m outside the edge: metres along the road, never across another road or through a house"""
        x = np.arange(max(s - L / 2, r.s[0]), min(s + L / 2, r.s[-1]) + 1e-6, step)
        if len(x) < 3: return []
        q, f, _, _ = r.at(x, side, off); go = np.r_[True, np.einsum('ij,ij->i', np.diff(q, axis=0), f[1:]) > .25 * step]; ok = go & (self.W.off_road(q) > min(room, off - .05)) & (self.W.off_house(q) > .5) & self.free(q[:, 0], q[:, 1], .8)
        e = np.where(np.diff(np.r_[0, ok, 0]) != 0)[0]; return [x[a:b] for a, b in zip(e[::2], e[1::2]) if (b - a) * step >= 3]

    def free(self, X, Z, more=1.5):
        """False on the flat areas and among the spectators: no trees, no vines, no other objects"""
        Q = np.c_[X, Z]; ok = np.ones(len(Q), bool)
        for c, f, a, b, *_ in self.pads: d = Q - c; ok &= (np.abs(d @ f) > a + more) | (np.abs(d @ np.array([f[1], -f[0]])) > b + more)
        if self.keep:
            from scipy.spatial import cKDTree
            ok &= cKDTree(np.concatenate(self.keep)).query(Q)[0] > .7 + more
        return ok

    def near(self, kind, r, s, d): return any(k == kind and q[0] is r and abs(q[1] - s) < d for k, *q in self.todo)

    def place(self, o, auto=False):
        """decides where an object goes; returns why it cannot, or None"""
        w = self.where(o) if 'road' not in o else (o['road'], o['s'], o['sd'])
        if w is None: return 'no road within 150 m'
        r, s, sd = w; k = o['type']; both = o.get('side') == 'both'
        if k == 'chicane': return self.chicane(r, s, sd, o)
        if k in ('ambulance', 'parking'): return self.pad(r, s, sd, o, auto)
        if k == 'barrier':
            off = {'bales': .45, 'concrete': .55, 'tyres': .6, 'fence': 1.0, 'tape': 1.3}[o['style']]; n = 0
            for side in ((1, -1) if both else (sd,)):
                for x in self.run(r, s, o['length'], side, off): self.todo.append((k, r, s, side, x, off, o['style'])); n += 1
            return None if n else 'no free ground beside the road'
        L = o.get('length', 5.0); n = 0
        for side in ((1, -1) if both else (sd,)):          # never on the outside of a bend or where a car ends up after it: the other side, or a little further on
            for ds in (0, 6, -6, 12, -12, 20, -20, 30, -30, 45, -45, 60, -60) if not auto else (0,):
                hit = False
                for sg in ((side,) if both or auto else (side, -side)):
                    x = np.arange(s + ds - L / 2, s + ds + L / 2 + .1, 1.0); x = x[(x > r.s[0]) & (x < r.s[-1])]
                    if len(x) < 3 or np.interp(x, r.s, r.unsafe(sg).astype(float)).max() > 0: continue
                    if k == 'marshal':
                        q, _, _, y = r.at([s + ds - 1.6, s + ds, s + ds + 1.6], sg, 2.2); g = self.M.ground0(q[:, 0], q[:, 1])
                        if self.W.off_road(q).min() < 1.7 or self.W.off_house(q).min() < .8 or np.abs(g - y).max() > 1.3 or not self.free(q[:, 0], q[:, 1], .5).all(): continue
                        self.todo.append((k, r, s + ds, sg)); self.keep.append(q); hit = True; break
                    b = self.run(r, s + ds, L, sg, 2.4, 1.5)
                    if not b: continue
                    b = max(b, key=len); q = np.concatenate([r.at(b, sg, a)[0] for a in (3.2, 4.1, 5.0)]); y = np.tile(r.at(b, sg, 0)[3], 3); g = self.M.ground0(q[:, 0], q[:, 1]); ok = (self.W.off_road(q) > 2.0) & (self.W.off_house(q) > .6) & (np.abs(g - y) < 2.2); m = len(b); ok[m:] &= np.abs(g[m:] - g[:-m]) < .55
                    if ok[:m].sum() < max(3, .6 * m): continue
                    self.todo.append((k, r, s + ds, sg, b, q[ok], o['count'])); self.keep.append(q[ok]); hit = True; break
                if hit: n += 1; break
        return None if n else 'no safe free place near it'

    def pad(self, r, s, sd, o, auto):
        """flat area beside the road, slid along it until it is free of roads, houses and slopes"""
        k = o['type']; two = o.get('style', 'both') == 'both'; n = o.get('cars', 0); rows = 2 if n > 9 else 1; a = (7.8 if two else 4.2) if k == 'ambulance' else math.ceil(n / rows) * 2.6 / 2 + .5; b = 2.0 if k == 'ambulance' else (8.2 if rows == 2 else 5.4); best = None
        gx, gz = (v.ravel() for v in np.meshgrid(np.arange(-a, a + .1, 1.5), np.arange(-b, b + .1, 1.4)))
        for ds in np.arange(-240, 241, 8.0) if auto else np.arange(-60, 61, 6.0):
            x = s + ds
            if not r.s[0] + a < x < r.s[-1] - a: continue
            for side in (sd, -sd):
                c, f, to, y = (v[0] for v in r.at([x], side, 1.0 + b)); Q = c + f * gx[:, None] - to * gz[:, None]; e = self.W.off_road(Q)
                if e.min() < .8 or self.W.off_house(Q).min() < 1.5 or not self.free(Q[:, 0], Q[:, 1], 1).all(): continue
                yp = np.interp(x + gx, r.s, r.yl if side > 0 else r.yr); g = np.abs(self.M.dem_h(Q[:, 0], Q[:, 1]) - yp); cost = abs(ds) / 25 + g.max() * 2 + (yp.max() - yp.min()) / a * 20 + (3 if side != sd else 0)
                if g.max() < (5 if not auto else 3) and (best is None or cost < best[0]): best = (cost, c, f, side, x)
        if best is None: return 'no free ground beside the road'
        _, c, f, side, x = best; self.pads.append((c, f, a, b, r, x, side, k)); self.todo.append((k, r, x, side, c, f, a, b, o)); return None

    def chicane(self, r, s, sd, o):
        """3 or 4 elements across the road, one side then the other; the free gap stays on the opposite side and the AI line goes through it"""
        M = self.M; n, L, W = o['count'], o['length'], self.W; best = None
        for ds in sorted(np.arange(-80, 81, 4.0), key=abs):
            x = s + ds + np.linspace(-L / 2, L / 2, n)
            if x[0] - 22 < r.s[0] or x[-1] + 22 > r.s[-1]: continue
            hw = (np.interp(x, r.s, r.wl) + np.interp(x, r.s, r.wr)) / 2; z = np.arange(x[0] - 4, x[-1] + 4, 1.5); edge = np.concatenate([r.at(z, a, .7)[0] for a in (1, -1)])
            if 2 * hw.min() - o['gap'] < .8: why = 'the road is too narrow (%.1f m) for a gap of %.1f m' % (2 * hw.min(), o['gap']); continue
            if W.off_road(edge).min() < .4: why = 'a junction'; continue
            if r is W.course and not M.ZONE and (x[0] < M.S[M.I_START] + 100 or x[-1] > M.S[M.I_FINISH] - 100): why = 'less than 100 m from the start or the finish'; continue
            if r is W.course and (M.BRIDGE_D | M.COVERED)[(M.S > x[0] - 8) & (M.S < x[-1] + 8)].any(): why = 'a bridge or a roundabout'; continue
            if r is W.course and M.ZONE and M.S[M.I_START] - 230 < x[-1] and x[0] < M.S[M.I_START] + 30: why = 'too close to the start'; continue
            if np.abs(np.interp(z, r.s, r.curve())).max() > 1 / 25: why = 'a bend too tight'; continue
            best = x; break
        if best is None: return locals().get('why', 'the road is too short here')
        x = best; at = [(sd if k % 2 == 0 else -sd) for k in range(n)]; gap = np.full(n, o['gap']); self.todo.append(('chicane', r, x, at, hw, gap, o['style']))
        if abs(ds) > 1: print('event: chicane moved %.0f m along the road' % ds)
        if r is W.course:          # smooth line through the middle of the gaps
            mid = [-a * (h - g / 2) for a, h, g in zip(at, hw, gap)]; k = np.r_[x[0] - 20, x, x[-1] + 20]; v = np.r_[0, mid, 0]; j = np.clip(np.searchsorted(k, M.S, 'right') - 1, 0, len(k) - 2); t = np.clip((M.S - k[j]) / (k[j + 1] - k[j]), 0, 1); w = v[j] + (v[j + 1] - v[j]) * (.5 - .5 * np.cos(np.pi * t)); M.AI_OFF[:] = np.where((M.S > k[0]) & (M.S < k[-1]), w, M.AI_OFF)
        return None

    def auto(self):
        """a sensible set. Never a chicane: those are only put by hand"""
        M, W, c = self.M, self.W, self.W.course; s0, s1 = M.S[self.i0], M.S[self.i1]; st = M.S[M.I_START]; put = lambda t, s, sd, **o: self.place(dict({k: a[0] if isinstance(a[0], str) else a[2] for k, a in OPT[t].items()}, type=t, road=c, s=float(s), sd=sd, side=None, **o), True)
        for t, s in (('ambulance', st + 40), ('parking', st + 90)):
            if not any(q[0] == t for q in self.todo):
                why = put(t, s, -1)
                if why: print('event: %s near the start: %s' % (t, why))
        k = c.curve(); d = np.diff(np.r_[0, (np.abs(k) > 1 / 60.0).astype(int), 0]); bends = [(a, b - 1) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if s0 + 30 < M.S[a] and M.S[b - 1] < s1 - 20]; turn = lambda a, b: abs(np.trapezoid(k[a:b + 1], M.S[a:b + 1]))
        for a, b in bends:          # tight hairpins: bales on the outside, from the middle to the way out
            if turn(a, b) > 1.7 and np.abs(k[a:b + 1]).max() > 1 / 24.0: put('barrier', (M.S[a] + M.S[b]) / 2 + 6, 1 if k[a:b + 1].mean() > 0 else -1, style='bales', length=max(20., min(M.S[b] - M.S[a], 50.)))
        for s in (st - 4, M.S[self.i1] if not M.ZONE else None):          # crowd fences at the start and at the finish
            if s is not None and not self.near('barrier', c, s, 40): [put('barrier', s, sd, style='fence', length=36) for sd in (1, -1)]
        want = [(M.S[a] - 10, turn(a, b)) for a, b in bends if turn(a, b) > .6] + [(M.S[int(M.road_dist(q[:1], q[1:])[1][0])] - 12, 1.0) for q, w in M.SIDE_MOUTHS if w > 1.9] + [(s1 - 60, 9), (st + 60, 9)]; n = 0
        for s, _ in sorted(want, key=lambda e: -e[1]):
            if s0 - 5 < s < s1 + 40 and not self.near('marshal', c, s, 260) and n < 16: n += any(put('marshal', s + a, sd) is None for a in (0, -8, 8) for sd in (-1, 1) if not self.near('marshal', c, s, 60))
        x = np.arange(s0 + 60, s1 - 40, 10.0); val = []
        for sd in (1, -1):          # spectators: inside of the bends and a little above the road first
            q, _, _, y = c.at(x, sd, 4.0); up = np.clip(M.ground0(q[:, 0], q[:, 1]) - y, -1.5, 1.5); val += [(float(u + 2.5 * min(1, max(0, -kk * sd * 40)) + self.r.random() * .4), s, sd) for u, s, kk in zip(up, x, np.interp(x, M.S, k))]
        n = 0
        for v, s, sd in sorted(val, reverse=True):
            if n >= min(12, 3 + (s1 - s0) / 500): break
            if v > -.6 and not self.near('spectators', c, s, 280) and put('spectators', s, sd, count=int(self.r.integers(8, 20)), length=float(self.r.integers(9, 18))) is None: n += 1

    # ---- flat areas
    def points(self): return [np.stack(np.meshgrid(np.arange(-a - 7, a + 7.1, 2.4), np.arange(-b - 7, b + 7.1, 2.4)), -1).reshape(-1, 2) @ np.array([f, [f[1], -f[0]]]) + c for c, f, a, b, *_ in self.pads]

    def flat(self, P, Hh, K):
        """ground of the areas at the height of the edge of their road, back to the natural one over 7 m"""
        for c, f, a, b, r, s, side, _ in self.pads:
            d = P - c; u, v = d @ f, d @ np.array([f[1], -f[0]]); e = np.hypot(np.maximum(np.abs(u) - a, 0), np.maximum(np.abs(v) - b, 0)); i = np.where((e < 8) & (K != 1))[0]
            if len(i): w = np.clip(1 - (e[i] - 1) / 7, 0, 1); w = w * w * (3 - 2 * w) * np.clip((self.W.off_road(P[i]) - .2) / .8, 0, 1); Hh[i] = Hh[i] * (1 - w) + (np.interp(s + u[i], r.s, r.yl if side > 0 else r.yr) - .10) * w
        return Hh

    # ---- the objects
    def build(self):
        import life, props
        M, W, r_ = self.M, self.W, self.r; v3 = lambda q, y: np.array([q[0], y, q[1]]); UP = props.UP; W.look(np.concatenate([q[4].reshape(1, 2) if q[0] in ('ambulance', 'parking') else q[1].at(np.atleast_1d(q[4] if q[0] in ('barrier', 'spectators') else q[2]), 1, 0)[0] for q in self.todo] + self.points()) if self.todo else np.zeros((1, 2)))
        g = lambda q: W.ground(np.asarray(q).reshape(-1, 2))[0]

        def line(r, x, side, off, step):
            """points of a line beside the road at equal distances: (x, y, z), towards the road"""
            q = r.at(x, side, off)[0]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; n = max(1, int(round(L[-1] / step))); t = np.interp(np.linspace(0, L[-1], n + 1), L, x); q, f, to, _ = r.at(t, side, off); return np.c_[q[:, 0], g(q), q[:, 1]], np.c_[to[:, 0], 0 * t, to[:, 1]]

        def bales(a, b, solid=True):
            """a wall of bales, two high, from a to b"""
            d = b - a; L = np.linalg.norm(d); n = max(1, int(round(L / 1.0))); B = props.basis(d); S = W.at('OBJ', a[[0, 2]])
            for h in (0, 1):
                m = n if h == 0 else max(1, n - 1)
                for k in range(m): c = a + d * ((k + .5 + (n - m) / 2) / n); t = r_.normal(0, .03); f = B[2] * math.cos(t) + B[0] * math.sin(t); S.box(np.array([np.cross(B[1], f), B[1], f]), c, (.48, .44, L / n - .03), 'bale', y0=h * .43 - .03, end='bale_end')
            if solid: W.solid(a, b, .5, -.2, .9)

        def concrete(a, b, cell):
            """a barrier with the wide foot, 1 m high"""
            d = b - a; L = np.linalg.norm(d); f = d / L; r = np.array([f[2], 0, -f[0]]); S = W.at('OBJ', a[[0, 2]]); sec = [(-.30, 0), (-.27, .12), (-.12, .38), (-.08, .95), (.08, .95), (.12, .38), (.27, .12), (.30, 0)]; e0, e1 = a + f * .02, b - f * .02
            for (x0, y0), (x1, y1) in zip(sec, sec[1:]): nn = (r * (x0 + x1) + UP * .15) if abs(x0 + x1) > .01 else UP; S.quad([e0 + r * x0 + UP * y0, e1 + r * x0 + UP * y0, e1 + r * x1 + UP * y1, e0 + r * x1 + UP * y1], nn, cell, v=(1 - y0, 1 - y0, 1 - y1, 1 - y1))
            for e, s in ((e0, -1), (e1, 1)): S.add([e + r * x + UP * y for x, y in sec], f * s, props.uv(cell, [x + .5 for x, _ in sec], [1 - y for _, y in sec]), [i for k in range(1, 7) for i in (0, k, k + 1)])
            W.solid(a, b, .5, -.2, 1.0)

        def tape(P, high=1.0):
            S = W.at('OBJ', P[0][[0, 2]])
            for p in P: S.tube(p - UP * .1, p + UP * (high + .08), .022, 'zinc', 4)
            for a, b in zip(P, P[1:]):
                L = np.linalg.norm(b - a); n = np.cross(b - a, UP)
                for u0, u1, ya, yb in ((0, .5, high, high - .06), (.5, 1, high - .06, high)):
                    A, B = a + (b - a) * u0 + UP * ya, a + (b - a) * u1 + UP * yb
                    for s in (1, -1): S.quad([A - UP * .075, B - UP * .075, B, A], n * s, 'tape', u=(0, min(1, L / 4), min(1, L / 4), 0), light=n * s + UP * .5)
            W.count('m of tape', int(sum(np.linalg.norm(b - a) for a, b in zip(P, P[1:]))))
        for kind, r, s, *a in self.todo:
            if kind == 'chicane':
                at, hw, gap, style = a
                for x, sd, h, w in zip(s, at, hw, gap):
                    e = [r.at([x], sd, v)[0][0] for v in (.6, w - 2 * h)]; y = g(e); p, q = (v3(*v) for v in zip(e, y)); (bales if style == 'bales' else lambda p, q: [concrete(p + (q - p) * t0, p + (q - p) * t1, c) for t0, t1, c in ((0, .5, 'plastic_r'), (.5, 1, 'plastic_w'))])(p, q)
                W.count('chicanes')
            elif kind == 'barrier':
                side, x, off, style = a; st = {'bales': 4.0, 'concrete': 3.0, 'tyres': .68, 'fence': 2.3, 'tape': 3.0}[style]; P, to = line(r, x, side, off, st)
                if style == 'bales': [bales(p, q) for p, q in zip(P, P[1:])]
                elif style == 'concrete': [concrete(p, q, 'concrete') for p, q in zip(P, P[1:])]
                elif style == 'tape': tape(P); continue
                elif style == 'tyres':
                    S = W.at('OBJ', P[0][[0, 2]]); [S.tube(p - UP * .05, p + UP * 1.0, .32, 'tyres' if k % 4 else 'plastic_w', 7, 'tyre_top') for k, p in enumerate(P)]; P5 = P[::4] if len(P) % 4 == 1 else np.r_[P[::4], P[-1:]]; [W.solid(p, q, .6, -.2, 1.0) for p, q in zip(P5, P5[1:])]
                else:
                    S = W.at('OBJ', P[0][[0, 2]])
                    for p, q, t in zip(P, P[1:], to):
                        d = (q - p) * .49; c = (p + q) / 2
                        for z in (1, -1): S.quad([c - d * z, c + d * z, c + d * z + UP * 1.1, c - d * z + UP * 1.1], t * z, 'fence', light=t * z + UP * .6)
                        for u in (-.8, .8): S.quad([c + d * u * 1.0 - t * .3 - d * .02 + UP * .03, c + d * u - t * .3 + d * .02 + UP * .03, c + d * u + t * .3 + d * .02 + UP * .03, c + d * u + t * .3 - d * .02 + UP * .03], UP, 'zinc')
                        W.solid(p, q, .2, -.2, 1.1)
                W.count('m of ' + style, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()))
            elif kind in ('ambulance', 'parking'):
                side, c, f, x, y, o = a; l = np.array([f[1], -f[0]]); n0 = W.stat.get('cars', 0)
                if kind == 'ambulance':
                    v = {'both': ('van', 'rescue')}.get(o['style'], ('van',) if o['style'] == 'ambulance' else ('rescue',))
                    for b, u in zip(v, (-4.2, 3.4) if len(v) > 1 else (0,)): W.car(c + f * u, f, body=b, what={'van': 'ambulance', 'rescue': 'rescue car'}[b])
                    G = np.arange(-x, x + .1, 2 * x / max(1, round(2 * x / 2))); H_ = np.arange(-y, y + .1, 2 * y / max(1, round(2 * y / 2))); Q = np.array([c + f * i + l * j for i in G for j in H_]); P = np.c_[Q[:, 0], g(Q) + .03, Q[:, 1]]; I = M.orient_up(P, M.strip_tris(len(G), len(H_))); M.add_node('1DIRT_RACE_PAD', P, M.vnormals(P, I), P[:, [0, 2]] / 6, I, 'pad_gravel', cast_shadows=False)
                else:
                    for j, z in ((y - 2.7, 1), (2.7 - y, -1)) if y > 6 else ((side * (y - 2.7), side),):
                        for i in np.arange(-x + 1.8, x - 1.2, 2.6):
                            if r_.random() < .86: k = int(r_.choice(props.RARE if r_.random() < .04 else props.COMMON)); W.car(c + f * (i + r_.normal(0, .1)) + l * (j + r_.normal(0, .2)), l * z * (1 if r_.random() < .7 else -1), k)
            elif kind == 'spectators':
                side, x, Q, n = a; tape(line(r, x, side, 2.4, 3.0)[0]); Q = Q[r_.permutation(len(Q))[:n]] + r_.normal(0, .13, (min(n, len(Q)), 2)); y = g(Q)
                for q, h in zip(Q, y): i = int(np.linalg.norm(r.q - q, axis=1).argmin()); to = r.q[i] - q; W.at('PEOPLE', q).person(v3(q, h), life.look_to(np.array([-r.lf[i][1], r.lf[i][0]]), to / np.linalg.norm(to)), int(r_.choice(props.FANS)), r_.uniform(.95, 1.04))
                W.count('spectators', len(Q))
            elif kind == 'marshal':
                side = a[0]; q, f, to, _ = r.at([s - 1.6, s - .4, s + .5, s + 1.6], side, np.array([1.8, 2.6, 2.7, 2.2])); y = g(q); p = [v3(*v) for v in zip(q, y)]; F = np.array([to[1][0], 0, to[1][1]]); face = -np.array([f[1][0], 0, f[1][1]]); S = W.at('OBJ', q[0]); k = int(r_.integers(1, 4)); W.at('PEOPLE', q[0]).person(p[0], life.look_to(f[0], to[0]), props.MARSHALS[0]); W.at('PEOPLE', q[1]).person(p[1] - F * .55, life.look_to(f[1], to[1]), props.MARSHALS[k]); W.count('marshals', 2)
                B = props.basis(F); T = p[1] + F * .1          # table with the radio, extinguisher, board of the post
                S.box(B, T, (1.0, .04, .55), 'wood', y0=.72); [S.box(B, T + B[0] * u + F * v, (.04, .74, .04), 'zinc', y0=-.02) for u in (-.45, .45) for v in (-.23, .23)]; S.box(B, T + B[0] * .2, (.24, .13, .16), 'dark', y0=.76); S.tube(T + B[0] * .28 + UP * .88, T + B[0] * .28 + UP * 1.25, .008, 'dark', 3)
                S.tube(p[2] - UP * .02, p[2] + UP * .46, .08, 'red', 7, 'dark'); S.tube(p[2] + UP * .46, p[2] + UP * .56, .025, 'dark', 4)
                S.tube(p[3] - UP * .3, p[3] + UP * 1.75, .025, 'zinc', 4); R = np.cross(UP, face) * .3; c = p[3] + UP * 1.75
                for z, cell in ((1, 'post'), (-1, 'zinc')): S.quad([c + face * .03 * z - R * z - UP * .3, c + face * .03 * z + R * z - UP * .3, c + face * .03 * z + R * z + UP * .3, c + face * .03 * z - R * z + UP * .3], face * z, cell)
        if self.keep or self.pads: W.book(np.concatenate(self.keep + self.points()))          # (nobody of the village stands there)
        life.mow(M, lambda Q: ~self.free(Q[:, 0], Q[:, 1], .3)); W.finish('RACE', {'OBJ': 260.0, 'PEOPLE': 190.0, 'CARS': 240.0})
