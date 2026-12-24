"""Life in the villages: a few people beside the roads and in front of bars, shops and churches, car parks with some parked cars.
Runs on the finished geometry of build_track.py (M) and only adds meshes. Stage file: "people": false, "car_parks": false turn them off.
World is also what race.py uses to find free places and the height of the ground."""
import math, hashlib
import numpy as np
from scipy.spatial import cKDTree
from matplotlib.path import Path
import props
from rays import Rays

TILE = 150.0; OCCUPANCY = (0.30, 0.50); UP = np.array([0, 1.0, 0])


class Road:
    """course or side road: centreline, left vector, half widths and heights of the two edges, all by the metre s"""
    def __init__(self, q, lf, wl, wr, yl, yr, s, strip=None): self.q, self.lf, self.wl, self.wr, self.yl, self.yr, self.s, self.strip = q, lf, wl, wr, yl, yr, s, strip

    def at(self, s, side, off):
        """points `off` m outside the edge on a side (1 left, -1 right): (x, z), direction of travel, towards the road, height of the edge"""
        s = np.atleast_1d(np.asarray(s, float)); g = lambda a: np.interp(s, self.s, a); lf = np.c_[g(self.lf[:, 0]), g(self.lf[:, 1])]; lf /= np.linalg.norm(lf, axis=1, keepdims=True)
        w = g(self.wl if side > 0 else self.wr) + off; return np.c_[g(self.q[:, 0]), g(self.q[:, 1])] + lf * (w * side)[:, None], np.c_[-lf[:, 1], lf[:, 0]], -lf * side, g(self.yl if side > 0 else self.yr)

    def curve(self):
        """1 / radius, averaged over 10 m; > 0 = turns right"""
        t = np.unwrap(np.arctan2(self.lf[:, 0], -self.lf[:, 1])); ds = np.maximum(np.gradient(self.s), 1e-3); n = max(1, int(5 / np.median(ds))); return np.convolve(np.pad(np.gradient(t) / ds, n, 'edge'), np.ones(2 * n + 1) / (2 * n + 1), 'valid')

    def unsafe(self, side):
        """outside of the bends, from just before they begin to 45 m past their end: cars that lose the road go there"""
        m = self.curve() * side > 1 / 130.0; d = np.diff(np.r_[0, m.astype(int), 0]); out = m.copy()
        for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]): out |= (self.s > self.s[a] - 12) & (self.s < self.s[b - 1] + 45)
        return out


class World:
    def __init__(self, M):
        self.M = M; self.walls = M.house_walls(); self.bm = M.building_mask(); y = M.H + M.road_y(M.HW, M.HW)
        self.course = Road(np.c_[M.CX, M.CZ], M.LEFT, M.HW, M.HW, y, y, M.S)
        self.sides = [Road(s['q'], s['lf'], s['wl'], s['wr'], s['yl'], s['yr'], s['sl'], s) for s in M.SIDE_STRIPS if not s['bridge'] and s['mname'] != 'rail' and len(s['q']) > 2]
        self.taken = set(); self.trees = None; self.soup = {}; self.phys = M.MB(); self.stat = {}; self.centres = []

    def off_road(self, Q):
        """metres from the nearest asphalt (or track of a railway)"""
        M = self.M; Q = np.asarray(Q, float).reshape(-1, 2); d, i = M.road_dist(Q[:, 0], Q[:, 1]); d = np.minimum(np.where(M.COVERED[i], 99.0, d - M.HW[i]), M.side_out(Q)); d = np.minimum(d, M.pkg_sdf(Q[:, 0], Q[:, 1]))
        for rb in M.ROUNDABOUTS: d = np.minimum(d, np.abs(np.hypot(Q[:, 0] - rb['c'][0], Q[:, 1] - rb['c'][1]) - rb['r']) - 4.0)
        return np.minimum(d, M.rail_out(Q) - 1.0) if M.RAILS else d

    def off_house(self, Q):
        """metres from the nearest wall, 0 inside a building"""
        Q = np.asarray(Q, float).reshape(-1, 2); d = self.walls.query(Q)[0] if self.walls is not None else np.full(len(Q), 99.0); m, x, z = self.bm          # (the mask is 1.5 m wider than the walls: inside = deep in it)
        i, j = np.clip((Q[:, 1] - z).astype(int), 1, m.shape[0] - 2), np.clip((Q[:, 0] - x).astype(int), 1, m.shape[1] - 2); deep = (m[i, j] > 0) & (m[i - 1, j] > 0) & (m[i + 1, j] > 0) & (m[i, j - 1] > 0) & (m[i, j + 1] > 0); return np.where(deep, 0.0, d)

    def off_tree(self, Q):
        Q = np.asarray(Q, float).reshape(-1, 2)
        if self.trees is None and len(self.M.TREES): self.trees = cKDTree(self.M.TREES)
        return self.trees.query(Q)[0] if self.trees is not None else np.full(len(Q), 99.0)

    def book(self, Q): self.taken |= set(map(tuple, np.floor(np.asarray(Q, float).reshape(-1, 2) / 0.9).astype(int)))

    def take(self, Q):
        """books the ground under the points Q (cells of 0.9 m); False if somebody has it already"""
        c = set(map(tuple, np.floor(np.asarray(Q, float).reshape(-1, 2) / 0.9).astype(int)))
        if c & self.taken: return False
        self.taken |= c; return True

    def look(self, Q):
        """reads the ground (road, dirt, grass: what is built) around the points Q, for ground()"""
        kd = cKDTree(np.asarray(Q).reshape(-1, 2)); T, K = [], []
        for n in self.M.NODES_OUT:
            if n.mesh is None or not n.mesh.renderable or not n.name.startswith(('1ROAD', '1DIRT', '1GRASS')): continue
            t = n.mesh.pos[n.mesh.idx.reshape(-1, 3)].astype(float); c = t.mean(1)[:, [0, 2]]; m = kd.query(c)[0] < np.linalg.norm(t[:, :, [0, 2]] - c[:, None], axis=2).max(1) + 9
            if m.any(): T.append(t[m]); K.append(np.full(int(m.sum()), int(not n.name.startswith('1GRASS'))))
        self.R = Rays(np.concatenate(T), np.concatenate(K))

    def ground(self, Q):
        """height of what a foot or a wheel finds there (not a bridge above), and whether it is asphalt"""
        Q = np.asarray(Q, float).reshape(-1, 2); y = self.M.terrain_h(Q[:, 0], Q[:, 1]).copy(); r, t, h = self.R.hits(Q[:, 0], Q[:, 1]); m = h < y[r] + 1.2; r, t, h = r[m], t[m], h[m]; o = np.lexsort((h, r)); k = np.zeros(len(Q), bool)
        y[r[o]] = h[o]; k[r[o]] = self.R.kind[t[o]] > 0; return y, k

    def at(self, kind, q):
        """mesh of a kind (people, cars...) of the tile around q"""
        return self.soup.setdefault((kind, int(q[0] // TILE), int(q[1] // TILE)), props.Soup())

    def stand(self, q, f, side=1.6, lng=3.6):
        """basis and foot of something with four wheels at q that looks towards f, lying on the ground"""
        r = np.array([f[1], -f[0]]); y, _ = self.ground([q + f * lng / 2, q - f * lng / 2, q + r * side / 2, q - r * side / 2]); a = np.array([f[0], (y[0] - y[1]) / lng, f[1]]); b = np.array([r[0], (y[2] - y[3]) / side, r[1]]); n = np.cross(a, b)
        return props.basis(a, n * np.sign(n[1])), np.array([q[0], y.mean() + .01, q[1]])

    def solid(self, a, b, thick, y0, y1): self.M.wall_prism(self.phys, np.array([a, b]), y0, y1, thick)

    def car(self, q, f, k=None, body=None, kind='CARS', what='cars'):
        cell = body or 'c%d' % k; body = body or props.CARS[k][0]; L, hw, ht = props.BODY[body][:3]; q, f = np.asarray(q, float), np.asarray(f, float); B, p = self.stand(q, f); self.at(kind, q).car(B, p, body, cell); d = B[2] * (L / 2 - .05); self.solid(p - d, p + d, 2 * hw - .06, 0.05, min(ht, 1.9)); self.count(what)

    def count(self, k, n=1): self.stat[k] = self.stat.get(k, 0) + n

    def finish(self, name, lod):
        """meshes of what was put in the tiles; lod: metres at which each kind is no longer drawn (from the edge of the piece)"""
        M = self.M; tris = pieces = 0
        if 'props' not in M.MATS and self.soup: M.TEX['props.dds'] = atlas(M); M.mat('props', 'props.dds', shader='ksPerPixelAT', at=True, ksAmbient=0.42, ksDiffuse=0.42, ksSpecular=0.12, ksSpecularEXP=35.0, ksAlphaRef=0.4)
        for (kind, *_), g in sorted(self.soup.items(), key=lambda e: e[0]):
            if not g.n: continue
            P, N, U, I = g.arrays()
            for used, inv in M.chunk_by_xy(P, I, 1e6): p = P[used]; r = float(np.linalg.norm(p - (p.min(0) + p.max(0)) / 2, axis=1).max()); M.add_node('%s_%s_%03d' % (name, kind, pieces), p, N[used], U[used], inv, 'props', lod_out=lod[kind] + r, cast_shadows=kind != 'LINES'); pieces += 1; tris += len(inv) // 3
        solid = sum(len(i) for i in self.phys.i) // 3
        if self.phys.nv: M.put_mesh('1WALL_' + name, self.phys, 'plinth', cast_shadows=False, renderable=False)
        self.soup = {}; self.phys = M.MB(); print('%s: %s; %d triangles in %d meshes, %d invisible ones for the collisions' % (name.lower(), ', '.join('%d %s' % (v, k) for k, v in self.stat.items()) or 'nothing', tris, pieces, solid)); self.stat = {}


def atlas(M):
    """the picture is kept on disk until props.py changes"""
    def tex_props(ver): return props.texture()
    return M.cached(tex_props)(hashlib.md5(open(props.__file__, 'rb').read()).hexdigest())


# ---------------------------------------------------------------- car parks
def row(s, bays, path):
    x = np.arange(s.s[0] + 1.5, s.s[-1] - 1.2, 2.5)
    for sd in (1, -1):
        if len(x) > 2: Q, t, to, _ = s.at(x, sd, 2.75); bays(Q, t, -to, path)


def car_parks(W, r):
    """areas mapped in OSM (amenity=parking) and aisles (service=parking_aisle): asphalt, bays with their lines, some cars. Roads and aisles stay free"""
    M = W.M; xz = lambda w: np.array([M.node_xz(n) for n in w['nodes'] if n in M.NODES], float).reshape(-1, 2); polys, ais = [], []; reach = (lambda q: M.zone_out(q[:, 0], q[:, 1]) < 0) if M.ZONE else (lambda q: M.near_dist(q[:, 0], q[:, 1]) < 220)
    for w in M.WAYS.values():
        t = w['tags']; low = t.get('layer', '0').startswith('-') or t.get('location') == 'underground' or t.get('covered') == 'yes' or t.get('indoor') == 'yes' or t.get('tunnel', 'no') != 'no'
        if t.get('amenity') == 'parking' and not low and 'building' not in t and t.get('parking', 'surface') in ('surface', 'street_side', 'lane', 'yes', 'layby') and len(w['nodes']) > 3:
            p = xz(w)
            if len(p) > 3 and reach(p.mean(0)[None])[0]: polys.append(p[:-1] if np.allclose(p[0], p[-1]) else p)
        if t.get('service') == 'parking_aisle' and not low:
            p = xz(w)
            if len(p) > 1: ais.append(np.concatenate([a + (b - a) * np.arange(0, 1, 1 / max(1, np.linalg.norm(b - a) / 1.5))[:, None] for a, b in zip(p, p[1:])]))
    ka = cKDTree(np.concatenate(ais)) if ais else None; aisles = [s for s in W.sides if ka is not None and np.median(ka.query(s.q)[0]) < 1.2]; ends = []
    for s in W.sides:          # what goes in and out of the areas: nothing is parked in front of the end of a road
        for i, d in ((0, -1), (-1, 1)): t = np.array([-s.lf[i][1], s.lf[i][0]]) * d; ends += [s.q[i] + t * a for a in (0, 1.5, 3, 4.5, 6)]
    ke = cKDTree(np.array(ends)) if ends else None; grid = np.array([(a, b) for a in (-.75, 0, .75) for b in (-2.0, -.7, .7, 2.0)]); runs, areas = [], []

    def bays(C, t, d, path):
        """a row of bays at the centres C (t along the row, d towards the head of each bay): the free ones, in groups"""
        G = C[:, None] + t[:, None] * grid[None, :, :1] + d[:, None] * grid[None, :, 1:]; F = G.reshape(-1, 2); sh = lambda a: a.reshape(len(C), -1); good = (sh(W.off_road(F)).min(1) > .3) & reach(C)
        if not good.any(): return
        good &= (sh(W.off_house(F)).min(1) > .9) & (sh(W.off_tree(F)).min(1) > 1.0) & (np.ptp(sh(M.terrain_h(F[:, 0], F[:, 1])), axis=1) < .9)
        if ke is not None: good &= sh(ke.query(F)[0]).min(1) > 1.7
        if path is not None: good &= sh(path.contains_points(F)).all(1)
        ok = np.zeros(len(C), bool)
        for i in np.where(good)[0]: ok[i] = W.take(G[i])
        e = np.where(np.diff(np.r_[0, ok, 0]) != 0)[0]; runs.extend((C[a:b], t[a:b], d[a:b], path is None) for a, b in zip(e[::2], e[1::2]) if b - a > 2)
    for p in polys:
        path = Path(p); c, e, n, a, b, _ = M.min_rect(p); mine = [s for s in aisles if path.contains_points(s.q).mean() > .4]; h = M.terrain_h(p[:, 0], p[:, 1])
        if a * b < 20 or np.ptp(h) > .12 * 2 * a + 1: continue
        areas.append(p)
        for s in mine: row(s, bays, path)
        if not mine:          # rows along the longer side: bays, aisle, bays, and again
            wd = 2 * b; x = np.arange(-a + 1.5, a - 1.3, 2.5); at = [2.7] if wd < 16.2 else [v for k in range(int(wd // 16.2)) for v in (k * 16.2 + 2.7, k * 16.2 + 13.6)]
            for m, v in enumerate(at if wd > 5.2 else ()): bays(c + e * x[:, None] + n * (v - b), np.tile(e, (len(x), 1)), np.tile(n * (1 if m % 2 else -1), (len(x), 1)), path)
    for s in aisles:          # aisles without a mapped area
        if not any(Path(p).contains_points(s.q).mean() > .4 for p in polys): row(s, bays, None)
    if not runs and not areas: return
    pts = np.concatenate([q[0] for q in runs] + [p.mean(0) + (p - p.mean(0)) * k for p in areas for k in (1, .66, .33)]); W.look(pts); mb = M.MB()

    def lay(Q, I):          # asphalt that follows the ground: 4 cm over it, 3 cm under the roads it touches
        y, k = W.ground(Q); P = np.c_[Q[:, 0], y + np.where(k, -.03, .04), Q[:, 1]]; I = M.orient_up(P, np.asarray(I)); T = I.reshape(-1, 3)
        b = np.array([(1, 1, 0), (0, 1, 1), (1, 0, 1), (.67, .67, .67), (1.4, .3, .3), (.3, 1.4, .3), (.3, .3, 1.4)]) / 2; b /= b.sum(1, keepdims=True); V = np.einsum('kc,tcd->tkd', b, P[T]); gy, gk = W.ground(V[..., [0, 2]]); gy = np.where(gk, -1e9, gy + .02).reshape(V.shape[:2])
        for _ in range(4):          # where the ground comes through between the points, the corners go up
            up = np.maximum((gy - np.einsum('kc,tc->tk', b, P[T][..., 1])).max(1), 0); d = np.zeros(len(P)); np.maximum.at(d, T.ravel(), np.repeat(up, 3)); P[:, 1] += np.where(k, 0, np.minimum(d, .15))
        mb.add(P, M.vnormals(P, I), P[:, [0, 2]] / 5, I)
    for p in areas:
        path = Path(p); lo, hi = p.min(0), p.max(0); g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], 2.0), np.arange(lo[1], hi[1], 2.0)), -1).reshape(-1, 2); g = g[path.contains_points(g)]
        ring = np.concatenate([a + (b - a) * np.arange(0, 1, 1 / max(1, round(np.linalg.norm(b - a) / 2)))[:, None] for a, b in zip(p, np.roll(p, -1, 0))])
        if len(g): g = g[cKDTree(ring).query(g)[0] > .7]
        Q = np.r_[ring, g]; T = M.Delaunay(Q).simplices; c = Q[T].mean(1); T = T[path.contains_points(c) & (W.off_road(c) > -.6) & (W.off_house(c) > .1)]
        if len(T): used, inv = np.unique(T, return_inverse=True); lay(Q[used], inv.reshape(-1))
    for C, t, d, bare in runs:          # along an aisle without a mapped area: only the strips of the bays
        if bare: X = np.r_[C - t * 1.25, C[-1:] + t[-1:] * 1.25]; D = np.r_[d, d[-1:]]; lay(np.concatenate([X + D * v for v in (-2.85, 0, 2.6)]), M.strip_tris(3, len(X)))
    if not mb.nv: return
    P, N, U, I = (np.concatenate(a) for a in (mb.p, mb.n, mb.uv, mb.i)); q = P[I.reshape(-1, 3)]; W.count('m2 of asphalt', int(np.abs(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])[:, 1]).sum() / 2))
    for k, (used, inv) in enumerate(M.chunk_by_xy(P, I, 450.0)): M.add_node('1ROAD_PARK_%d' % k, P[used], N[used], U[used], inv, 'road_apex', cast_shadows=False)
    W.look(pts); houses = cKDTree(np.array(W.centres)) if W.centres else None; spots = []
    for C, t, d, _ in runs:
        X = np.r_[C - t * 1.25, C[-1:] + t[-1:] * 1.25]; D = np.r_[d, d[-1:]]; w = np.r_[t, t[-1:]] * .06; Q = np.concatenate([np.stack([X + D * a - w, X + D * a + w, X + D * b + w, X + D * b - w], 1) for a, b in ((-2.45, 0), (0, 2.4))]); y = W.ground(Q)[0].reshape(-1, 4) + .018
        for q, h in zip(Q, y): W.at('LINES', q[0]).quad(np.c_[q[:, 0], h, q[:, 1]], UP, 'white')
        town = houses is not None and len(houses.query_ball_point(C.mean(0), 260)) > 90; occ = r.uniform(*OCCUPANCY) * (1 if town else .55); W.count('bays', len(C))
        spots += [(C[i] + r.normal(0, .07, 2) + d[i] * r.uniform(-.2, .15), d[i] * (1 if r.random() < .7 else -1)) for i in range(len(C)) if r.random() < occ]
    if len(spots) > 350: spots = [spots[i] for i in np.sort(r.permutation(len(spots))[:350])]
    kind = np.where(r.random(len(spots)) < .04, r.choice(props.RARE, len(spots)), r.choice(props.COMMON, len(spots)))
    if len(spots) > 2 and not np.isin(kind, props.RARE).any(): kind[r.integers(len(spots))] = r.choice(props.RARE)
    for (q, f), k in zip(spots, kind): W.car(q, f, int(k))
    kb = cKDTree(np.concatenate([q[0] for q in runs])) if runs else None; mow(M, lambda Q: np.any([Path(p).contains_points(Q) for p in areas] + [kb.query(Q)[0] < 2.6 if kb else np.zeros(len(Q), bool)], 0))


def mow(M, inside):
    """takes away the tufts of grass that stand where something was built after them"""
    out = []
    for n in M.NODES_OUT:
        if n.name.startswith('TUFTS_'):
            t = n.mesh.idx.reshape(-1, 3); k = ~inside(n.mesh.pos[t].mean(1)[:, [0, 2]].astype(float))
            if not k.any(): continue
            if not k.all(): u, i = np.unique(t[k], return_inverse=True); m = n.mesh; m.pos, m.nrm, m.uv, m.idx = m.pos[u], m.nrm[u], m.uv[u], i.reshape(-1).astype(np.uint32)
        out.append(n)
    M.NODES_OUT[:] = out


# ---------------------------------------------------------------- people of the villages
def look_to(fwd, to, flip=1):
    """a flat figure is seen well both by who arrives and by who passes: turned half to the road, half against the traffic"""
    f = to * .75 - fwd * .66 * flip; f /= np.linalg.norm(f); return np.array([f[0], 0, f[1]])


def villagers(W, r):
    """sparse: at the bus stops, in front of bars, shops and churches, along the village roads. Always off the asphalt, no collision"""
    M = W.M; out = []
    if not W.centres: return
    kc = cKDTree(np.array(W.centres)); roads = [W.course] + W.sides; own = np.concatenate([np.full(len(s.q), k) for k, s in enumerate(roads)]); ix = np.concatenate([np.arange(len(s.q)) for s in roads]); kr = cKDTree(np.concatenate([s.q for s in roads]))
    reach = (lambda q: M.zone_out(np.array([q[0]]), np.array([q[1]]))[0] < 0) if M.ZONE else (lambda q: M.near_dist(np.array([q[0]]), np.array([q[1]]))[0] < 130); turn = lambda: 1 if r.random() < .6 else -1

    def beside(p, off, walk=False, n=1):
        """n people at the edge of the road nearest to p, on the side of p"""
        d, i = kr.query(p)
        if d > 45 or not reach(p): return
        s = roads[own[i]]; k = ix[i]; sd = 1 if (p - s.q[k]) @ s.lf[k] >= 0 else -1; x = s.s[k] + r.uniform(-1, 1)
        for j in range(n): q, f, to, y = s.at(x + j * r.uniform(.6, .9), sd, off + r.uniform(0, .5)); out.append((q[0], look_to(f[0], to[0], turn()), y[0], walk))
    for n, t in M.POI.items():
        if n not in M.NODES: continue
        p = np.array(M.node_xz(n), float)
        if t.get('highway') == 'bus_stop' and r.random() < .55: beside(p, 1.5, n=int(r.integers(1, 4)))
        elif (t.get('amenity') in ('bar', 'cafe', 'pub', 'restaurant', 'ice_cream', 'pharmacy', 'post_office', 'place_of_worship', 'marketplace', 'bank') or t.get('shop')) and r.random() < .4: beside(p, 1.6, n=int(r.integers(1, 3)))
    for w in M.WAYS.values():
        t = w['tags']; front = t.get('building') in ('church', 'chapel') or t.get('amenity') in ('place_of_worship', 'bar', 'cafe', 'restaurant', 'school')
        path = (t.get('highway') in ('pedestrian', 'footway') or t.get('place') == 'square') and t.get('footway') != 'crossing' and t.get('tunnel', 'no') == 'no'
        if not front and not path: continue
        p = np.array([M.node_xz(n) for n in w['nodes'] if n in M.NODES], float)
        if len(p) < 2: continue
        if front:
            if r.random() < .6: beside(p[kr.query(p)[0].argmin()], 2.0, n=int(r.integers(1, 4)))
            continue
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
        for x in r.uniform(0, L[-1], r.poisson(L[-1] / 220)):
            q = np.array([np.interp(x, L, p[:, 0]), np.interp(x, L, p[:, 1])]); d, i = kr.query(q)
            if 3 < d < 35 and reach(q): s, k = roads[own[i]], ix[i]; out.append((q, look_to(np.array([-s.lf[k][1], s.lf[k][0]]), (s.q[k] - q) / d, turn()), s.yl[k], True))
    for s in roads:
        for x in r.uniform(s.s[0], s.s[-1], r.poisson((s.s[-1] - s.s[0]) / 150)):
            i = int(np.abs(s.s - x).argmin())
            if len(kc.query_ball_point(s.q[i], 55)) >= 5: beside(s.q[i] + s.lf[i] * r.choice((-1, 1)) * (s.wl[i] + 1), 1.2, r.random() < .65, 1 if r.random() < .75 else 2)
    if not out: return
    q = np.array([o[0] for o in out]); i = np.where((W.off_road(q) > 1.0) & (W.off_house(q) > .55) & (W.off_tree(q) > .6))[0]; i = np.sort(r.permutation(i)[:450 if M.ZONE else 220])
    if not len(i): return
    W.look(q[i])
    for j, h in zip(i, W.ground(q[i])[0]):
        p, f, yr, walk = out[j]
        if abs(h - yr) < 1.6 and W.take([p]): W.at('PEOPLE', p).person([p[0], h, p[1]], f, int(r.choice(props.WALKERS if walk else props.TOWN)), r.uniform(.95, 1.04)); W.count('people')


def build(M, W):
    """people and car parks of the villages (also without an event)"""
    r = np.random.default_rng(77)
    for w in M.WAYS.values():
        if w['tags'].get('building', 'no') != 'no':
            p = [M.node_xz(n) for n in w['nodes'] if n in M.NODES]
            if len(p) > 3: W.centres.append(np.mean(p, 0))
    if M.CFG.get('car_parks', True): car_parks(W, r)
    if M.CFG.get('people', True): villagers(W, r)
    W.finish('LIFE', {'PEOPLE': 120.0, 'CARS': 220.0, 'LINES': 160.0})
