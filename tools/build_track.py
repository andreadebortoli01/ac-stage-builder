"""Builds an Assetto Corsa point-to-point stage from a config:  python tools/build_track.py stages/<id>.json
Real geometry from OpenStreetMap, elevation from TINITALY 10 m DTM, horizon from Copernicus GLO-30 + Sentinel-2."""
import os, re, sys, json, math, shutil, heapq
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.spatial import cKDTree, Delaunay
from scipy.interpolate import RegularGridInterpolator, LinearNDInterpolator
from scipy.ndimage import gaussian_filter1d, binary_closing, binary_opening
sys.path.insert(0, os.path.dirname(__file__))
import kn5, dds, pacenotes, struct, io
import textures, road_profile, road_network, street
from rays import Rays

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WORK as ROOT, APP
_cfgp = next((a for a in sys.argv[1:] if a.endswith('.json')), os.environ.get('STAGE', os.path.join(ROOT, 'stages', 'mostaccin.json')))
CFG = json.load(open(_cfgp, encoding='utf8'))
TRACK_ID = CFG['id']
DATA = os.path.join(ROOT, 'data', 'stages', TRACK_ID)
META = json.load(open(os.path.join(DATA, 'meta.json')))
OUT = os.path.join(ROOT, 'build', 'tracks', TRACK_ID)
rng = np.random.default_rng(42)

# ============================================================== projection
LAT0, LON0 = META['origin']
MX = 111320 * math.cos(math.radians(LAT0)); MY = 110574.0
_far = np.load(os.path.join(DATA, 'far.npz'))
LATS, LONS, DZ = _far['lats'], _far['lons'], _far['Z']


def to_xz(lat, lon):
    """AC coords: X = east, Z = -north"""
    return (np.asarray(lon) - LON0) * MX, -(np.asarray(lat) - LAT0) * MY


# DEM interpolator in (north, east)
_dn = (LATS - LAT0) * MY; _de = (LONS - LON0) * MX
_Zf = DZ.copy()
if np.isnan(_Zf).any():
    from scipy.ndimage import distance_transform_edt
    idx = distance_transform_edt(np.isnan(_Zf), return_distances=False, return_indices=True)
    _Zf = _Zf[tuple(idx)]
_dem_i = RegularGridInterpolator((_dn, _de), _Zf, bounds_error=False, fill_value=None)


from pyproj import Transformer
_TIN = np.load(os.path.join(DATA, 'tinitaly.npz'))
_TZ = _TIN['Z'].astype(np.float64); _TZ[_TZ < -1000] = np.nan
_TE0, _TN1, _TRES = float(_TIN['E0']), float(_TIN['N1']), float(_TIN['res'])
_tr = Transformer.from_crs(4326, 32632, always_xy=True)
_tn = _TN1 - (np.arange(_TZ.shape[0]) + 0.5) * _TRES      # decreasing northing
_te = _TE0 + (np.arange(_TZ.shape[1]) + 0.5) * _TRES
_tin_i = RegularGridInterpolator((-_tn, _te), np.nan_to_num(_TZ, nan=np.nanmean(_TZ)), bounds_error=False, fill_value=np.nan)


def xz_to_latlon(X, Z):
    return LAT0 + (-np.asarray(Z)) / MY, LON0 + np.asarray(X) / MX


def dem_h(X, Z):
    X = np.atleast_1d(np.asarray(X, float)); Z = np.atleast_1d(np.asarray(Z, float))
    la, lo = xz_to_latlon(X, Z)
    e, n = _tr.transform(lo, la)
    h = _tin_i(np.c_[-n, e])
    bad = np.isnan(h)
    if bad.any(): h[bad] = _dem_i(np.c_[-Z[bad], X[bad]])
    return h


# extent of the detailed DEM in local coords (for terrain grid + far-terrain hole)
def tin_extent():
    la = np.array(META['dem_bbox'][:2]); lo = np.array(META['dem_bbox'][2:])
    x, z = to_xz(la, lo)
    return min(x), max(x), min(z), max(z)


# ============================================================== OSM
osm = json.load(open(os.path.join(DATA, 'osm_all.json')))
NODES = {int(k): v for k, v in osm['nodes'].items()}
WAYS = osm['ways']
POI = {int(k): v for k, v in osm.get('poi', {}).items()}       # tagged points: signs, lamps, single trees, pylons


def node_xz(n):
    la, lo = NODES[n]; x, z = to_xz(la, lo); return float(x), float(z)


# graph for routing
G = {}; WNAME = {}
ROADT = ('primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'service', 'living_street', 'track',
         'motorway', 'trunk', 'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link')
UNPAVED = {'unpaved', 'gravel', 'fine_gravel', 'compacted', 'dirt', 'earth', 'ground', 'grass', 'sand', 'mud', 'pebblestone',
           'rock', 'woodchips', 'grass_paver', 'clay'}


def is_unpaved(t):
    """OSM tags -> dirt road? surface= decides; with no surface a 'track' is dirt unless tracktype=grade1 (solid/paved)"""
    sf = (t.get('surface') or '').split(';')[0].strip()
    if sf: return sf in UNPAVED
    return t.get('highway') == 'track' and t.get('tracktype') != 'grade1'
for wid, w in WAYS.items():
    t = w['tags']
    if t.get('highway') not in ROADT: continue
    ns = [n for n in w['nodes'] if n in NODES]
    pen = 3.0 if t['highway'] in ('living_street', 'track') or t['highway'].startswith('motorway') else 1.0
    for a, b in zip(ns, ns[1:]):
        (x1, z1), (x2, z2) = node_xz(a), node_xz(b); L = math.hypot(x2 - x1, z2 - z1)
        G.setdefault(a, []).append((b, L * pen)); G.setdefault(b, []).append((a, L * pen))
        WNAME[(a, b)] = WNAME[(b, a)] = (t.get('name', ''), t.get('ref', ''), wid)


def nearest_node(lat, lon, ok=None):
    return min(ok or G, key=lambda n: (NODES[n][0] - lat) ** 2 + ((NODES[n][1] - lon) * 0.7) ** 2)


def shortest(s, e, ok=None):
    dist = {s: 0}; prev = {}; pq = [(0, s)]
    while pq:
        c, u = heapq.heappop(pq)
        if u == e: break
        if c > dist[u]: continue
        for v, w in G[u]:
            if c + w < dist.get(v, 1e18) and (ok is None or v in ok): dist[v] = c + w; prev[v] = u; heapq.heappush(pq, (c + w, v))
    if e not in dist: raise SystemExit('No road connects two of the points on OpenStreetMap: move them onto the same road network')
    p = [e]
    while p[-1] != s: p.append(prev[p[-1]])
    return p[::-1]


# open world ("type": "zone"): a square where every road is built. One road through the middle, chosen here, is the "course"
# (AI line, start, cameras, best asphalt); all the others are side roads like those of a normal stage
ZONE = None
if CFG.get('type') == 'zone':
    _zx, _zz = to_xz(*CFG['center']); _zh = CFG['size_m'] / 2.0; ZONE = (float(_zx - _zh), float(_zx + _zh), float(_zz - _zh), float(_zz + _zh))


def zone_out(X, Z):
    """distance outside the sides of the square (< 0 inside)"""
    return np.maximum(np.maximum(ZONE[0] - X, X - ZONE[1]), np.maximum(ZONE[2] - Z, Z - ZONE[3]))


def zone_lines():
    """every drivable way inside the square, a point every 2 m: [(way id, points)], cut at the sides of the square"""
    out = []
    for wid, w in WAYS.items():
        if w['tags'].get('highway') not in ROADT or w['tags'].get('area') == 'yes': continue
        p = np.array([node_xz(n) for n in w['nodes'] if n in NODES])
        if len(p) < 2: continue
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; s = np.linspace(0, L[-1], int(L[-1] / 2.0) + 2); q = np.c_[np.interp(s, L, p[:, 0]), np.interp(s, L, p[:, 1])]
        idx = np.where(zone_out(q[:, 0], q[:, 1]) <= 0)[0]
        if len(idx): out += [(wid, q[r]) for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1) if len(r) > 1]
    return out


def yes(t, k): return t.get(k, 'no') not in ('no', '')


lay = road_network.layer


def crossings(P, Q=None):
    """where a polyline crosses itself (or another one, Q): [(segment, segment, point)]; meeting at a common end is not a crossing"""
    P = np.asarray(P, float); R = P if Q is None else np.asarray(Q, float); out = []
    if len(P) < 2 or len(R) < 2: return out
    a, r = P[:-1], np.diff(P, axis=0); c, q = R[:-1], np.diff(R, axis=0); lo, hi = np.minimum(c, c + q), np.maximum(c, c + q)
    for i in range(len(a)):
        m = np.where((lo <= np.maximum(a[i], a[i] + r[i])).all(1) & (hi >= np.minimum(a[i], a[i] + r[i])).all(1))[0]
        if Q is None: m = m[m > i + 1]
        if not len(m): continue
        D = r[i, 0] * q[m, 1] - r[i, 1] * q[m, 0]; ok = np.abs(D) > 1e-9; m, D = m[ok], D[ok]; w = c[m] - a[i]
        t = (w[:, 0] * q[m, 1] - w[:, 1] * q[m, 0]) / D; u = (w[:, 0] * r[i, 1] - w[:, 1] * r[i, 0]) / D
        out += [(i, int(k), a[i] + r[i] * t_) for k, t_, u_ in zip(m, t, u) if 1e-6 < t_ < 1 - 1e-6 and 1e-6 < u_ < 1 - 1e-6]
    return out


def zone_spine(ban=frozenset()):
    """main road of the square: from the road nearest to the centre, the two best branches that leave in opposite directions, joined
    end - centre - end. They come from one tree of shortest paths: branches with different first edges share no node, so the
    road never crosses itself. Returns (nodes, node of the centre), the longer half ahead of the start"""
    cost = {'primary': 1.0, 'secondary': 1.0, 'tertiary': 1.0, 'unclassified': 1.2, 'trunk': 1.5, 'residential': 1.8, 'living_street': 3.0}          # (others 6)
    gain = {'primary': 1.0, 'secondary': 1.0, 'tertiary': 1.0, 'unclassified': 0.9, 'trunk': 0.6, 'residential': 0.5, 'living_street': 0.3, 'service': 0.1}  # worth of a metre
    cl = lambda a, b: WAYS[WNAME[(a, b)][2]]['tags'].get('highway', '').replace('_link', '')
    XZ = {n: np.array(node_xz(n)) for n in G}; ok = {n for n, p in XZ.items() if zone_out(*p) < -40}; c = np.array([(ZONE[0] + ZONE[1]) / 2, (ZONE[2] + ZONE[3]) / 2])
    if not ok: raise SystemExit('No road inside the square: move the centre of the zone')
    far = {n: float(np.linalg.norm(XZ[n] - c)) for n in ok}; near = sorted(ok, key=far.get); cls = {n: {cl(n, v) for v, _ in G[n]} for n in near}
    main = [n for n in near if far[n] < 400 and cls[n] & {'primary', 'secondary', 'tertiary', 'unclassified'}]; best = None
    for c0 in (main or [n for n in near if far[n] < 400 and 'residential' in cls[n]] or near)[:40]:
        dist = {c0: 0.0}; val = {c0: 0.0}; m = {c0: 0.0}; prev = {}; first = {}; pq = [(0.0, c0)]; done = set()
        while pq:
            d_, u = heapq.heappop(pq)
            if u in done: continue
            done.add(u)
            for v, _ in G[u]:
                if v not in ok or v in done or frozenset((u, v)) in ban: continue
                k = cl(u, v); L = float(np.linalg.norm(XZ[v] - XZ[u])); e = d_ + L * cost.get(k, 6.0)
                if e < dist.get(v, 1e18): dist[v] = e; prev[v] = u; first[v] = v if u == c0 else first[u]; val[v] = val[u] + L * gain.get(k, -0.3); m[v] = m[u] + L; heapq.heappush(pq, (e, v))
        def way(n):
            p = [n]
            while p[-1] != c0: p.append(prev[p[-1]])
            return p[::-1]
        tips = {}
        for n in first:
            if val[n] > 0 and (first[n] not in tips or val[n] > val[tips[first[n]]]): tips[first[n]] = n
        br = [way(n) for n in tips.values()]
        dr = [next((XZ[n] for n in p if np.linalg.norm(XZ[n] - XZ[c0]) > 15), XZ[p[-1]]) - XZ[c0] for p in br]; dr = [v / (np.linalg.norm(v) + 1e-9) for v in dr]
        for i in range(len(br)):         # one branch alone (the centre is at the end of a road) only if there is nothing better
            for j in [i] + list(range(i + 1, len(br))):
                a, b = br[i], br[j]; two = i != j and float(dr[i] @ dr[j]) < -0.35          # a turn of less than 70 degrees at the centre
                if i != j and not two: continue
                q = (2 if two and min(m[a[-1]], m[b[-1]]) > 150 else 1 if two else 0, val[a[-1]] + (val[b[-1]] if two else 0))
                if best is None or q > best[0]: best = (q, (a, b) if two else (a[:1], a), c0) if not two or m[a[-1]] <= m[b[-1]] else (q, (b, a), c0)
        if best is not None and best[0][0] == 2: break                    # the first good one: the start stays as close as possible to the centre
    if best is None: raise SystemExit('No road long enough inside the square: move the centre of the zone or make it larger')
    return best[1][0][::-1] + best[1][1][1:], best[2]


def no_spurs(path):
    """a stop put on a dead end, or on the first metres of a side street, makes the route go in and come straight back: that piece is
    left out (a car cannot turn round on the spot, and the road would lie on itself)"""
    p, n = [], 0
    for v in path:
        p.append(v)
        while len(p) > 2 and p[-1] == p[-3]: del p[-2:]; n += 1
    if n: print('route: %d there-and-back pieces left out (a stop on a dead end or on a side street)' % n)
    e = [frozenset(x) for x in zip(p, p[1:])]
    if len(set(e)) < len(e): print('WARNING: the route runs twice over the same road for %d m' % sum(math.dist(node_xz(a), node_xz(b)) for k, (a, b) in enumerate(zip(p, p[1:])) if e[k] in e[:k]))
    return p


def zone_tour():
    """main road of an open world with stops ("tappe"): the tour through them, on the roads of the square"""
    ok = {n for n in G if zone_out(*node_xz(n)) < -20}; at = [nearest_node(*t, ok) for t in TAPPE]; p = at[:1]
    for a, b in zip(at, at[1:]): p += shortest(a, b, ok)[1:]
    p = no_spurs(p)
    if len(p) < 3 or sum(math.dist(node_xz(a), node_xz(b)) for a, b in zip(p, p[1:])) < 250: raise SystemExit('The stops are too close to each other: spread them along at least 300 m of road')
    return p, p[0]


TAPPE = [tuple(t) for t in CFG.get('tappe', [])] if ZONE else []
FINISH = tuple(CFG['finish'])
WP = ([tuple(CFG['approach'])] if CFG.get('approach') else []) + [tuple(p) for p in CFG['waypoints']] + [FINISH] + ([tuple(CFG['beyond'])] if CFG.get('beyond') else [])
path = []
if ZONE:
    WP = []; _ban = set()
    if TAPPE: path, Z_MID = zone_tour()
    for _ in range(0 if TAPPE else 30):          # over a flyover and then under it: the main road stays on the bridge, the road below is one of the others
        path, Z_MID = zone_spine(_ban); _x = crossings([node_xz(n) for n in path]); _m = path.index(Z_MID)
        if not _x: break
        _ban |= {frozenset(path[k:k + 2]) for k in [max(_x[0][:2], key=lambda k: (-lay(WAYS[WNAME[(path[k], path[k + 1])][2]]['tags']), abs(k - _m)))]}
for a, b in zip(WP, WP[1:]):
    seg = shortest(nearest_node(*a), nearest_node(*b)); path += seg if not path else seg[1:]
if not ZONE: path = no_spurs(path)


def extend(path, metres, at_end=True):
    """continue along the most straight-ahead road from one end of the path (start grid / run-off)"""
    p = list(path) if at_end else list(path[::-1])
    got = 0.0
    while got < metres:
        a, b = p[-2], p[-1]
        (ax, az), (bx, bz) = node_xz(a), node_xz(b)
        d0 = np.array([bx - ax, bz - az]); d0 /= np.linalg.norm(d0) + 1e-9
        best, bdot = None, -0.2
        prev = WNAME.get((a, b), ('', '', None))
        for v, w in G[b]:
            if v == a or v in p[-30:]: continue
            vx, vz = node_xz(v); d1 = np.array([vx - bx, vz - bz]); L = np.linalg.norm(d1)
            if L < 0.01: continue
            dt = float(d0 @ (d1 / L))
            cur = WNAME.get((b, v), ('', '', None))
            if prev[0] and cur[0] == prev[0] or prev[1] and cur[1] == prev[1]: dt += 0.6     # same road name / ref
            hw_ = WAYS[cur[2]]['tags'].get('highway') if cur[2] else ''
            if hw_ in ('track', 'service', 'path', 'footway'): dt -= 0.5
            if dt > bdot: best, bdot = v, dt
        if best is None: break
        got += math.hypot(*(np.array(node_xz(best)) - np.array(node_xz(b)))); p.append(best)
    return p if at_end else p[::-1]


# extra roads: streets built around the stage (drivable, with terrain/houses/trees) but not part of the timed course
EXTRA_WAYS = set(); EXTRA_PTS = np.zeros((0, 2))
for _er in CFG.get('extra_roads', []):
    _ep = []
    for a, b in zip(_er, _er[1:]):
        seg = shortest(nearest_node(*a), nearest_node(*b)); _ep += seg if not _ep else seg[1:]
    for a, b in zip(_ep, _ep[1:]): EXTRA_WAYS.add(WNAME[(a, b)][2])
    _q = np.array([node_xz(n) for n in _ep])
    for a, b in zip(_q, _q[1:]):
        k_ = max(1, int(np.linalg.norm(b - a) / 2.0))
        EXTRA_PTS = np.r_[EXTRA_PTS, a + (b - a) * np.linspace(0, 1, k_, endpoint=False)[:, None]]
ZONE_LINES = zone_lines() if ZONE else []          # in an open world: all of them
if ZONE: EXTRA_WAYS = {w_ for w_, _ in ZONE_LINES}; EXTRA_PTS = np.concatenate([q_ for _, q_ in ZONE_LINES])
if len(EXTRA_PTS): print('extra roads: %d ways, %.0f m' % (len(EXTRA_WAYS), len(EXTRA_PTS) * 2.0))
KD_X = cKDTree(EXTRA_PTS) if len(EXTRA_PTS) else None


def extra_dist(X, Z):
    if KD_X is None: return np.full(np.size(X), 1e9)
    return KD_X.query(np.c_[X, Z])[0]


PRE, POST = CFG.get('pre', 300.0), CFG.get('post', 500.0)
if not ZONE:
    path = extend(path, POST + 80, True)
    path = extend(path, PRE + 80, False)
P0 = np.array([node_xz(n) for n in path])
names0 = [WNAME[(a, b)] for a, b in zip(path, path[1:])]
s0 = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P0, axis=0), axis=1))])
if not ZONE:
    fin_node = nearest_node(*FINISH)
    S_FINISH = float(s0[len(path) - 1 - path[::-1].index(fin_node)])     # last pass over the finish node
if ZONE:                      # start in the middle, on a fairly straight stretch with no junction for 30 m behind the car if there is one; finish at the end
    _at = lambda s_: np.c_[np.interp(s_, s0, P0[:, 0]), np.interp(s_, s0, P0[:, 1])]
    def _straight(s_, a, b):
        """cosine of the turn of the road between the a metres before and the b metres after s_"""
        u, v = _at(s_) - _at(s_ - a), _at(s_ + b) - _at(s_); return (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-9)
    def _cut(end, sg):
        """where the main road stops and an ordinary road carries it on: first straight place from the end, never in a bend"""
        s_ = end + sg * np.arange(10.0, max(12.0, min(70.0, s0[-1] / 5))); c = _straight(s_, 8, 8); return float(s_[np.argmax(c > 0.985) if (c > 0.985).any() else np.argmax(c)])
    Z_A, Z_B = _cut(0.0, 1), _cut(s0[-1], -1); S_FINISH = Z_B - 18
    _sj = np.array([s_ for s_, n in zip(s0, path) if len(G[n]) > 2] + [-1e3]); _cs = np.arange(Z_A + 33, max(S_FINISH - 100, Z_A + 36), 2.0)
    _fr = np.array([np.maximum(np.maximum(s_ - 32 - _sj, _sj - s_ - 6), 0).min() > 4 for s_ in _cs]); _mid = float(s0[path.index(Z_MID)]); _st = _straight(_cs, 32, 25) > 0.8
    _near = np.abs(_cs - _mid) < 300; _fr = _fr & _st if (_fr & _st & _near).any() else _st if (_st & _near).any() else np.ones(len(_cs), bool)
    S_START = float(_cs[_fr][np.argmin(np.abs(_cs[_fr] - _mid))])
elif CFG.get('start'):
    S_START = float(s0[path.index(nearest_node(*CFG['start']))]) + CFG.get('start_offset', 0)
else:
    S_START = S_FINISH - CFG['length']
    if S_START < 60: raise SystemExit('route before the finish is only %.0f m: move the first waypoint further back' % S_FINISH)
STAGE_LEN = S_FINISH - S_START
S_A, S_B = max(S_START - PRE, 2.0), min(S_FINISH + POST, s0[-1] - 5)
if ZONE: S_A, S_B = Z_A, Z_B          # the whole main road; its last metres are a side road, joined to the others like any end of the course
print('route total %.0f  start %.0f  finish %.0f' % (s0[-1], S_START, S_FINISH))

# resample 1 m, smooth, resample 2 m
ss = np.arange(S_A - 60, S_B + 60, 1.0)
ss = ss[(ss >= 0) & (ss <= s0[-1])]
cx = np.interp(ss, s0, P0[:, 0]); cz = np.interp(ss, s0, P0[:, 1])
cx = gaussian_filter1d(cx, 2.5, mode='nearest'); cz = gaussian_filter1d(cz, 2.5, mode='nearest')
R_MIN = 9.0
for it in range(400):
    k = 3
    ax_, az_ = cx[:-2 * k], cz[:-2 * k]; bx_, bz_ = cx[k:-k], cz[k:-k]; ex_, ez_ = cx[2 * k:], cz[2 * k:]
    a_ = np.hypot(bx_ - ax_, bz_ - az_); b_ = np.hypot(ex_ - bx_, ez_ - bz_); c_ = np.hypot(ex_ - ax_, ez_ - az_)
    area = np.abs((bx_ - ax_) * (ez_ - az_) - (bz_ - az_) * (ex_ - ax_)) / 2
    kap = 4 * area / np.maximum(a_ * b_ * c_, 1e-9)
    bad = np.zeros(len(cx), bool); bad[k:-k] = kap > 1.0 / R_MIN
    if not bad.any(): break
    bad = np.convolve(bad, np.ones(9), 'same') > 0; bad[:2] = bad[-2:] = False
    nx_ = cx.copy(); nz_ = cz.copy()
    nx_[1:-1] = 0.5 * cx[1:-1] + 0.25 * (cx[:-2] + cx[2:]); nz_[1:-1] = 0.5 * cz[1:-1] + 0.25 * (cz[:-2] + cz[2:])
    cx = np.where(bad, nx_, cx); cz = np.where(bad, nz_, cz)
print('min-radius smoothing iterations', it)
seg_id = np.clip(np.searchsorted(s0, ss) - 1, 0, len(names0) - 1)
d = np.r_[0, np.cumsum(np.hypot(np.diff(cx), np.diff(cz)))]
STEP = 2.0
sl = np.arange(0, d[-1], STEP)
CX = np.interp(sl, d, cx); CZ = np.interp(sl, d, cz)
SEG = seg_id[np.clip(np.searchsorted(d, sl), 0, len(seg_id) - 1)]
# original route distance for each sample, to locate start/finish
s_orig = np.interp(sl, d, ss)
i0 = int(np.searchsorted(s_orig, S_A)); i1 = int(np.searchsorted(s_orig, S_B))
CX, CZ, SEG, s_orig = CX[i0:i1], CZ[i0:i1], SEG[i0:i1], s_orig[i0:i1]
NS = len(CX)
def fit_circle(pts):
    """least-squares circle (works on a partial arc, unlike the mean of the nodes)"""
    x, z = pts[:, 0], pts[:, 1]
    A = np.c_[x, z, np.ones(len(x))]; bb = -(x * x + z * z)
    D, E, F = np.linalg.lstsq(A, bb, rcond=None)[0]
    c = np.array([-D / 2, -E / 2]); r = float(np.sqrt(max(c @ c - F, 1.0)))
    if not (4 < r < 60): c = pts.mean(0); r = float(np.median(np.linalg.norm(pts - c, axis=1)))
    return c, r


# snap the course onto the rings of the roundabouts it passes through (smoothing cut across them)
def _osm_rings():
    groups = []
    for w in WAYS.values():
        if w['tags'].get('junction') not in ('roundabout', 'circular'): continue
        ns = set(n for n in w['nodes'] if n in NODES)
        hit = [g_ for g_ in groups if g_ & ns]
        for g_ in hit: groups.remove(g_); ns |= g_
        groups.append(ns)
    out = []
    for g_ in groups:
        pts = np.array([node_xz(n) for n in g_])
        if len(pts) >= 4:
            out.append(fit_circle(pts))
    return out
for c_, r_ in _osm_rings():
    d_ = np.hypot(CX - c_[0], CZ - c_[1])
    if d_.min() > r_ + 8: continue
    w_ = np.clip((r_ + 9.0 - d_) / 5.0, 0, 1); w_ = gaussian_filter1d(w_, 2)
    ux, uz = (CX - c_[0]) / np.maximum(d_, 1e-6), (CZ - c_[1]) / np.maximum(d_, 1e-6)
    CX = CX + w_ * (c_[0] + ux * r_ - CX); CZ = CZ + w_ * (c_[1] + uz * r_ - CZ)
    print('course snapped onto a roundabout ring (r = %.1f m)' % r_)
S = np.r_[0, np.cumsum(np.hypot(np.diff(CX), np.diff(CZ)))]
I_FINISH = int(np.argmin(np.abs(s_orig - S_FINISH))); I_START = int(np.argmin(np.abs(s_orig - S_START)))
STAGE_LEN = float(S[I_FINISH] - S[I_START])
print('samples', NS, 'stage length on mesh %.1f m' % (S[I_FINISH] - S[I_START]))
ZONE_KM = sum(np.linalg.norm(np.diff(q_, axis=0), axis=1).sum() for _, q_ in ZONE_LINES) / 1000
if ZONE: print('zone: %.0f x %.0f m, %.1f km of roads, main road %.1f km' % (ZONE[1] - ZONE[0], ZONE[3] - ZONE[2], ZONE_KM, S[-1] / 1000))

# tangent / left vectors (AC: car +X is left when facing +Z ; left = up x forward)
T = np.c_[np.gradient(CX), np.gradient(CZ)]; T /= np.linalg.norm(T, axis=1, keepdims=True)
LEFT = np.c_[T[:, 1], -T[:, 0]] * -1     # up(0,1,0) x fwd(tx,0,tz) = (tz, 0, -tx)
LEFT = np.c_[T[:, 1], -T[:, 0]]
# curvature (signed, + = turning right: z points south)
dT = np.gradient(np.unwrap(np.arctan2(T[:, 1], T[:, 0])))     # unwrap: heading crossing +-180 deg gave fake 1.8 m radii
KAPPA = gaussian_filter1d(dT / STEP, 2)

# widths by road
HWY = {s_: WAYS[names0[s_][2]]['tags'].get('highway', '') for s_ in set(SEG)}
_dirt = np.array([is_unpaved(WAYS[names0[s_][2]]['tags']) for s_ in SEG])
if _dirt.any():   # the stage itself is always built as asphalt: say where OSM has it unpaved
    _r = np.split(np.where(_dirt)[0], np.where(np.diff(np.where(_dirt)[0]) > 1)[0] + 1)
    print('WARNING: OSM marks %.0f m of the course as unpaved (built as asphalt): %s' % (_dirt.sum() * STEP, ', '.join(
        '%s km %.2f-%.2f' % (names0[SEG[r[0]]][0] or 'unnamed', r[0] * STEP / 1000, r[-1] * STEP / 1000) for r in _r)))
def _building_clearance():
    """distance from every course sample to the nearest building wall"""
    pts = []
    for w in WAYS.values():
        if 'building' not in w['tags']: continue
        ns = [n for n in w['nodes'] if n in NODES]
        if len(ns) < 4: continue
        p = np.array([node_xz(n) for n in ns])
        for a_, b_ in zip(p[:-1], p[1:]): pts.append(a_ + (b_ - a_) * np.linspace(0, 1, max(2, int(np.linalg.norm(b_ - a_))), endpoint=False)[:, None])
    if not pts: return np.full(NS, np.inf)
    return cKDTree(np.concatenate(pts)).query(np.c_[CX, CZ], distance_upper_bound=30.0)[0]


def house_walls():
    """KD-tree of a point every 40 cm along the outline of every house near the roads that are built"""
    pts = []
    for w in WAYS.values():
        ns = [n for n in w['nodes'] if n in NODES]
        if w['tags'].get('building', 'no') == 'no' or len(ns) < 4: continue
        p = np.array([node_xz(n) for n in ns])
        if near_dist(p[:1, 0], p[:1, 1])[0] > 500: continue
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; s_ = np.arange(0, L[-1], 0.4); pts.append(np.c_[np.interp(s_, L, p[:, 0]), np.interp(s_, L, p[:, 1])])
    return cKDTree(np.concatenate(pts)) if pts else None


COURSE_TAGS = [WAYS[names0[s_][2]]['tags'] for s_ in SEG]
_bw = [road_profile.base_width(WAYS[names0[s_][2]]['tags'], names0[s_][0], names0[s_][1], CFG.get('widths')) for s_ in SEG]
CLEAR = _building_clearance()
W = road_profile.adapt_width([b_[0] for b_ in _bw], [b_[1] for b_ in _bw], KAPPA, CLEAR, STEP)
print('road width %.1f-%.1f m (median %.1f), known for %.0f%% of the course, estimated for the rest' % (
    W.min(), W.max(), np.median(W), 100 * np.mean([b_[1] for b_ in _bw])))
HW = W / 2
# stacked switchbacks: another leg of the course closer than two carriageways + verges. Per side, the distance to the
# nearest other leg; the carriageway is narrowed to fit (min 4.8 m) and the verges stop half way (the ground between
# the two legs becomes a retaining wall instead of one leg's slope lying on the other leg)
GAP = np.full((NS, 2), np.inf)              # [:, 0] left, [:, 1] right
_gd, _gi = cKDTree(np.c_[CX, CZ]).query(np.c_[CX, CZ], k=min(120, NS))
for _k in range(_gd.shape[1]):
    _j = _gi[:, _k]; _far = np.abs(_j - np.arange(NS)) > 15
    _sd = (CX[_j] - CX) * LEFT[:, 0] + (CZ[_j] - CZ) * LEFT[:, 1]
    for _c, _m in ((0, _sd >= 0), (1, _sd < 0)):
        _sel = _far & _m; GAP[_sel, _c] = np.minimum(GAP[_sel, _c], _gd[_sel, _k])
_cap = np.maximum(2.4, (GAP.min(1) - 0.8) / 2)
if (_cap < HW).any():
    HW = np.minimum(HW, np.minimum(gaussian_filter1d(np.minimum(HW, _cap), 3, mode='nearest'), _cap + 0.15))
    W = HW * 2
    print('stacked switchbacks: carriageway narrowed on %d samples (min %.1f m), verges cut half way' % ((_cap < HW + 0.3).sum(), W.min()))
LINES = road_profile.layout(W, COURSE_TAGS, KAPPA, STEP)       # painted lines of every sample, built in build_road_lines()

# elevation profile
H_raw = dem_h(CX, CZ)
# bridges / tunnels from OSM: the DTM is the valley floor / the hill above -> interpolate between their ends
BRIDGE = np.array([WAYS[names0[s_][2]]['tags'].get('bridge', 'no') not in ('no', '') or
                   WAYS[names0[s_][2]]['tags'].get('tunnel', 'no') not in ('no', '') for s_ in SEG])
H_src = H_raw.copy()
if BRIDGE.any():
    idx = np.arange(NS); ok = ~BRIDGE
    H_src[BRIDGE] = np.interp(idx[BRIDGE], idx[ok], H_raw[ok])
    ring_ = np.zeros(NS, bool)
    for c_, r_ in _osm_rings(): ring_ |= np.hypot(CX - c_[0], CZ - c_[1]) < r_ + 5
    deck_ = np.array([WAYS[names0[s_][2]]['tags'].get('bridge', 'no') not in ('no', '') for s_ in SEG])
    for r_ in np.split(np.where(deck_)[0], np.where(np.diff(np.where(deck_)[0]) > 1)[0] + 1):
        if not len(r_): continue
        a_, b_ = r_[0], r_[-1]          # the mapped deck is often shorter than the dip of the DTM: up to 30 m more on each side, never on a ring
        while a_ > 0 and S[r_[0]] - S[a_ - 1] <= 30 and not ring_[a_ - 1]: a_ -= 1
        while b_ < NS - 1 and S[b_ + 1] - S[r_[-1]] <= 30 and not ring_[b_ + 1]: b_ += 1
        hull = []                       # taut string over the ground from one side to the other
        for i_ in range(a_, b_ + 1):
            while len(hull) > 1 and (H_src[hull[-1]] - H_src[hull[-2]]) * (S[i_] - S[hull[-2]]) <= (H_src[i_] - H_src[hull[-2]]) * (S[hull[-1]] - S[hull[-2]]): hull.pop()
            hull.append(i_)
        k_ = np.arange(a_, b_ + 1); H_src[k_] = np.minimum(np.interp(S[k_], S[hull], H_src[hull]), H_src[k_] + 5.0)
    print('bridges/tunnels: %d samples interpolated' % BRIDGE.sum())
BRIDGE_D = np.convolve(BRIDGE.astype(float), np.ones(5), 'same') > 0      # deck + abutments
from scipy.ndimage import median_filter
H0 = median_filter(H_src, size=7, mode='nearest')          # kill 1-2 cell DTM spikes (walls, banks)
H0 = gaussian_filter1d(H0, 12, mode='nearest')             # ~24 m
MAX_GRADE = CFG.get('max_grade', 0.17)
ds = np.maximum(np.diff(S), 0.1)
def _limit(h, ds_):
    h = h.copy()
    for i_ in range(1, len(h)):
        h[i_] = min(max(h[i_], h[i_ - 1] - MAX_GRADE * ds_[i_ - 1]), h[i_ - 1] + MAX_GRADE * ds_[i_ - 1])
    return h
Hf = _limit(H0, ds); Hb = _limit(H0[::-1], ds[::-1])[::-1]
H = gaussian_filter1d((Hf + Hb) / 2, 3, mode='nearest')   # Lipschitz bound is preserved by averaging + smoothing


def fit_crossings():
    """heights where the course meets a road without a junction. The 10 m DTM does not know the bridges, so a road and the one it flies
    over came out at nearly the same height: the bridge is raised (long, gentle ramps) until 5 m are free below it. Where the course
    passes twice over the same junction both passages get the same height and are level there"""
    way = lambda i: WAYS[names0[SEG[i]][2]]['tags']
    P = np.c_[CX, CZ]; up = np.zeros(NS); lv = []; n = 0
    def ramp(i, flat, long):
        x = np.clip((np.abs(S - S[i]) - flat) / max(long, 1.0), 0, 1); return 0.5 + 0.5 * np.cos(np.pi * x)
    def raise_(i, low, room):
        """course sample i passes over something at height low"""
        nonlocal n
        D = low + road_network.CLEAR + 0.2 - H[i]; BRIDGE[max(i - 4, 0):i + 6] = True; n += 1
        if D > 0: up[:] = np.maximum(up, D * ramp(i, 8.0, min(max(D * 1.57 / 0.07, 25.0), room)))
    for i, j, p in crossings(P):
        a, b = max((way(k) for k in range(max(i - 2, 0), min(i + 4, NS - 1))), key=lay), max((way(k) for k in range(max(j - 2, 0), min(j + 4, NS - 1))), key=lay)
        la, lb = lay(a), lay(b); la, lb = (min(lay(way(i)), 0), lb) if lb > 0 and la <= 0 else (la, min(lay(way(j)), 0)) if la > 0 and lb <= 0 else (la, lb)
        if la == lb: lv.append((i, j)); continue
        u, d = (i, j) if la > lb else (j, i); raise_(u, H[d], 0.45 * abs(S[i] - S[j]))
    own = {names0[k][2] for k in SEG}; deck = BRIDGE & np.array([yes(way(i), 'bridge') for i in range(NS)])
    if deck.any():
        for w_, w in WAYS.items():
            if w_ in own or w['tags'].get('highway') not in ROADT or yes(w['tags'], 'tunnel') and not yes(w['tags'], 'bridge') and lay(w['tags']) < -1: continue
            q = np.array([node_xz(m) for m in w['nodes'] if m in NODES])
            if len(q) < 2 or (q.max(0) < P[deck].min(0) - 5).any() or (q.min(0) > P[deck].max(0) + 5).any(): continue
            for i, j, p in crossings(P, q):
                if not deck[max(i - 3, 0):i + 5].any() or lay(w['tags']) >= max(lay(way(k)) for k in range(max(i - 3, 0), min(i + 5, NS))): continue
                L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; s_ = L[j] + np.linalg.norm(p - q[j]) + np.arange(-16, 17, 4.0); s_ = s_[(s_ >= 0) & (s_ <= L[-1])]
                raise_(i, float(np.mean(dem_h(np.interp(s_, L, q[:, 0]), np.interp(s_, L, q[:, 1])))), 200.0)
    H[:] = H + up
    for i, j in lv:
        h = (H[i] + H[j]) / 2
        for k in (i, j): w = ramp(k, HW.max() + 3, 45.0); H[:] = H * (1 - w) + h * w
    if n or lv: print('course over other roads: %d crossings, raised by up to %.1f m; passed twice on the same level: %d; max grade now %.1f%%' % (n, up.max(), len(lv), np.abs(np.diff(H) / ds).max() * 100))


fit_crossings(); BRIDGE_D = np.convolve(BRIDGE.astype(float), np.ones(5), 'same') > 0
print('profile: max grade %.1f%% (limit %.0f%%), max deviation from DTM %.1f m' % (
    np.abs(np.diff(H) / ds).max() * 100, MAX_GRADE * 100, np.abs(H - H_src).max()))
print('elevation start %.0f  max %.0f  min %.0f  finish %.0f' % (H[I_START], H[I_START:I_FINISH].max(), H[I_START:I_FINISH].min(), H[I_FINISH]))

VERGE = 0.9
# offsets clamped on inner side of tight bends
def side_offset(o, side):
    """o >= 0 nominal offset, side +1 left / -1 right -> array of usable offsets"""
    inner = (np.sign(KAPPA) == -side) & (np.abs(KAPPA) > 1e-4)
    lim = np.where(inner, 0.85 / np.maximum(np.abs(KAPPA), 1e-6), 1e9)
    out = np.minimum(o, lim)
    if np.shape(out) == (NS,):      # another leg of the course on this side: stop half way (never on the carriageway)
        half = GAP[:, 0 if side > 0 else 1] / 2 - 0.15
        out = np.where(out > HW, np.maximum(np.minimum(out, half), np.minimum(out, HW + 0.05)), out)
    return out


def unfold(E, Tg):
    """remove folds of an offset edge on the inside of tight bends: points that move backwards w.r.t. the
    road direction are collapsed onto one apex point (no overlapping / inverted triangles)."""
    E = E.copy(); XZ_ = [0, 2]
    for _ in range(300):
        d = E[1:, XZ_] - E[:-1, XZ_]; step = np.einsum('ij,ij->i', d, Tg[:-1]); same = np.abs(d).max(1) < 1e-9
        idx = np.where((step < 0.08) & ~same)[0]            # (points already together are fine: they must not pull in their neighbours)
        if not len(idx): break
        for r in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            a_, b_ = r[0], r[-1] + 1
            while a_ > 0 and same[a_ - 1]: a_ -= 1
            while b_ < len(E) - 1 and same[b_]: b_ += 1
            E[a_:b_ + 1] = E[a_:b_ + 1].mean(0)
    return E


def unfold_free(E):
    """unfold, one stretch between two roundabouts at a time: a fold inside a ring (not built) never drags the road outside"""
    free = np.where(~COVERED)[0]; E = E.copy()
    for r in np.split(free, np.where(np.diff(free) > 1)[0] + 1):
        if len(r) > 2: E[r] = unfold(E[r], T[r])
    return E


def pos(i, o, dy=0.0):
    return np.c_[CX[i] + LEFT[i, 0] * o, H[i] + dy, CZ[i] + LEFT[i, 1] * o]


CROWN = 0.02
def road_y(o, hw): return -CROWN * np.minimum(np.abs(o), hw)


# dense centreline for distance queries
_dc = np.arange(0, S[-1], 0.5)
DCX = np.interp(_dc, S, CX); DCZ = np.interp(_dc, S, CZ)
DIDX = np.clip(np.searchsorted(S, _dc), 0, NS - 1)
KD = cKDTree(np.c_[DCX, DCZ])


# hairpins: on the inside the cross-sections come together, each at its own height (a stair on a steep bend). There the
# height of a point is the average of what the cross-sections around it expect, weighted with the distance: continuous
_tb = np.clip((np.abs(KAPPA) * HW - 0.22) / 0.2, 0, 1); TIGHT = np.clip(gaussian_filter1d(_tb, 3, mode='nearest') * 1.6, 0, 1)
_GR = np.gradient(H, S)


def course_y(X, Z, i, o):
    """height of the asphalt of the course at the points X, Z of the cross-sections i, offset o from the centre"""
    X, Z, i, o = (np.atleast_1d(a) for a in (X, Z, i, o)); y = H[i] + road_y(o, HW[i]); k = np.where(TIGHT[i] > 0)[0]
    if len(k):
        j = np.clip(i[k][:, None] + np.arange(-12, 13), 0, NS - 1); dx, dz = X[k][:, None] - CX[j], Z[k][:, None] - CZ[j]; u = (dx * dx + dz * dz) / HW[j] ** 2
        w = np.exp(-2.5 * (u - u.min(1)[:, None])); e = H[j] + _GR[j] * np.clip(dx * T[j, 0] + dz * T[j, 1], -4, 4)
        t = TIGHT[i][k]; y[k] = y[k] * (1 - t) + ((w * e).sum(1) / w.sum(1) + road_y(o[k], HW[i][k])) * t
    return y


def road_dist(X, Z):
    q = np.c_[X, Z]; dd, k = KD.query(q, workers=4 if len(q) > 4000 else 1); return dd, DIDX[k]


def corridor_h(X, Z, hd):
    """ground near the course: the DTM pulled to the road edges over 32 m. Where two legs of the course are close
    (switchbacks) both pull, weighted: the ground between them is continuous (the nearest leg alone jumped at the
    half-way line). Returns (height, distance and index of the nearest course sample)."""
    X = np.atleast_1d(np.asarray(X, float)); Z = np.atleast_1d(np.asarray(Z, float))
    kq = min(48, len(DIDX))
    dk, kk = KD.query(np.c_[X, Z], k=kq); ik = DIDX[kk]
    d1, i1 = dk[:, 0], ik[:, 0]
    other = np.abs(ik - i1[:, None]) > 15
    has2 = other.any(1); j2 = np.argmax(other, 1)
    d2 = np.where(has2, dk[np.arange(len(X)), j2], np.inf); i2 = np.where(has2, ik[np.arange(len(X)), j2], i1)
    def pull(d_, i_):
        t = np.clip((d_ - (HW[i_] + VERGE)) / 32.0, 0, 1); t = t * t * (3 - 2 * t)
        t = np.where(BRIDGE_D[i_] | ~np.isfinite(d_), 1.0, t)
        return 1 - t, H[i_] + road_y(HW[i_], HW[i_]) - 0.10
    w1, e1 = pull(d1, i1); w2, e2 = pull(d2, i2)
    h = hd + (w1 * (e1 - hd) + w2 * (e2 - hd)) / np.maximum(w1 + w2, 1.0)
    return h, d1, i1


def near_dist(X, Z):
    """distance to the course or to any extra road (where scenery is detailed)"""
    return np.minimum(road_dist(X, Z)[0], extra_dist(X, Z))


def scene_bbox(pad):
    xs = np.r_[CX, EXTRA_PTS[:, 0]]; zs = np.r_[CZ, EXTRA_PTS[:, 1]]
    return xs.min() - pad, xs.max() + pad, zs.min() - pad, zs.max() + pad


# pads: flat areas next to the road (Forcella Mostaccin car park in gravel + asphalt widening at the junction)
PADS = []
_pj = None
if isinstance(CFG.get('pads'), str):
    for _d in (os.path.join(ROOT, 'stages'), DATA):
        if os.path.exists(os.path.join(_d, CFG['pads'])): _pj = os.path.join(_d, CFG['pads']); break
if _pj and os.path.exists(_pj):
    for kind, ll in json.load(open(_pj)).items():
        poly = np.array([to_xz(la, lo) for la, lo in ll], float)
        PADS.append((kind, poly))


# roundabouts near the course (OSM junction=roundabout, possibly split in several ways)
ROUNDABOUTS = []
def _find_roundabouts():
    rb_ways = [w for w in WAYS.values() if w['tags'].get('junction') in ('roundabout', 'circular')]
    groups = []
    for w in rb_ways:
        ns = set(n for n in w['nodes'] if n in NODES)
        hit = [g_ for g_ in groups if g_ & ns]
        for g_ in hit: groups.remove(g_); ns |= g_
        groups.append(ns)
    for g_ in groups:
        pts = np.array([node_xz(n) for n in g_])
        if len(pts) < 4: continue
        c, r = fit_circle(pts)
        dd, ii = road_dist([c[0]], [c[1]])
        if dd[0] > r + 40: continue
        ROUNDABOUTS.append({'c': c, 'r': r, 'nodes': g_, 'h': float(H[ii[0]] + road_y(HW[ii[0]], HW[ii[0]]) - 0.02),
                            'bridge': any(WAYS[w_]['tags'].get('bridge') not in (None, 'no') for w_ in [k_ for k_, w2 in WAYS.items() if w2['tags'].get('junction') in ('roundabout', 'circular') and set(w2['nodes']) & g_])})
    print('roundabouts near the course', len(ROUNDABOUTS), [(round(float(r_['c'][0])), round(float(r_['c'][1])), round(r_['r'], 1)) for r_ in ROUNDABOUTS])
_find_roundabouts()
# each ring is a single (possibly tilted) plane fitted to the course heights around it; the course blends into it
for _rb in ROUNDABOUTS:
    _d = np.hypot(CX - _rb['c'][0], CZ - _rb['c'][1]); _m = _d < _rb['r'] + 12
    if _m.sum() >= 3:
        A_ = np.c_[CX[_m] - _rb['c'][0], CZ[_m] - _rb['c'][1], np.ones(_m.sum())]
        coef = np.linalg.lstsq(A_, H[_m], rcond=None)[0]
        g_ = np.hypot(coef[0], coef[1])
        if g_ > 0.04: coef[:2] *= 0.04 / g_          # roundabouts are almost flat: max 4 % tilt
    else:
        coef = np.array([0.0, 0.0, _rb['h']])
    _rb['plane'] = coef
    plane_h = coef[0] * (CX - _rb['c'][0]) + coef[1] * (CZ - _rb['c'][1]) + coef[2]
    _w = np.clip((_rb['r'] + 34 - _d) / 30.0, 0, 1); _w = _w * _w * (3 - 2 * _w)     # 30 m vertical transition into the ring
    H = H * (1 - _w) + plane_h * _w


def ring_zone(margin=3.5):
    m = np.zeros(NS, bool)
    for rb in ROUNDABOUTS: m |= np.hypot(CX - rb['c'][0], CZ - rb['c'][1]) < rb['r'] + margin
    return m


def roundabout_h(X, Z):
    """(mask, height) for points belonging to a roundabout area"""
    X = np.atleast_1d(X); Z = np.atleast_1d(Z); m = np.zeros(len(X), bool); h = np.zeros(len(X))
    for rb in ROUNDABOUTS:
        pk = rb.get('pkg')
        if pk is not None:          # roundabout package: asphalt (+0.5 m) and its height field
            s_, inb = _pkg_sample(pk, 'sdf', X, Z); sel = inb & (s_ < 0.5)
            if sel.any(): m |= sel; h[sel] = _pkg_sample(pk, 'h', X[sel], Z[sel])[0]
            continue
        d = np.hypot(X - rb['c'][0], Z - rb['c'][1]); sel = d < rb['r'] + 5.5
        if sel.any():
            cf = rb.get('plane')
            m |= sel
            if cf is None:
                dd_, ii_ = road_dist(X[sel], Z[sel]); h[sel] = H[ii_] + road_y(HW[ii_], HW[ii_]) - 0.02
            else:
                h[sel] = cf[0] * (X[sel] - rb['c'][0]) + cf[1] * (Z[sel] - rb['c'][1]) + cf[2] - 0.04
    return m, h


def pad_height(X, Z):
    dd, ii = road_dist(np.atleast_1d(X), np.atleast_1d(Z))
    return H[ii] + road_y(HW[ii], HW[ii]) - 0.03


def in_pads(X, Z, buf=0.0):
    from matplotlib.path import Path as MPath
    m = np.zeros(len(np.atleast_1d(X)), bool)
    for kind, poly in PADS:
        m |= MPath(poly).contains_points(np.c_[X, Z], radius=buf * 2) | MPath(poly[::-1]).contains_points(np.c_[X, Z], radius=-buf * 2)
    return m


# ============================================================== textures
def fft_noise(size, beta, seed):
    r = np.random.default_rng(seed)
    f = np.fft.fftfreq(size)
    fx, fy = np.meshgrid(f, f); fr = np.sqrt(fx ** 2 + fy ** 2); fr[0, 0] = 1
    spec = (r.normal(size=(size, size)) + 1j * r.normal(size=(size, size))) / fr ** beta
    spec[0, 0] = 0
    n = np.real(np.fft.ifft2(spec)); n = (n - n.mean()) / (n.std() + 1e-9)
    return n


def colorize(n, c0, c1):
    t = np.clip(n * 0.5 + 0.5, 0, 1)[..., None]
    return (np.array(c0) * (1 - t) + np.array(c1) * t)


def cached(fn):
    """a texture that is the same for every stage is computed once and kept in data/cache (made again when these files change)"""
    import hashlib, functools
    @functools.wraps(fn)
    def f(*a, **k):
        try:
            if not _TEXV:
                h = hashlib.md5()
                for m in (os.path.abspath(__file__), textures.__file__, dds.__file__, TREE_ATLAS + ATLAS_EXT):
                    with open(m, 'rb') as q: h.update(q.read())
                h.update(str(sorted(s_ for s_ in textures.ASSETS if PHOTO and textures.load(s_) is not None)).encode()); d = os.path.join(ROOT, 'data', 'cache'); os.makedirs(d, exist_ok=True); _TEXV.append((d, h.hexdigest()[:8]))
                for q in os.listdir(d):
                    if q.startswith('tex_') and not q.startswith('tex_' + _TEXV[0][1]): os.remove(os.path.join(d, q))
            nm = [x.__name__ if callable(x) else x for x in list(a) + sorted(k.items())]; p = os.path.join(_TEXV[0][0], 'tex_%s_%s_%s.dds' % (_TEXV[0][1], fn.__name__, hashlib.md5(repr(nm).encode()).hexdigest()[:12]))
            if os.path.exists(p):
                with open(p, 'rb') as q: return q.read()
        except OSError: return fn(*a, **k)
        out = fn(*a, **k)
        try:
            with open('%s.%d' % (p, os.getpid()), 'wb') as q: q.write(out)
            os.replace('%s.%d' % (p, os.getpid()), p)
        except OSError: pass
        return out
    return f


_TEXV = []


@cached
def tex_trees(): return dds.encode(np.asarray(Image.open(TREE_ATLAS + ATLAS_EXT).convert('RGBA')), alpha_coverage=0.2)


@cached
def tex_asphalt(lines='edge'):
    dt = textures.detail('asphalt', (1024, 2048), (2, 4), 0.9) if PHOTO else None
    Wd, Hd = (1024, 2048) if dt is not None else (512, 1024)          # u across road, v along 12 m
    k_ = Wd / 512
    n1 = fft_noise(Hd, 1.2, 1)[:Hd, :Wd]; n2 = fft_noise(Hd, 0.3, 2)[:Hd, :Wd]
    base = 78 + n1 * 7 + n2 * 9
    # aggregate speckles
    if dt is None:
        sp = np.random.default_rng(3).random((Hd, Wd)); base += (sp > 0.985) * 35 - (sp < 0.01) * 25
    # wheel-track polishing (darker in the two lanes)
    u = np.linspace(0, 1, Wd)[None, :]
    polish = np.exp(-((u - 0.27) / 0.07) ** 2) + np.exp(-((u - 0.73) / 0.07) ** 2)
    base = base - polish * 6
    img = np.repeat(base[..., None], 3, 2) * np.array([1.0, 1.0, 1.03])
    if dt is not None: img = img * dt
    line_c = np.array([215, 215, 205])
    e0, e1 = 0.012, 0.035   # edge line in u
    for a, b in ((e0, e1), (1 - e1, 1 - e0)) if lines != 'none' else ():
        m = (u >= a) & (u <= b)
        mm_ = np.repeat(m, Hd, 0)
        wear = (fft_noise(Hd, 0.8, 7)[:Hd, :Wd] > -0.9)
        img[mm_ & wear] = line_c * (0.9 + 0.1 * np.random.default_rng(9).random(((mm_ & wear).sum(), 1)))
    if lines == 'centre':
        v = np.linspace(0, 12, Hd)[:, None]
        m = (np.abs(u - 0.5) < 0.011) & (v < 4.5)
        wear = (fft_noise(Hd, 0.8, 8)[:Hd, :Wd] > -1.0)
        img[m & wear] = line_c
    img = np.clip(img, 0, 255).astype(np.uint8)
    return dds.encode(img)


PHOTO = CFG.get('photo_textures', True)      # CC0 photo detail from ambientCG (tools/textures.py), procedural if offline


@cached
def tex_tileable(c0, c1, beta=1.0, seed=0, size=1024, extra=None, photo=None, tint=None):
    """procedural colour field; photo=(slot, (reps_u, reps_v), strength) multiplies in the detail of a photo texture"""
    n = fft_noise(size, min(beta, 0.85), seed) * 0.55 + fft_noise(size, 0.4, seed + 1) * 0.45
    img = colorize(n, c0, c1)
    if extra is not None and not (photo and PHOTO and textures.load(photo[0]) is not None): img = extra(img, size)
    if photo and PHOTO:
        dt = textures.detail(photo[0], (size, size), photo[1], photo[2])
        if dt is not None: img = img * dt
    if tint: img = img * np.array(tint)
    return dds.encode(np.clip(img, 0, 255).astype(np.uint8))


@cached
def normal_dds(slot, size, reps, strength): return dds.encode(textures.normal(slot, (size, size) if np.isscalar(size) else size, reps, strength))


def tex_normal(slot, size, reps, strength=1.0):
    """normal-map texture name for a photo slot (registered in TEX), or None -> plain ksPerPixel"""
    if not PHOTO: return None
    name = '%s_nm_%d_%dx%d.dds' % (slot, size, reps[0], reps[1])
    if name not in TEX:
        if textures.load(slot, 'normal') is None: return None
        TEX[name] = normal_dds(slot, size, reps, strength)
    return name


def grass_extra(img, size):
    n = fft_noise(size, 0.2, 77)
    img = img * (1 + 0.10 * n[..., None])
    blades = np.random.default_rng(4).random((size, size))
    img[blades > 0.97] *= 1.18
    return img


def forest_extra(img, size):
    n = fft_noise(size, 1.6, 88)
    leaf = np.array([95, 70, 40])
    t = np.clip(n * 0.6, 0, 1)[..., None]
    return img * (1 - t) + leaf * t


def gravel_extra(img, size):
    sp = np.random.default_rng(6).random((size, size))
    img[sp > 0.93] *= 1.25; img[sp < 0.05] *= 0.7
    return img


def _crown(d, r, cx, top, bot, half_w, base_rgb, n_clumps, leaf, airy=0.0, narrow=False):
    """paint a shaded crown made of leaf clumps; light from upper right"""
    clumps = []
    for _ in range(n_clumps):
        for _try in range(20):
            y = r.uniform(top, bot); t_ = (y - top) / max(bot - top, 1)
            w = half_w * (math.sin(min(max(t_, 0.02), 1) * math.pi) ** (0.55 if not narrow else 0.9))
            x = cx + r.uniform(-1, 1) * w
            if abs(x - cx) <= w: break
        clumps.append((x, y, t_))
    clumps.sort(key=lambda c: -((c[0] - cx) * -0.3 + (c[1] - top) * 1.0))   # back/lower first
    for x, y, t_ in clumps:
        rad = r.uniform(18, 34) * (0.7 if narrow else 1.0)
        light = 0.62 + 0.45 * (1 - t_) + 0.30 * (x - cx) / max(half_w, 1) + r.normal() * 0.05
        for _ in range(int(rad * 1.6 * (1 - airy * 0.5))):
            ang = r.uniform(0, 2 * math.pi); rr = rad * math.sqrt(r.uniform(0, 1))
            lx = x + math.cos(ang) * rr; ly = y + math.sin(ang) * rr * 0.8
            local = light * (0.78 + 0.35 * (math.sin(ang) * -0.5 + 0.5) * (rr / rad)) * r.uniform(0.85, 1.12)
            c = tuple(int(np.clip(v * local, 0, 255)) for v in base_rgb) + (255,)
            sz = r.uniform(leaf * 0.6, leaf * 1.3)
            d.ellipse([lx - sz, ly - sz * 0.7, lx + sz, ly + sz * 0.7], fill=c)


def _trunk(d, r, cx, y_top, y_bot, w, rgb, branches=4, spread=120):
    d.polygon([(cx - w, y_bot), (cx + w, y_bot), (cx + w * 0.45, y_top), (cx - w * 0.45, y_top)], fill=rgb + (255,))
    for _ in range(branches):
        y0 = r.uniform(y_top, (y_top + y_bot) / 2 + 40); a = r.uniform(-1.0, 1.0); L_ = r.uniform(spread * 0.5, spread)
        d.line([(cx, y0), (cx + math.sin(a) * L_, y0 - math.cos(a) * L_ * 0.9)], fill=rgb + (255,), width=int(max(2, w * 0.5)))


def tex_tree_atlas():
    """4 slots of 512x1024: oak/chestnut, robinia/hornbeam (light, airy), poplar, cypress. RGBA."""
    W_, H_ = 2048, 1024
    im = Image.new('RGBA', (W_, H_), (0, 0, 0, 0))
    r = np.random.default_rng(11)
    bark = (74, 62, 50)
    specs = [  # top, bottom, half width, colour, clumps, leaf size, airy, trunk top
        dict(top=60, bot=720, hw=235, rgb=(52, 76, 32), n=230, leaf=8, airy=0.0, ttop=560, narrow=False),
        dict(top=90, bot=700, hw=215, rgb=(78, 102, 42), n=170, leaf=7, airy=0.6, ttop=520, narrow=False),
        dict(top=20, bot=840, hw=105, rgb=(66, 92, 38), n=200, leaf=7, airy=0.3, ttop=760, narrow=True),
        dict(top=30, bot=960, hw=92, rgb=(32, 54, 28), n=280, leaf=7, airy=0.0, ttop=930, narrow=True),
    ]
    for slot, sp in enumerate(specs):
        layer = Image.new('RGBA', (512, 1024), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
        _trunk(d, r, 256, sp['ttop'] - 120, 1024, 13 if slot < 2 else 9, bark, branches=5 if slot < 2 else 2, spread=150 if slot < 2 else 50)
        _crown(d, r, 256, sp['top'], sp['bot'], sp['hw'], sp['rgb'], sp['n'], sp['leaf'], sp['airy'], sp['narrow'])
        im.paste(layer, (slot * 512, 0), layer)
    a = np.asarray(im).copy()
    a[..., :3] = np.clip(a[..., :3].astype(np.float32) * np.array([1.40, 1.38, 1.25]), 0, 255).astype(np.uint8)
    rgb = Image.fromarray(a[..., :3]).filter(ImageFilter.MaxFilter(5))
    m = a[..., 3] < 10; a[m, :3] = np.asarray(rgb)[m]
    return dds.encode(a, alpha_coverage=0.2)


@cached
def tex_vine():
    """1024 x 512 = 6 m of row x 2.1 m height (v=0 top). Post at u=0, vines every ~0.9 m."""
    W_, H_ = 1024, 512
    im = Image.new('RGBA', (W_, H_), (0, 0, 0, 0)); d = ImageDraw.Draw(im); r = np.random.default_rng(12)
    ypx = lambda m: H_ - m / 2.1 * H_
    # wires
    for hgt in (0.85, 1.25, 1.65):
        d.line([(0, ypx(hgt)), (W_, ypx(hgt))], fill=(150, 150, 145, 255), width=2)
    # trunks (twisted)
    for k in range(7):
        x = 60 + k * 140 + r.uniform(-15, 15); pts = []
        for t in np.linspace(0, 0.85, 12):
            pts.append((x + math.sin(t * 9 + k) * 6, ypx(t)))
        d.line(pts, fill=(88, 66, 46, 255), width=9)
        d.line([(x, ypx(0.82)), (x - 70, ypx(0.86))], fill=(88, 66, 46, 255), width=5)
        d.line([(x, ypx(0.82)), (x + 70, ypx(0.86))], fill=(88, 66, 46, 255), width=5)
    # canopy: leaf clusters, lighter on top, with gaps
    for _ in range(5200):
        x = r.uniform(0, W_); hgt = r.triangular(0.8, 1.55, 2.05)
        y = ypx(hgt) + r.normal() * 4
        top = (hgt - 0.8) / 1.25
        if r.random() < 0.08: continue
        g = r.uniform(0.75, 1.15) * (0.75 + 0.45 * top)
        c = (int(np.clip(68 * g, 0, 255)), int(np.clip(118 * g, 0, 255)), int(np.clip(42 * g, 0, 255)), 255)
        sz = r.uniform(5, 11)
        d.ellipse([x - sz, y - sz * 0.75, x + sz, y + sz * 0.75], fill=c)
    # concrete post at the start of the module
    d.rectangle([2, ypx(2.05), 16, H_], fill=(175, 172, 165, 255)); d.line([(16, ypx(2.05)), (16, H_)], fill=(120, 118, 112, 255), width=3)
    a = np.asarray(im).copy()
    rgb = Image.fromarray(a[..., :3]).filter(ImageFilter.MaxFilter(5)); m = a[..., 3] < 10; a[m, :3] = np.asarray(rgb)[m]
    return dds.encode(a, alpha_coverage=0.3)


@cached
def tex_rock():
    S_ = 1024
    n1 = fft_noise(S_, 1.3, 71); n2 = fft_noise(S_, 0.5, 72)
    y = np.arange(S_)[:, None] / S_
    strata = np.sin(y * 2 * math.pi * 9 + n1 * 1.2) * 0.5 + np.sin(y * 2 * math.pi * 23 + n1 * 2) * 0.25
    base = 0.55 + 0.16 * n1 + 0.10 * strata + 0.08 * n2
    img = np.stack([base * 190, base * 178, base * 155], -1)
    cr = fft_noise(S_, 1.0, 73)
    cracks = np.abs(cr) < 0.05
    img[cracks] *= 0.55
    moss = np.clip(fft_noise(S_, 1.4, 74) - 0.9, 0, 1)[..., None]
    img = img * (1 - moss * 0.6) + np.array([70, 92, 45]) * moss * 0.6
    dt = textures.detail('rock', (S_, S_), (2, 2), 0.6) if PHOTO else None
    if dt is not None: img = img * dt
    return dds.encode(np.clip(img, 0, 255).astype(np.uint8))


@cached
def tex_wall(seed, col):
    size = 512
    n = fft_noise(size, 1.0, seed)
    img = colorize(n * 0.4, np.array(col) * 0.92, np.array(col) * 1.04)
    # windows: 1 per 3 m tile (tile = 3 m x 3 m)
    img[300:430, 190:320] = (48, 42, 38)          # window
    img[290:300, 180:330] = np.array(col) * 1.08  # sill
    img[300:430, 160:190] = (90, 110, 70) if seed % 2 else (110, 70, 45)   # shutters
    img[300:430, 320:350] = (90, 110, 70) if seed % 2 else (110, 70, 45)
    img[480:512] *= 0.8    # plinth
    return dds.encode(np.clip(img, 0, 255).astype(np.uint8))


@cached
def tex_roof():
    size = 512
    img = np.zeros((size, size, 3))
    y = np.arange(size)[:, None]; x = np.arange(size)[None, :]
    row = (y // 32)
    wave = 0.75 + 0.25 * np.abs(np.sin((x + (row % 2) * 16) / 32 * math.pi))
    shade = 0.8 + 0.2 * ((y % 32) / 32)
    base = np.array([146, 87, 65]) * (wave * shade)[..., None]
    n = fft_noise(size, 1.3, 21)[..., None]
    img = base * (1 + 0.12 * n)
    return dds.encode(np.clip(img, 0, 255).astype(np.uint8))


@cached
def tex_armco():
    W_, H_ = 256, 128
    img = np.zeros((H_, W_, 3)) + np.array([170, 172, 175])
    y = np.arange(H_)[:, None]
    img *= (0.75 + 0.25 * np.cos((y / H_) * 3 * math.pi) ** 2)[..., None]
    n = fft_noise(256, 1.2, 31)[:H_, :W_, None]
    img *= 1 + 0.08 * n
    return dds.encode(np.clip(img, 0, 255).astype(np.uint8))


@cached
def tex_arrow(deg):
    """direction board of a special stage: black arrow on yellow, bent by deg (+ = left)"""
    im = Image.new('RGB', (1024, 1024), (252, 200, 0)); d = ImageDraw.Draw(im); K = (18, 18, 18); d.rectangle([22, 22, 1001, 1001], outline=K, width=30)
    a = math.radians(deg); u = np.array([-math.sin(a), -math.cos(a)]); n = np.array([-u[1], u[0]]); c = np.array([512 + 130 * math.sin(a), 560.0 if deg else 640.0]); e = c + u * (250 if deg else 330)
    d.line([(c[0], 890), tuple(c)], fill=K, width=120); d.ellipse([c[0] - 60, c[1] - 60, c[0] + 60, c[1] + 60], fill=K); d.line([tuple(c), tuple(e)], fill=K, width=120)
    d.polygon([tuple(e + u * 190), tuple(e + n * 165 - u * 10), tuple(e - n * 165 - u * 10)], fill=K)
    return dds.encode(np.dstack([np.asarray(im.resize((256, 256), Image.LANCZOS)), np.full((256, 256), 255, np.uint8)]))


def tex_sign(kind):
    W_, H_ = 512, 512
    im = Image.new('RGBA', (W_, H_), (255, 255, 255, 255)); d = ImageDraw.Draw(im)
    try:
        fb = ImageFont.truetype('arialbd.ttf', 90); fs = ImageFont.truetype('arialbd.ttf', 56)
    except Exception:
        fb = fs = ImageFont.load_default()
    if kind in ('start_yellow', 'finish_yellow'):
        d.ellipse([20, 20, 492, 492], fill=(250, 205, 0, 255), outline=(20, 20, 20, 255), width=10)
    else:
        d.ellipse([20, 20, 492, 492], fill=(205, 20, 20, 255), outline=(20, 20, 20, 255), width=10)
    if kind.startswith('start'):
        d.ellipse([140, 140, 372, 372], outline=(20, 20, 20, 255), width=18)
        d.line([256, 256, 256, 170], fill=(20, 20, 20, 255), width=16); d.line([256, 256, 320, 256], fill=(20, 20, 20, 255), width=16)
    elif kind.startswith('finish'):
        for i in range(5):
            for j in range(5):
                if (i + j) % 2 == 0: d.rectangle([156 + i * 40, 156 + j * 40, 196 + i * 40, 196 + j * 40], fill=(20, 20, 20, 255))
        d.rectangle([156, 156, 356, 356], outline=(20, 20, 20, 255), width=6)
    elif kind == 'stop':
        d.text((256, 256), 'STOP', fill=(255, 255, 255, 255), font=fb, anchor='mm')
    return dds.encode(np.asarray(im))


def tex_banner(text, sub):
    W_, H_ = 2048, 256
    im = Image.new('RGBA', (W_, H_), (25, 60, 140, 255)); d = ImageDraw.Draw(im)
    try:
        fb = ImageFont.truetype('arialbd.ttf', 130); fs = ImageFont.truetype('arialbd.ttf', 60)
    except Exception:
        fb = fs = ImageFont.load_default()
    d.rectangle([0, 0, W_, 18], fill=(250, 200, 0, 255)); d.rectangle([0, H_ - 18, W_, H_], fill=(250, 200, 0, 255))
    d.text((W_ / 2, 115), text, fill=(255, 255, 255, 255), font=fb, anchor='mm')
    d.text((W_ / 2, 205), sub, fill=(250, 200, 0, 255), font=fs, anchor='mm')
    return dds.encode(np.asarray(im))


# satellite photo of the mountains: 2 x 2 textures of 2048 px (about 9 m per pixel, the resolution of Sentinel-2)
PHOTO_FROM = 520.0            # m from the roads where the terrain switches from tiled ground to the photo
FAR_META = json.load(open(os.path.join(DATA, 'far_photo.json')))
_FW, _FH = FAR_META['nx'] / 2.0, FAR_META['ny'] / 2.0; _FM = 0.03      # tile size (map tiles), overlap against seams


def _far_px(X, Z):
    la, lo = xz_to_latlon(X, Z); n = 2 ** FAR_META['z']
    return (lo + 180) / 360 * n - FAR_META['x0'], (1 - np.arcsinh(np.tan(np.radians(la))) / math.pi) / 2 * n - FAR_META['y0']


# --- canopy height (Meta / WRI, CC BY 4.0): every tree of the real wood, about 1.7 m per pixel (see stage_data.fetch_canopy)
_cp = os.path.join(DATA, 'canopy.npz'); CANOPY = None
if os.path.exists(_cp):
    with np.load(_cp) as _f: CANOPY = _f['h'].astype(np.float32); _CX0, _CY0, _CN = int(_f['x0']), int(_f['y0']), 256 * 2 ** int(_f['z'])


def _canopy_px(X, Z):
    la, lo = xz_to_latlon(np.asarray(X, float), np.asarray(Z, float))
    return (lo + 180) / 360 * _CN - _CX0, (1 - np.arcsinh(np.tan(np.radians(la))) / math.pi) / 2 * _CN - _CY0


def canopy_at(X, Z, size=3, how='max'):
    """height of the trees around a point: highest / mean of size x size pixels"""
    from scipy.ndimage import maximum_filter, uniform_filter
    px, py = _canopy_px(X, Z); m = CANOPY_F.get((size, how))
    if m is None: m = CANOPY_F[(size, how)] = maximum_filter(CANOPY, size) if how == 'max' else uniform_filter(CANOPY, size)
    return m[np.clip(py.astype(int), 0, m.shape[0] - 1), np.clip(px.astype(int), 0, m.shape[1] - 1)]
CANOPY_F = {}


def canopy_lift(X, Z):
    """beyond the last trees (1.1 km) the wood is part of the ground: the mountain side is as high as its trees"""
    X, Z = np.asarray(X, float), np.asarray(Z, float)
    if CANOPY is None: return np.zeros(X.shape)
    d = np.clip((near_dist(X, Z) - 1100) / 150, 0, 1); return canopy_at(X, Z, 13, 'mean') * 0.8 * d


# the photo of the mountains: 4 tiles of 10 m Sentinel-2 to the horizon, and closer up a grid of tiles where the same photo is
# sharpened with the real canopy (edges of the woods, crowns, clearings) and given the grain of grass and rock
NEAR_K = 3 if CANOPY is not None else 0; NEAR_PX = 2048; _NM = 0.045


def near_ok(X, Z):
    """inside the area of the sharp photo"""
    if not NEAR_K: return np.zeros(np.shape(X), bool)
    px, py = _canopy_px(X, Z); m = 40; return (px > m) & (py > m) & (px < CANOPY.shape[1] - m) & (py < CANOPY.shape[0] - m)


def far_tile(X, Z):
    """photo tile of a point: 0-3 far ones, from 4 on the sharp ones"""
    px, py = _far_px(X, Z); t = np.clip(px // _FW, 0, 1).astype(int) + 2 * np.clip(py // _FH, 0, 1).astype(int)
    if not NEAR_K: return t
    qx, qy = _canopy_px(X, Z); w, h = CANOPY.shape[1] / NEAR_K, CANOPY.shape[0] / NEAR_K
    return np.where(near_ok(X, Z), 4 + np.clip(qx // w, 0, NEAR_K - 1).astype(int) + NEAR_K * np.clip(qy // h, 0, NEAR_K - 1).astype(int), t)


def far_uv(X, Z, k):
    if k >= 4:
        px, py = _canopy_px(X, Z); w, h = CANOPY.shape[1] / NEAR_K, CANOPY.shape[0] / NEAR_K; k -= 4
        return np.c_[(px / w - k % NEAR_K + _NM) / (1 + 2 * _NM), (py / h - k // NEAR_K + _NM) / (1 + 2 * _NM)]
    px, py = _far_px(X, Z)
    return np.c_[(px / _FW - k % 2 + _FM) / (1 + 2 * _FM), (py / _FH - k // 2 + _FM) / (1 + 2 * _FM)]


def _tone(a):
    """s2cloudless is dark, with cold saturated greens: opened up, less saturated, a little warmer (float 0-255)"""
    a = 255 * (np.clip(a, 0, 255) / 255) ** 0.80; g = a.mean(-1, keepdims=True); a = a * (np.hypot(g, 26) / np.maximum(g, 1)) ** 0.8; g = a.mean(-1, keepdims=True); a = a * 0.62 + g * 0.38      # (shadows of the photo lifted)
    return a * np.array([1.24, 1.13, 0.98], np.float32) + 3


def far_textures():
    im = Image.open(os.path.join(DATA, 'far_photo.jpg')).convert('RGB')
    im = Image.fromarray(np.clip(_tone(np.asarray(im).astype(np.float32)), 0, 255).astype(np.uint8)).filter(ImageFilter.UnsharpMask(3, 60, 2))
    tw, th = im.width / 2, im.height / 2; out = []
    for k in range(4):
        x, y = (k % 2) * tw, (k // 2) * th
        box = (x - _FM * tw, y - _FM * th, x + tw * (1 + _FM), y + th * (1 + _FM))
        out.append(np.asarray(im.transform((2048, 2048), Image.AFFINE,
                   ((box[2] - box[0]) / 2048, 0, box[0], 0, (box[3] - box[1]) / 2048, box[1]), Image.BICUBIC)))
    if not NEAR_K: return out
    from concurrent.futures import ThreadPoolExecutor
    im.load()
    with ThreadPoolExecutor(3) as ex: return out + list(ex.map(lambda k: near_texture(im, k), range(NEAR_K ** 2)))


def near_texture(photo, k):
    """one tile of the sharp photo. photo: the whole toned far photo"""
    from scipy.ndimage import gaussian_filter
    def G(a_, s_):          # wide blurs on a quarter of the size: same result, a fraction of the time
        if s_ < 6: return gaussian_filter(a_, s_)
        h_, w_ = a_.shape; q_ = Image.fromarray(a_.astype(np.float32)).resize((w_ // 4, h_ // 4), Image.BOX)
        return np.asarray(Image.fromarray(gaussian_filter(np.asarray(q_), s_ / 4)).resize((w_, h_), Image.BILINEAR))
    Hc, Wc = CANOPY.shape; tw, th = Wc / NEAR_K, Hc / NEAR_K; n = NEAR_PX; ov = 64                          # ov: context for the filters
    sx, sy = tw * (1 + 2 * _NM) / n, th * (1 + 2 * _NM) / n; x0, y0 = tw * (k % NEAR_K - _NM) - ov * sx, th * (k // NEAR_K - _NM) - ov * sy; m = n + 2 * ov
    c = np.asarray(Image.fromarray(CANOPY).transform((m, m), Image.AFFINE, (sx, 0, x0, 0, sy, y0), Image.BILINEAR if max(sx, sy) < 1.5 else Image.BICUBIC)).astype(np.float32)
    q = _CN / (256.0 * 2 ** FAR_META['z'])                                                              # canopy pixels per photo pixel
    fx, fy = _CX0 / q - FAR_META['x0'] * 256, _CY0 / q - FAR_META['y0'] * 256
    a = np.asarray(photo.transform((m, m), Image.AFFINE, (sx / q, 0, fx + x0 / q, 0, sy / q, fy + y0 / q), Image.BICUBIC)).astype(np.float32); a = np.stack([G(a[..., i], 1.5) for i in range(3)], -1)
    base = a; px = 0.5 * (sx + sy) * 40075016.7 * math.cos(math.radians(LAT0)) / _CN                    # metres per pixel
    # 1) the woods have sharp edges: colour of the wood and colour of the open land around, put back together along the real edge
    f = np.clip((G(c, 0.6) - 2.0) / 3.0, 0, 1); f = f * f * (3 - 2 * f); R = 22.0 / px; wf, wo = G(f, R) + 1e-3, G(1 - f, R) + 1e-3
    cf = np.stack([G(a[..., i] * f, R) for i in range(3)], -1) / wf[..., None]; co = np.stack([G(a[..., i] * (1 - f), R) for i in range(3)], -1) / wo[..., None]
    has = np.clip(np.minimum(wf, wo) * 12, 0, 1)[..., None]; cf = cf * has + a * (1 - has); co = co * has + a * (1 - has)
    lum = np.array([0.35, 0.5, 0.15], np.float32); cf = cf * np.array([1.22, 1.13, 1.0], np.float32)
    r = cf * f[..., None] + co * (1 - f[..., None]); s_ = 7.0 / px; a = r + (a - np.stack([G(r[..., i], s_) for i in range(3)], -1))
    # 2) crowns: tops in the light, gaps between them dark; no direction of the sun (AC has its own)
    top = np.tanh((c - G(c, 2.6 / px)) / 1.6); gap = np.clip((G(c, 5.0 / px) - c) / 7.0, 0, 1); rg = np.random.default_rng(77 + k)
    def noise(sc): q_ = G(rg.normal(size=(m, m)).astype(np.float32), sc / px); return q_ / (q_.std() + 1e-6)
    big, mid, fine = noise(26.0), noise(7.0), noise(1.3)
    det = f * (0.24 * top - 0.50 * f * gap + 0.07 * big + 0.06 * mid + 0.05 * fine)
    # 3) open land: tufts, bushes under 2-3 m, worn patches; rock and scree (grey, bright or very steep) with a hard grain
    mx, mn = base.max(-1), base.min(-1); y_ = base @ lum; grey = np.clip((0.42 - (mx - mn) / (mx + 1)) / 0.16, 0, 1) * np.clip((y_ - 62) / 30, 0, 1)
    slope = near_slope(k, m, sx, sy, x0, y0); grey = np.maximum(grey, np.clip((slope - 0.95) / 0.35, 0, 1) * np.clip((y_ - 40) / 25, 0, 1)); grey = G(grey, 3.0 / px) * (1 - f)
    crack = np.clip(np.abs(noise(3.2)) * 0.8 + np.abs(noise(9.0)) * 0.5 - 0.75, -0.6, 1.0)
    bush = np.clip(c / 2.0, 0, 1) * (1 - f)
    det += (1 - f) * ((1 - grey) * (0.045 * fine + 0.05 * mid + 0.04 * big) + grey * (0.10 * fine + 0.20 * crack)) - 0.10 * bush
    fade = _near_fade(m, sx, sy, x0, y0)                 # back to the plain photo at the border of the sharp area
    a = base + (a * np.clip(1 + det, 0.25, 1.7)[..., None] - base) * fade[..., None]
    # crowns of different greens, dry grass here and there
    a += (fade * f * 3.0 * mid)[..., None] * np.array([1.0, 0.5, -0.4], np.float32) + (fade * (1 - f) * (1 - grey) * 3.5 * big)[..., None] * np.array([1.0, 0.45, -0.3], np.float32)
    return np.clip(a, 0, 255).astype(np.uint8)[ov:-ov, ov:-ov]


def _near_fade(m, sx, sy, x0, y0):
    X = x0 + (np.arange(m) + 0.5) * sx; Y = y0 + (np.arange(m) + 0.5) * sy; w = 260.0; H_, W_ = CANOPY.shape
    fx, fy = np.clip(np.minimum(X, W_ - X) / w, 0, 1), np.clip(np.minimum(Y, H_ - Y) / w, 0, 1); f = np.minimum(fy[:, None], fx[None, :]).astype(np.float32); return f * f * (3 - 2 * f)


def near_slope(k, m, sx, sy, x0, y0):
    """steepness (rise / run) of the ground under a tile"""
    s_ = 8; X, Y = np.meshgrid(x0 + (np.arange(0, m, s_) + s_ / 2) * sx, y0 + (np.arange(0, m, s_) + s_ / 2) * sy)
    lo = (X + _CX0) / _CN * 360 - 180; la = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (Y + _CY0) / _CN)))); x, z = to_xz(la, lo)
    ex0, ex1, ez0, ez1 = tin_extent(); h = dem_h(np.clip(x, ex0 + 20, ex1 - 20).ravel(), np.clip(z, ez0 + 20, ez1 - 20).ravel()).reshape(x.shape)
    d = abs(x[0, 1] - x[0, 0]); g = np.hypot(np.gradient(h, d, axis=0), np.gradient(h, d, axis=1)); g[(x < ex0 + 30) | (x > ex1 - 30) | (z < ez0 + 30) | (z > ez1 - 30)] = 0
    return np.asarray(Image.fromarray(np.nan_to_num(g).astype(np.float32)).resize((m, m), Image.BILINEAR))


def tex_shadow():
    S_ = 128
    y, x = np.mgrid[0:S_, 0:S_] / (S_ - 1) * 2 - 1
    r = np.sqrt(x ** 2 + y ** 2)
    n = fft_noise(S_, 1.4, 99) * 0.15
    a = np.clip((1 - r) * 1.6 + n, 0, 1) ** 1.3 * 0.55
    img = np.zeros((S_, S_, 4), np.uint8); img[..., 0] = 14; img[..., 1] = 20; img[..., 2] = 10; img[..., 3] = (a * 255).astype(np.uint8)
    return dds.encode(img)


def tex_line():
    img = np.full((64, 64, 4), 230, np.uint8)
    n = np.random.default_rng(3).random((64, 64)); img[..., 3] = np.where(n > 0.12, 255, 0)
    return dds.encode(img)


# ============================================================== mesh helpers
class MB:
    def __init__(self): self.p = []; self.n = []; self.uv = []; self.i = []; self.nv = 0
    def add(self, P, N, UV, I):
        self.p.append(np.asarray(P, np.float32)); self.n.append(np.asarray(N, np.float32))
        self.uv.append(np.asarray(UV, np.float32)); self.i.append(np.asarray(I, np.int64) + self.nv); self.nv += len(P)
    def mesh(self, mat, **kw):
        return kn5.Mesh(np.concatenate(self.p), np.concatenate(self.n), np.concatenate(self.uv),
                        np.concatenate(self.i).astype(np.uint32), mat, **kw)


def strip_tris(nu, nv):
    a = np.arange(nu - 1)[:, None]; b = np.arange(nv - 1)[None, :]
    p00 = a * nv + b; p01 = p00 + 1; p10 = p00 + nv; p11 = p10 + 1
    return np.stack([p00, p01, p10, p10, p01, p11], -1).reshape(-1)


def orient_up(P, I):
    """make all triangles face +Y (CCW seen from above, normals up as AC/Kunos expects)"""
    t = I.reshape(-1, 3).copy()
    fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    bad = fn[:, 1] < 0; t[bad] = t[bad][:, [0, 2, 1]]
    return t.reshape(-1)


def vnormals(P, I):
    N = np.zeros_like(P, dtype=np.float64); t = I.reshape(-1, 3)
    fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    for k in range(3): np.add.at(N, t[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.where(ln < 1e-12, np.array([0, 1.0, 0]), N / np.maximum(ln, 1e-12))
    return N.astype(np.float32)


def facing(P, I, want):
    """orient triangles so normal·want > 0 (want: array (ntri,3) or (3,))"""
    t = I.reshape(-1, 3).copy()
    fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    bad = np.sum(fn * want, 1) < 0; t[bad] = t[bad][:, [0, 2, 1]]
    return t.reshape(-1)


def wall_prism(mb, base, y0, y1, thick):
    """closed collision prism along a polyline (AC lets cars through zero-thickness double faces)"""
    base = np.asarray(base, float); n = len(base)
    if n < 2: return
    tg = np.gradient(base[:, [0, 2]], axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
    nrm = np.c_[tg[:, 1], np.zeros(n), -tg[:, 0]] * (thick / 2)
    rows = [base + nrm + [0, y0, 0], base + nrm + [0, y1, 0], base - nrm + [0, y1, 0], base - nrm + [0, y0, 0]]
    P = np.concatenate(rows); I = []
    cen = base.mean(0) + [0, (y0 + y1) / 2, 0]
    for r in range(4):
        a_, b_ = r * n, ((r + 1) % 4) * n
        for j in range(n - 1): I += [a_ + j, a_ + j + 1, b_ + j + 1, a_ + j, b_ + j + 1, b_ + j]
    for j in (0, n - 1):  # end caps
        q = [j, n + j, 2 * n + j, 3 * n + j]; I += [q[0], q[1], q[2], q[0], q[2], q[3]]
    I = np.array(I); tri = I.reshape(-1, 3)
    # outward = away from the local axis point of each triangle
    mid = P[tri].mean(1); jj = np.clip(np.round(np.interp(np.arange(len(tri)), [0, len(tri) - 1], [0, n - 1])).astype(int), 0, n - 1)
    k_ = cKDTree(base); _, near = k_.query(mid - [0, (y0 + y1) / 2, 0] * np.array([0, 1, 0]))
    axis = base[near] + [0, (y0 + y1) / 2, 0]
    I = facing(P, I, mid - axis)
    mb.add(P, vnormals(P, I), np.zeros((len(P), 2)), I)


def chunk_by_xy(P, I, size):
    """split an indexed triangle mesh into spatial tiles; returns list of (P,I) with <=65k verts"""
    t = I.reshape(-1, 3); c = P[t].mean(1)
    key = np.floor(c[:, 0] / size).astype(int) * 100000 + np.floor(c[:, 2] / size).astype(int)
    out = []
    for k in np.unique(key):
        sel = t[key == k]
        for part in np.array_split(sel, max(1, int(math.ceil(len(sel) * 3 / 60000)))):
            used, inv = np.unique(part.reshape(-1), return_inverse=True)
            out.append((used, inv))
    return out


# ============================================================== geometry: road
NODES_OUT = []        # top-level kn5 nodes
MATS = {}
TEX = {}


def mat(name, tex, shader='ksPerPixel', at=False, blend=0, normal=None, **props):
    p = {'ksAmbient': 0.45, 'ksDiffuse': 0.45, 'ksSpecular': 0.0, 'ksSpecularEXP': 10.0, 'ksEmissive': (0, 0, 0), 'ksAlphaRef': 0.0}
    p.update(props)
    tx = {'txDiffuse': tex}
    if normal and shader == 'ksPerPixel': shader = 'ksPerPixelNM'; tx['txNormal'] = normal
    MATS[name] = kn5.Material(name, shader, p, tx, blend=blend, alphatest=at)


def add_node(name, P, N, UV, I, material, **kw):
    mb = MB(); mb.add(P, N, UV, I)
    NODES_OUT.append(kn5.Node(name, mesh=mb.mesh(material, **kw)))


def put_mesh(name, mb, material, **kw):
    """node from a mesh builder; over the 65535 vertices of a kn5 mesh (open worlds) it is split in tiles"""
    if mb.nv <= 65535: NODES_OUT.append(kn5.Node(name, mesh=mb.mesh(material, **kw))); return
    P, N, U, I = (np.concatenate(a_) for a_ in (mb.p, mb.n, mb.uv, mb.i))
    for k, (used, inv) in enumerate(chunk_by_xy(P, I, 450.0)): add_node('%s_%d' % (name, k), P[used], N[used], U[used], inv, material, **kw)


def build_road():
    # cross section offsets as fractions of half width
    fr = np.array([-1.0, -0.97, -0.6, -0.25, 0.0, 0.25, 0.6, 0.97, 1.0])
    FOLDED = np.zeros(NS, bool)
    TIGHT[ring_zone(25.0)] = 0           # (a roundabout has its own surface)
    ncs = len(fr)
    Pl = []
    for k, f in enumerate(fr):
        o = f * HW
        side = 1 if f > 0 else -1
        oc = np.where(f != 0, np.sign(f) * side_offset(np.abs(o), side), 0)
        row = np.c_[CX + LEFT[:, 0] * oc, H + road_y(oc, HW) + 0.0, CZ + LEFT[:, 1] * oc]
        if f != 0:
            ur = unfold_free(row); moved = np.linalg.norm(ur - row, axis=1) > 0.05
            FOLDED[:] |= np.convolve(moved, np.ones(9), 'same') > 0
            row = ur
        row[:, 1] = np.where(TIGHT > 0, course_y(row[:, 0], row[:, 2], np.arange(NS), oc), row[:, 1]); Pl.append(row)
    Pr = np.stack(Pl, 1)   # NS x ncs x 3
    UV = np.stack([np.repeat(((fr + 1) / 2)[None, :], NS, 0), np.repeat((S / 12.0)[:, None], ncs, 1)], -1)
    # hairpin apices where the inner edge collapses: planar mapping (no stretched streaks)
    print('road: %d samples with collapsed inner edge (hairpin apices)' % FOLDED.sum())
    # plain asphalt: the lines are separate strips (build_road_lines), the width can change without stretching them
    CH = 90
    Pall = Pr.reshape(-1, 3); UVall_ = UV.reshape(-1, 2)
    Iall = orient_up(Pall, strip_tris(NS, ncs)).reshape(-1, 3)
    seg = np.arange(len(Iall)) // (2 * (ncs - 1))
    apex = FOLDED[seg] | FOLDED[np.minimum(seg + 1, NS - 1)]
    if not RB_PLANNED or not ROUNDABOUTS: apex &= ~ring_zone(30.0)[seg]        # (old rings: arms keep their painted edge lines)
    mats_ = np.where(apex, 'road_apex', 'road_plain')
    inring = COVERED[seg] | COVERED[np.minimum(seg + 1, NS - 1)]       # replaced by the roundabout package
    if any(rb.get('pkg') is not None for rb in ROUNDABOUTS):
        # course vertices lying on the package asphalt (unfolded hairpin edges): just under it, never on top, never a hole
        sv_ = pkg_sdf(Pall[:, 0], Pall[:, 2]); un_ = sv_ < -0.2
        if un_.any(): Pall[un_, 1] = np.minimum(Pall[un_, 1], pkg_h(Pall[un_, 0], Pall[un_, 2]) - 0.06)
    mats_ = np.where(inring, 'skip', mats_)
    cnt = 0
    for mname in ('road_plain', 'road_apex'):   # 'skip' (inside rings) is not built
        selm = mats_ == mname
        if not selm.any(): continue
        segs = seg[selm]; tris = Iall[selm]
        for c0 in range(0, NS, CH):
            part = tris[(segs >= c0) & (segs < c0 + CH)]
            if not len(part): continue
            used, inv = np.unique(part.reshape(-1), return_inverse=True)
            p_ = Pall[used]
            uv_ = np.c_[p_[:, 0] / 5.0, p_[:, 2] / 5.0] if mname == 'road_apex' else UVall_[used]
            add_node('1ROAD_%03d' % cnt, p_, vnormals(p_, inv), uv_, inv, mname)
            cnt += 1
    # verges both sides
    VE = {}
    for side in (1, -1):
        offs = [HW, HW + 0.25, HW + VERGE, HW + VERGE + 0.4]; dys = [0.0, 0.03, 0.10, 0.22]      # (the last one dives under the terrain: no crack)
        rows = []
        for j, o in enumerate(offs):
            oc = side_offset(o, side) * side
            dy = road_y(HW, HW) - dys[j]
            if j == 3:          # follows the third row (its own unfolding could run away between two close legs)
                out_ = np.where((np.abs(side_offset(HW + VERGE, side)) > HW + VERGE - 0.05) & (np.linalg.norm(rows[2][:, [0, 2]] - np.c_[CX, CZ], axis=1) > HW + VERGE - 0.05), 0.4 * side, 0.0)
                rows.append(np.c_[rows[2][:, 0] + LEFT[:, 0] * out_, rows[2][:, 1] - 0.12, rows[2][:, 2] + LEFT[:, 1] * out_]); continue
            rows.append(unfold_free(np.c_[CX + LEFT[:, 0] * oc, H + dy, CZ + LEFT[:, 1] * oc]))
            rows[-1][:, 1] = np.where(TIGHT > 0, course_y(rows[-1][:, 0], rows[-1][:, 2], np.arange(NS), HW) - dys[j], rows[-1][:, 1])
        Pv = np.stack(rows, 1); across = np.zeros(NS, bool)
        cov_ = np.where(COVERED)[0]
        if len(cov_):   # inside a roundabout package: the verge ends exactly at the arm end (zero-area quads, dropped)
            for run in np.split(cov_, np.where(np.diff(cov_) > 1)[0] + 1):
                a0, b0 = int(run[0]), int(run[-1]); mid = (a0 + b0) // 2
                if a0 > 0: Pv[a0:mid + 1] = Pv[a0 - 1]
                if b0 < NS - 1: Pv[mid + 1:b0 + 1] = Pv[b0 + 1]
                across[mid] = True          # the piece from one arm to the other: it could come up through the ring
        VE[side] = Pv[:, 2].copy()
        # skirt hanging below the verge edge: hides any crack between road and terrain (non-physical)
        top = Pv[:, 2]; bot = top - np.array([0, 1.8, 0])
        Psk = np.r_[top, bot]; n_ = len(top)
        Isk = []
        for q in range(n_ - 1): Isk += [q, q + 1, n_ + q + 1, q, n_ + q + 1, n_ + q]
        outw = np.c_[LEFT[:, 0] * side, np.zeros(n_), LEFT[:, 1] * side]
        Isk = facing(Psk, np.array(Isk), np.repeat(outw[:-1], 2, 0))
        Isk = Isk.reshape(-1, 3)[~np.repeat(across[:-1], 2)].reshape(-1)
        Isk2 = Isk.reshape(-1, 3)[:, [0, 2, 1]].reshape(-1)
        NODES_OUT.append(kn5.Node('SKIRT_%s' % ('L' if side > 0 else 'R'), mesh=kn5.Mesh(
            Psk, np.r_[outw, outw], np.c_[np.r_[S, S] / 4, np.r_[np.zeros(n_), np.ones(n_)]], np.r_[Isk, Isk2], 'verge', cast_shadows=False)))
        uv = np.stack([np.repeat(np.array([0, 0.25, 1.0, 1.4])[None], NS, 0) * 0.5, np.repeat((S / 4)[:, None], 4, 1)], -1)
        k = 0
        while k < NS - 1:
            e = min(k + CH, NS - 1)
            P = Pv[k:e + 1].reshape(-1, 3); I = orient_up(P, strip_tris(e - k + 1, 4)); I = I.reshape(-1, 3); I = I[~across[k + I.min(1) // 4]].reshape(-1)
            add_node('1GRASS_VERGE_%s_%03d' % ('L' if side > 0 else 'R', k // CH), P, vnormals(P, I), uv[k:e + 1].reshape(-1, 2), I, 'verge')
            k = e
    return VE


# ============================================================== landuse raster
_SAT = None
def sat_lum(X, Z):
    global _SAT
    if _SAT is None:
        meta = json.load(open(os.path.join(DATA, 's2_mosaic.json')))
        from scipy.ndimage import uniform_filter
        im = np.asarray(Image.open(os.path.join(DATA, 's2_mosaic.jpg')).convert('RGB')).astype(np.float32).mean(-1)
        _SAT = (uniform_filter(im, 3), meta)
    im, meta = _SAT
    la, lo = xz_to_latlon(X, Z); nz = 2 ** meta['z']
    px = np.clip((((np.asarray(lo) + 180) / 360 * nz - meta['x0']) * 256).astype(int), 0, im.shape[1] - 1)
    py = np.clip((((1 - np.log(np.tan(np.radians(la)) + 1 / np.cos(np.radians(la))) / math.pi) / 2 * nz - meta['y0']) * 256).astype(int), 0, im.shape[0] - 1)
    return im[py, px]


GRASS_TONES = ('grass_dk', 'grass_3', 'grass', 'grass_1', 'grass_0')


def sat_smooth(X, Z):
    """brightness of the satellite photo without its pixels (meadows, dry and damp ground)"""
    from scipy.ndimage import gaussian_filter, map_coordinates
    sat_lum(np.zeros(1), np.zeros(1)); im, meta = _SAT; la, lo = xz_to_latlon(X, Z); nz = 2 ** meta['z']; px = ((np.asarray(lo) + 180) / 360 * nz - meta['x0']) * 256 - 0.5
    py = ((1 - np.log(np.tan(np.radians(la)) + 1 / np.cos(np.radians(la))) / math.pi) / 2 * nz - meta['y0']) * 256 - 0.5; x0, x1, y0, y1 = max(int(px.min()) - 12, 0), int(px.max()) + 13, max(int(py.min()) - 12, 0), int(py.max()) + 13
    return map_coordinates(gaussian_filter(im[y0:y1, x0:x1], 1.8), [py - y0, px - x0], order=1, mode='nearest')


def field_at(ras, sigma, geo, X, Z):
    """a raster (x0, z0, cell) blurred and read between its cells"""
    from scipy.ndimage import gaussian_filter, map_coordinates
    x0, z0, res = geo; return map_coordinates(gaussian_filter(ras, sigma), [(np.asarray(Z) - z0) / res - 0.5, (np.asarray(X) - x0) / res - 0.5], order=1, mode='nearest')


def cut_field(A, tri, d, ok, margin=0.2):
    """cut the triangles `ok` where the field d (one value per vertex) changes sign. A: vertex data, interpolated along the edges.
    Returns (A, triangles, row of the parent triangle, is the triangle on the positive side)"""
    up = d > 0; m = up[tri]; n = m.sum(1); mix = ok & (n > 0) & (n < 3); T = tri[mix]; M = m[mix]; one = n[mix] == 1; k = np.where(one, np.argmax(M, 1), np.argmin(M, 1)); r = np.arange(len(T))
    a, b, c = T[r, k], T[r, (k + 1) % 3], T[r, (k + 2) % 3]; E = np.sort(np.r_[np.c_[a, b], np.c_[a, c]], 1); U, inv = np.unique(E, axis=0, return_inverse=True); inv = np.asarray(inv).reshape(-1)
    t = np.clip(d[U[:, 0]] / np.where(np.abs(d[U[:, 0]] - d[U[:, 1]]) < 1e-12, 1e-12, d[U[:, 0]] - d[U[:, 1]]), margin, 1 - margin)[:, None]; new = A[U[:, 0]] * (1 - t) + A[U[:, 1]] * t; ab, ac = len(A) + inv[:len(T)], len(A) + inv[len(T):]
    keep = np.where(~mix)[0]; p = np.where(mix)[0]; ua = up[a]
    return np.r_[A, new], np.r_[tri[keep], np.c_[a, ab, ac], np.c_[ab, b, c], np.c_[ab, c, ac]], np.r_[keep, p, p, p], np.r_[n[keep] >= 2, ua, ~ua, ~ua]


def landuse_raster(x0, z0, x1, z1, res=2.0):
    Wp = int((x1 - x0) / res) + 1; Hp = int((z1 - z0) / res) + 1
    classes = {'forest': 1, 'vineyard': 2, 'field': 3, 'residential': 4, 'orchard': 5}
    im = Image.new('L', (Wp, Hp), 0); d = ImageDraw.Draw(im)
    order = []
    for wid, w in WAYS.items():
        t = w['tags']; ns = [n for n in w['nodes'] if n in NODES]
        if len(ns) < 4 or ns[0] != ns[-1]: continue
        c = None
        if t.get('landuse') == 'residential': c = 4
        elif t.get('landuse') in ('farmland', 'meadow', 'grass', 'farmyard'): c = 3
        elif t.get('landuse') == 'vineyard': c = 2
        elif t.get('landuse') == 'orchard': c = 5
        elif t.get('landuse') == 'forest' or t.get('natural') in ('wood', 'scrub'): c = 1
        if c: order.append((c, ns))
    pri = {4: 0, 3: 1, 5: 2, 2: 3, 1: 4}
    for c, ns in sorted(order, key=lambda q: pri[q[0]]):
        pts = [node_xz(n) for n in ns]
        d.polygon([((x - x0) / res, (z - z0) / res) for x, z in pts], fill=c)
    arr = np.asarray(im).copy()
    # fill unmapped land from Sentinel-2: dark green canopy -> forest (threshold calibrated on OSM-mapped classes)
    meta = json.load(open(os.path.join(DATA, 's2_mosaic.json')))
    sat = np.asarray(Image.open(os.path.join(DATA, 's2_mosaic.jpg')).convert('RGB')).astype(np.float32)
    zz, xx = np.mgrid[0:Hp, 0:Wp]
    X = x0 + xx * res; Z = z0 + zz * res
    la, lo = xz_to_latlon(X, Z); nz = 2 ** meta['z']
    px = ((lo + 180) / 360 * nz - meta['x0']) * 256
    py = ((1 - np.log(np.tan(np.radians(la)) + 1 / np.cos(np.radians(la))) / math.pi) / 2 * nz - meta['y0']) * 256
    px = np.clip(px.astype(int), 0, sat.shape[1] - 1); py = np.clip(py.astype(int), 0, sat.shape[0] - 1)
    from scipy.ndimage import uniform_filter, binary_opening as bo
    lum = uniform_filter(sat.mean(-1), 3)[py, px]
    f_l = np.median(lum[arr == 1]) if (arr == 1).any() else 40
    o_l = np.median(lum[(arr == 3) | (arr == 4)]) if ((arr == 3) | (arr == 4)).any() else 70
    thr = (f_l + o_l) / 2
    forest = (arr == 0) & (lum < thr)
    forest = bo(forest, iterations=3)
    arr[forest] = 1
    print('landuse: sat forest threshold %.1f (forest %.1f / open %.1f), added %.2f km2' % (thr, f_l, o_l, forest.sum() * res * res / 1e6))
    if CANOPY is not None:
        cov = np.empty(arr.shape, np.float32); from scipy.ndimage import uniform_filter as uf
        tall = uf((CANOPY > 3).astype(np.float32), 9)          # share of ground under trees within 15 m
        for a_ in range(0, Hp, 500):
            qx, qy = _canopy_px(X[a_:a_ + 500], Z[a_:a_ + 500]); cov[a_:a_ + 500] = tall[np.clip(qy.astype(int), 0, tall.shape[0] - 1), np.clip(qx.astype(int), 0, tall.shape[1] - 1)]
        was = arr == 1; arr[was & (cov < 0.18)] = 0; arr[np.isin(arr, (0, 3)) & (cov > 0.62)] = 1
        print('landuse: woods from the canopy map: %.2f km2 of clearings opened, %.2f km2 of wood added' % ((was & (arr != 1)).sum() * res * res / 1e6, (~was & (arr == 1)).sum() * res * res / 1e6))
    return arr, (x0, z0, res)


def building_mask():
    """ground covered by buildings (+ 1.5 m), 1 m raster: (mask, x0, z0)"""
    x0, x1, z0, z1 = scene_bbox(1150); im = Image.new('L', (int(x1 - x0) + 1, int(z1 - z0) + 1), 0); d = ImageDraw.Draw(im)
    for w in WAYS.values():
        if 'building' not in w['tags']: continue
        q = [node_xz(n) for n in w['nodes'] if n in NODES]
        if len(q) > 3: q = [(a_ - x0, b_ - z0) for a_, b_ in q]; d.polygon(q, fill=1); d.line(q + q[:1], fill=1, width=3)
    return np.asarray(im), x0, z0


def lu_at(LU, X, Z):
    arr, (x0, z0, res) = LU
    ix = np.clip(((np.asarray(X) - x0) / res).astype(int), 0, arr.shape[1] - 1)
    iz = np.clip(((np.asarray(Z) - z0) / res).astype(int), 0, arr.shape[0] - 1)
    return arr[iz, ix]


# ============================================================== terrain
def build_terrain(VE):
    band_l = side_offset(HW + VERGE, 1); band_r = side_offset(HW + VERGE, -1)
    pts = []; hs = []; kind = []
    # 1) verge edges (exact)
    for side in (1, -1):
        pts.append(VE[side][:, [0, 2]]); hs.append(VE[side][:, 1]); kind.append(np.full(NS, 1))
    # 2) corridor rings
    for side in (1, -1):
        base = side_offset(HW + VERGE, side)
        for dd in (0.8, 2.0, 4.0, 7.0, 11.0, 16.0, 23.0, 32.0, 44.0):
            step = 1 if dd < 5 else (2 if dd < 20 else 4)
            idx = np.arange(0, NS, step)
            o = (base[idx] + dd) * side
            P = np.c_[CX[idx] + LEFT[idx, 0] * o, CZ[idx] + LEFT[idx, 1] * o]
            pts.append(P); hs.append(np.full(len(P), np.nan)); kind.append(np.full(len(P), 2))
    # 3) coarse grid (40 m) over the detailed DEM extent, within 1.8 km of the course
    ex0, ex1, ez0, ez1 = tin_extent()
    gx, gz = np.meshgrid(np.arange(ex0 + 20, ex1 - 20, 40.0), np.arange(ez0 + 20, ez1 - 20, 40.0))
    P = np.c_[gx.ravel(), gz.ravel()]
    dd = near_dist(P[:, 0], P[:, 1]); P = P[dd > 290 + 610 * (NEAR_K > 0)]
    pts.append(P); hs.append(np.full(len(P), np.nan)); kind.append(np.full(len(P), 3))
    if NEAR_K:                      # 20 m up to 900 m: ridges, gullies and rock faces of the first mountain sides
        gx, gz = np.meshgrid(np.arange(ex0 + 20, ex1 - 20, 20.0), np.arange(ez0 + 20, ez1 - 20, 20.0)); P = np.c_[gx.ravel(), gz.ravel()]
        dd = near_dist(P[:, 0], P[:, 1]); P = P[(dd > 295) & (dd <= 900)]
        pts.append(P); hs.append(np.full(len(P), np.nan)); kind.append(np.full(len(P), 3))
    # 4) fine grid (12 m, DTM is 10 m) from 50 to 300 m from the course
    bx0, bx1, bz0, bz1 = scene_bbox(310)
    xs = np.arange(bx0, bx1, 12.0); zs = np.arange(bz0, bz1, 12.0)
    gx, gz = np.meshgrid(xs, zs); P = np.c_[gx.ravel(), gz.ravel()]
    dd, _ = road_dist(P[:, 0], P[:, 1]); dn = np.minimum(dd, extra_dist(P[:, 0], P[:, 1]))
    P = P[(dn < 300) & (dd > 50)]
    pts.append(P); hs.append(np.full(len(P), np.nan)); kind.append(np.full(len(P), 3))
    for rb in ROUNDABOUTS:      # dense rings of ground points around each roundabout (no big triangles over the ring)
        pk = rb.get('pkg')
        for rr in ((rb['r'] - 4.6, rb['r'] - 3.55) if pk is not None else (rb['r'] - 4.6, rb['r'] - 3.55, rb['r'] + 3.55, rb['r'] + 4.2, rb['r'] + 6.0, rb['r'] + 9.0)):
            if rr < 1: continue
            a_ = np.linspace(0, 2 * np.pi, max(16, int(2 * np.pi * rr / 1.5)), endpoint=False)
            pts.append(np.c_[rb['c'][0] + np.cos(a_) * rr, rb['c'][1] + np.sin(a_) * rr]); hs.append(np.full(len(a_), np.nan)); kind.append(np.full(len(a_), 4))
        if pk is not None:          # ground rings following the package outline (arms and fillets included)
            import contourpy
            cg_ = contourpy.contour_generator(pk['xs'], pk['zs'], pk['sdf'])
            for lev in (-0.3, 0.4, 1.5, 4.0, 8.0, 12.0, 18.0, 26.0):
                for l_ in cg_.lines(lev):
                    if len(l_) < 3: continue
                    q_ = _resample(np.asarray(l_), 1.5)[0]
                    pts.append(q_); hs.append(np.full(len(q_), np.nan)); kind.append(np.full(len(q_), 4))
            for a_ in pk['arms']:             # dense ground along the ramps of the side arms
                rp = a_.get('ramp')
                if rp is None or len(rp['p']) < 2: continue
                tg_ = np.gradient(rp['p'], axis=0); tg_ /= np.linalg.norm(tg_, axis=1, keepdims=True) + 1e-9
                nl_ = np.c_[tg_[:, 1], -tg_[:, 0]]
                for o_ in (a_['hw'] + 0.3, a_['hw'] + 2.0, a_['hw'] + 5.0, a_['hw'] + 9.0):
                    for sg_ in (1, -1):
                        q_ = rp['p'][::2] + nl_[::2] * o_ * sg_
                        pts.append(q_); hs.append(np.full(len(q_), np.nan)); kind.append(np.full(len(q_), 4))
    for st in SIDE_STRIPS:          # ground points along the side roads (the terrain follows them: no floating / buried edges)
        if st['bridge']: continue
        for o_, step_ in ((-0.05, 1), (0.3, 1), (2.0, 2), (5.0, 2), (9.0, 3), (13.0, 4)):
            for sg_, w_ in ((1, st['wl']), (-1, st['wr'])):
                q_ = st['q'][::step_] + st['lf'][::step_] * (w_[::step_, None] + o_) * sg_
                pts.append(q_); hs.append(np.full(len(q_), np.nan)); kind.append(np.full(len(q_), 5))
    P = np.concatenate(pts); Hh = np.concatenate(hs); K = np.concatenate(kind)
    if BRIDGE_D.any():   # no verge-edge / corridor points along bridges: the valley stays under the deck
        dd_b, ii_b = road_dist(P[:, 0], P[:, 1])
        drop_b = BRIDGE_D[ii_b] & (K == 1)
        P, Hh, K = P[~drop_b], Hh[~drop_b], K[~drop_b]
    # drop non-edge points that fall within road band (+ margin) of any road part
    dd, ii = road_dist(P[:, 0], P[:, 1])
    band = np.maximum(HW[ii] + VERGE, 0)
    keep = (K == 1) | (K == 4) | (dd > band + 0.5) | COVERED[ii]      # ring ground points stay (the course is not built there)
    keep |= (K == 5) & (dd > HW[ii] + 0.2)     # side-road edge points reach the course edge: small triangles in the junction corners
    # grid points too close to the corridor rings
    keep &= ~((K == 3) & (dd < 48))
    P, Hh, K, dd, ii = P[keep], Hh[keep], K[keep], dd[keep], ii[keep]
    # dedupe
    tree = cKDTree(P); pairs = tree.query_pairs(0.6)
    drop = set()
    for a, b in pairs:
        if K[a] == 1 and K[b] == 1: continue
        drop.add(b if K[b] != 1 else a)
    keep = np.ones(len(P), bool); keep[list(drop)] = False
    P, Hh, K, dd, ii = P[keep], Hh[keep], K[keep], dd[keep], ii[keep]
    # heights
    hd = dem_h(P[:, 0], P[:, 1])
    far_ = (K == 3) & ((near_dist(P[:, 0], P[:, 1]) if ZONE else dd) > (900 if NEAR_K else 280))     # coarse 40 m grid: mean of the DTM over the cell (a single 10 m sample aliases on steep slopes)
    if far_.any():
        acc_ = np.zeros(far_.sum())
        for ox_ in (-15.0, -5.0, 5.0, 15.0):
            for oz_ in (-15.0, -5.0, 5.0, 15.0):
                acc_ += dem_h(P[far_, 0] + ox_, P[far_, 1] + oz_)
        hd[far_] = acc_ / 16.0 + canopy_lift(P[far_, 0], P[far_, 1])
    hh = corridor_h(P[:, 0], P[:, 1], hd)[0]
    # shallow ditch right outside the verge
    ditch = np.exp(-((dd - (HW[ii] + VERGE + 1.2)) / 0.7) ** 2) * 0.25
    hh -= ditch
    Hh = np.where(K == 1, Hh, hh)
    kd_s, Ys_, Ws_ = side_strip_index()
    if kd_s is not None:            # cut / fill along the side roads (see side_ground)
        Hh = side_ground(P, Hh, K)
    if ROUNDABOUTS:
        for rb in ROUNDABOUTS:
            if rb.get('bridge'): continue
            nk = K != 1
            d = np.hypot(P[nk, 0] - rb['c'][0], P[nk, 1] - rb['c'][1])
            near = d < rb['r'] + 19
            if not near.any(): continue
            rm_, rh_ = roundabout_h(P[nk][near, 0], P[nk][near, 1])
            ddr, iir = road_dist(P[nk][near, 0], P[nk][near, 1])
            href = np.where(rm_, rh_, H[iir] + road_y(HW[iir], HW[iir])) - 0.12
            t_ = np.clip((d[near] - (rb['r'] + 5.0)) / 14.0, 0, 1)
            hv = Hh[nk]; hv[near] = href * (1 - t_) + hv[near] * t_; Hh[nk] = hv
    for rb in ROUNDABOUTS:      # earth fill under / around each ring (raise only): a ring never floats over a void
        cf = rb.get('plane')
        if cf is None or rb.get('pkg') is not None: continue
        nk = K != 1
        d = np.hypot(P[:, 0] - rb['c'][0], P[:, 1] - rb['c'][1])
        m_ = nk & (d < rb['r'] + 40)
        if not m_.any(): continue
        ph = cf[0] * (P[m_, 0] - rb['c'][0]) + cf[1] * (P[m_, 1] - rb['c'][1]) + cf[2] - 0.04
        fill = ph - 0.30 - 0.55 * np.maximum(d[m_] - rb['r'] - 4.2, 0)
        Hh[m_] = np.maximum(Hh[m_], fill)
    # the ground must never poke through the road (AC crashes if an AI ray hits grass instead of asphalt)
    near_r = (dd < HW[ii] + VERGE + 3.0) & (K != 1)
    _nr = np.zeros(len(P), bool)
    for rb in ROUNDABOUTS: _nr |= np.hypot(P[:, 0] - rb['c'][0], P[:, 1] - rb['c'][1]) < rb['r'] + 12
    cap = H[ii] + road_y(HW[ii], HW[ii]) - np.where(BRIDGE_D[ii] & ~_nr, 1.5, 0.25)
    Hh = np.where(near_r, np.minimum(Hh, cap), Hh)
    if any(rb.get('pkg') is not None for rb in ROUNDABOUTS):     # ground under / around the packages
        sp_ = pkg_sdf(P[:, 0], P[:, 1]); m_ = (sp_ < 30.0) & (K != 1)
        if m_.any():
            hp_ = pkg_h(P[m_, 0], P[m_, 1]); sv = sp_[m_]
            Hh[m_] = np.maximum(Hh[m_], hp_ - 0.3 - 0.55 * np.maximum(sv, 0))          # embankment: never a void under the edge
            cap_ = np.where(sv < -0.1, hp_ - 0.25, hp_ - 0.06 + 0.4 * np.maximum(sv - 1.0, 0))   # cut: never above the asphalt
            Hh[m_] = np.minimum(Hh[m_], cap_)
        rd_, ry_, rhw_ = ramp_dist(P[:, 0], P[:, 1]); m_ = (rd_ < rhw_ + 14) & (K != 1)
        if m_.any():
            ex_ = np.maximum(rd_[m_] - rhw_[m_] - 0.3, 0)
            Hh[m_] = np.maximum(Hh[m_], ry_[m_] - 0.3 - 0.6 * ex_)
            Hh[m_] = np.minimum(Hh[m_], ry_[m_] - 0.12 + 0.5 * ex_)
    for rb in ROUNDABOUTS:
        if rb.get('pkg') is not None: continue
        dr_ = np.hypot(P[:, 0] - rb['c'][0], P[:, 1] - rb['c'][1])
        m_ = (dr_ < rb['r'] + 4.5) & (K != 1)
        if m_.any():
            rh_ = roundabout_h(P[m_, 0], P[m_, 1])[1]
            Hh[m_] = np.minimum(Hh[m_], np.where(rh_ == 0, Hh[m_], rh_ - 0.25))
            m2 = (dr_ >= rb['r'] + 4.5) & (dr_ < rb['r'] + 10) & (K != 1)
            if m2.any():
                dd2, ii2 = road_dist(P[m2, 0], P[m2, 1])
                Hh[m2] = np.minimum(Hh[m2], H[ii2] + road_y(HW[ii2], HW[ii2]) - 0.25 + (dr_[m2] - rb['r'] - 4.5) * 0.15)
    if PADS:   # flatten the ground under / around the pads
        inp = in_pads(P[:, 0], P[:, 1], buf=2.0) & (K != 1)
        Hh[inp] = pad_height(P[inp, 0], P[inp, 1]) - 0.08
    tri = Delaunay(P).simplices
    c = P[tri].mean(1)
    def _in_band(q):
        cd, ci = road_dist(q[:, 0], q[:, 1])
        sd = np.sign((q[:, 0] - CX[ci]) * LEFT[ci, 0] + (q[:, 1] - CZ[ci]) * LEFT[ci, 1])
        band = np.where(sd >= 0, side_offset(HW + VERGE, 1)[ci], side_offset(HW + VERGE, -1)[ci])
        return (cd < (band - 0.12)) & ~BRIDGE_D[ci] & ~COVERED[ci]     # under a bridge deck the valley floor stays
    # a triangle is removed if its centre or any edge midpoint lies on the carriageway (long triangles spanning the road)
    tp2 = P[tri]
    inside = _in_band(c)
    for a_, b_ in ((0, 1), (1, 2), (2, 0)):
        inside |= _in_band((tp2[:, a_] + tp2[:, b_]) / 2)
    for rb in ROUNDABOUTS:
        if rb.get('pkg') is not None:           # the package asphalt covers it (island excluded)
            Ri_ = rb['pkg']['Ri']
            inside |= (pkg_sdf(c[:, 0], c[:, 1]) < -0.25) & (np.hypot(c[:, 0] - rb['c'][0], c[:, 1] - rb['c'][1]) > Ri_ + 0.25)
            for q in [(tp2[:, a_] + tp2[:, b_]) / 2 for a_, b_ in ((0, 1), (1, 2), (2, 0))]:
                inside |= (pkg_sdf(q[:, 0], q[:, 1]) < -0.6) & (np.hypot(q[:, 0] - rb['c'][0], q[:, 1] - rb['c'][1]) > Ri_ + 0.3)
            continue
        inside &= np.hypot(c[:, 0] - rb['c'][0], c[:, 1] - rb['c'][1]) > rb['r'] + 7.0
        dq = np.hypot(c[:, 0] - rb['c'][0], c[:, 1] - rb['c'][1])
        inside |= (dq > rb['r'] - 3.5) & (dq < rb['r'] + 3.5)           # the ring carriageway covers it
        for q in [(tp2[:, a_] + tp2[:, b_]) / 2 for a_, b_ in ((0, 1), (1, 2), (2, 0))]:
            dq = np.hypot(q[:, 0] - rb['c'][0], q[:, 1] - rb['c'][1])
            inside |= (dq > rb['r'] - 3.0) & (dq < rb['r'] + 3.0)       # long slivers across the ring
    if kd_s is not None:            # the side road surface covers the ground under it: inside its real outline only
        Eside = np.full(len(P), 99.0); cs_ = _side_rows(); kn_ = np.where(kd_s.query(P, distance_upper_bound=9.0)[0] < 9)[0]
        for a_ in np.array_split(kn_, len(kn_) // 50000 + 1): Eside[a_] = _side_eval(cs_, kd_s, P[a_])[3].min(1)
        from matplotlib.path import Path as _MPath           # (not around its ends: no hole in a junction corner)
        for st in SIDE_STRIPS:
            if st['bridge']: continue
            if len(st['q']) < 2: continue
            poly_ = np.r_[st['q'] + st['lf'] * np.maximum(st['wl'] - 0.3, 0.2)[:, None], (st['q'] - st['lf'] * np.maximum(st['wr'] - 0.3, 0.2)[:, None])[::-1]]
            lo_, hi_ = poly_.min(0), poly_.max(0)
            cand_ = np.where((c[:, 0] >= lo_[0]) & (c[:, 0] <= hi_[0]) & (c[:, 1] >= lo_[1]) & (c[:, 1] <= hi_[1]))[0]
            if len(cand_): cand_ = cand_[_MPath(poly_).contains_points(c[cand_])]; inside[cand_[Eside[tri[cand_]].max(1) < 0.7]] = True
    global GROUND_CUT
    GROUND_CUT = (P, Hh, tri[inside])
    tri = tri[~inside]
    # remove slivers spanning both sides of road (long edges over road)
    P3 = np.c_[P[:, 0], Hh, P[:, 1]]
    global TERRAIN_INTERP
    TERRAIN_INTERP = LinearNDInterpolator(P, Hh)
    LU = landuse_raster(P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max())
    c = P[tri].mean(1)
    I = orient_up(P3, tri.reshape(-1))
    N = vnormals(P3, I)
    tri = I.reshape(-1, 3)
    # rock on steep slopes and on cuttings above the road
    tp = P3[tri]; fn = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-12
    ny = np.abs(fn[:, 1])
    ccd, cci = road_dist(c[:, 0], c[:, 1])
    above = tp[:, :, 1].mean(1) - H[cci] > 1.2
    rock = (ny < 0.60) | ((ny < 0.80) & above & (ccd < 22))
    def spread(m):                  # share of rock around every triangle (mean of its corners)
        w = np.zeros(len(P3)); t = np.zeros(len(P3))
        for q in range(3): np.add.at(w, tri[:, q], m.astype(float)); np.add.at(t, tri[:, q], 1.0)
        return (w / np.maximum(t, 1))[tri].mean(1)
    for _ in range(2): rock = spread(rock) > 0.45          # outcrops, not single triangles
    kd_s, _, Ws_ = side_strip_index()
    if kd_s is not None:            # a low cut / fill along a side road is a grass bank, not a rock patch
        dsr_, isr_ = kd_s.query(c, distance_upper_bound=40.0)
        near_ = np.isfinite(dsr_) & (dsr_ < Ws_[np.minimum(isr_, len(Ws_) - 1)] + 10.0)
        low_ = (tp[:, :, 1].max(1) - tp[:, :, 1].min(1)) < 2.5
        rock &= ~(near_ & low_)
    # mountain sides away from the roads: the real satellite photo instead of tiled grass (ragged limit, no visible line)
    dn_ = near_dist(c[:, 0], c[:, 1]); far_ = dn_ > PHOTO_FROM + 120 * np.sin(c[:, 0] / 61.0) * np.cos(c[:, 1] / 47.0)
    ftile = far_tile(c[:, 0], c[:, 1])
    global ROCK_TRIS
    ROCK_TRIS = (tp[rock].mean(1), ccd[rock], fn[rock])
    parts = [('far%d' % k, P3, N, tri[far_ & (ftile == k)]) for k in np.unique(ftile[far_])]
    # what grows where is a set of smooth fields on the ground, and the triangles are cut along their contour lines: woods, rock and
    # lighter / darker grass meet along soft curves, never along the saw teeth of the triangles
    w_ = np.zeros(len(P3)); t_ = np.zeros(len(P3))
    for q in range(3): np.add.at(w_, tri[:, q], rock.astype(float)); np.add.at(t_, tri[:, q], 1.0)
    fr_ = w_ / np.maximum(t_, 1); A = np.c_[P3, N, fr_, field_at((LU[0] == 1).astype(np.float32), 2.6, LU[1], P[:, 0], P[:, 1]), sat_smooth(P[:, 0], P[:, 1])]
    tr = tri[~far_]; open_ = (A[tr, 7].mean(1) < 0.4) & (A[tr, 6].mean(1) < 0.3); q_ = np.percentile(A[tr[open_], 8] if open_.any() else A[:, 8], (14, 36, 64, 86)); lab = np.zeros((len(tr), 8), bool)
    for k, (col, lev) in enumerate(((6, 0.25), (6, 0.62), (7, 0.38), (7, 0.62), *((8, v) for v in q_))):
        ok = np.ones(len(tr), bool) if k < 2 else ~lab[:, 1] if k < 4 else ~lab[:, 1] & ~lab[:, 3]
        A, tr, par, up = cut_field(A, tr, A[:, col] - lev, ok); lab = lab[par]; lab[:, k] = up
    P4, N4 = A[:, :3], A[:, 3:6] / np.maximum(np.linalg.norm(A[:, 3:6], axis=1, keepdims=True), 1e-9); f4 = np.cross(P4[tr[:, 1]] - P4[tr[:, 0]], P4[tr[:, 2]] - P4[tr[:, 0]]); ny4 = np.abs(f4[:, 1]) / (np.linalg.norm(f4, axis=1) + 1e-12)
    tone = np.array(GRASS_TONES)[lab[:, 4:].sum(1)]           # from the darkest to the lightest
    mt = np.where(lab[:, 1], np.where(ny4 > 0.62, 'rock#', 'rock'), np.where(lab[:, 0], 'rock_mix', np.where(lab[:, 3], 'forest_floor', np.where(lab[:, 2], 'forest_mix', tone))))
    parts += [(m_, P4, N4, tr[mt == m_]) for m_ in np.unique(mt)]
    cnt = 0
    for mname, Pm, Nm, sel in parts:
        for used, inv in chunk_by_xy(Pm, sel.reshape(-1), 300.0):
            pp = Pm[used]; uv = pp[:, [0, 2]] / 14.0
            if mname.startswith('far'): uv = far_uv(pp[:, 0], pp[:, 2], int(mname[3:]))
            if mname == 'rock#': uv = pp[:, [0, 2]] / 6.0       # leaning faces from above
            if mname == 'rock': uv = np.c_[(pp[:, 0] + pp[:, 2]) * 0.7 / 6.0, -pp[:, 1] / 6.0]      # vertical faces: u along the ground, v with height
            add_node('1GRASS_T_%s_%03d' % (mname.rstrip('#').upper(), cnt), pp, Nm[used], uv, inv, mname.rstrip('#'))
            cnt += 1
    print('ground: %d triangles, %d after the contour lines' % (len(tri), sum(len(q) for *_, q in parts)))
    print('terrain points', len(P), 'tris', len(tri))
    build_under_layer(P)
    return LU, P, Hh


def fill_ground():
    """open world: cars leave the road anywhere. The triangles of ground taken away under the roads are put back, just under the asphalt,
    where a slit was left beside it (no surface at all under a wheel)"""
    P, h, tri = GROUND_CUT; T_ = np.c_[P[:, 0], h, P[:, 1]][tri]; b = np.array([[i + 1 / 3, j + 1 / 3] for i in range(6) for j in range(6 - i)]) / 6; b = np.c_[b, 1 - b.sum(1)]
    V = np.einsum('kc,tcd->tkd', b, T_); R = Rays(np.concatenate([n.mesh.pos[n.mesh.idx.reshape(-1, 3)].astype(float) for n in NODES_OUT if n.name.startswith(('1ROAD', '1DIRT', '1GRASS'))]), None); R.kind = np.zeros(len(R.T), int)
    y, k = R.top(V[..., 0].ravel(), V[..., 2].ravel()); y, k = y.reshape(V.shape[:2]), k.reshape(V.shape[:2]); sel = (k < 0).any(1)
    edge = []                       # the thin ones: a point every 30 cm along the edges of the side roads, 4 and 12 cm outside
    for st in SIDE_STRIPS:
        s_ = np.arange(st['sl'][0], st['sl'][-1], 0.3); at = lambda a_: np.c_[np.interp(s_, st['sl'], a_[:, 0]), np.interp(s_, st['sl'], a_[:, 1])]
        if not st['bridge']: edge += [at(st['q'] + st['lf'] * (w_ * sg)[:, None]) + at(st['lf']) * o * sg for w_, sg in ((st['wl'], 1), (st['wr'], -1)) for o in (0.04, 0.12)]
    if edge: E = np.concatenate(edge); E = E[R.top(E[:, 0], E[:, 1])[1] < 0]; C_ = Rays(T_, None); sel[np.concatenate([C_.hits(e[:, 0], e[:, 1])[1] for e in np.array_split(E, len(E) // 40000 + 1)])] = True
    low = np.maximum(np.where(k >= 0, V[..., 1] - np.where(k >= 0, y, 0) + 0.03, 0.04).max(1), 0.04); sel &= low < 0.6          # (more: two roads one above the other)
    if not sel.any(): return
    Q = (T_[sel] - np.array([0, 1.0, 0]) * low[sel][:, None, None]).reshape(-1, 3); I = orient_up(Q, np.arange(len(Q)))
    for c, (used, inv) in enumerate(chunk_by_xy(Q, I, 450.0)): add_node('1GRASS_FILL_%03d' % c, Q[used], vnormals(Q[used], inv), Q[used][:, [0, 2]] / 14.0, inv, 'grass')
    print('zone: slits beside the roads closed with %d triangles' % sel.sum())


def terrain_h(X, Z):
    h = TERRAIN_INTERP(np.c_[X, Z])
    bad = np.isnan(h)
    if bad.any(): h[bad] = dem_h(np.asarray(X)[bad], np.asarray(Z)[bad])
    return h


# ============================================================== far terrain (horizon)
def build_far():
    fp = os.path.join(DATA, 'far.npz')
    if not os.path.exists(fp): print('no far DEM, skipping'); return
    f = np.load(fp); Z_, la, lo = f['Z'], f['lats'], f['lons']
    X, Zc = to_xz(la[:, None] * np.ones((1, len(lo))), lo[None, :] * np.ones((len(la), 1)))
    nj, ni = Z_.shape
    P = np.c_[X.ravel(), Z_.ravel() - 1.5, Zc.ravel()].astype(float)
    ex0, ex1, ez0, ez1 = tin_extent()
    step = max(np.diff(X[0]).max(), -np.diff(Zc[:, 0]).min())
    # GLO-30 is a surface model (tree tops), TINITALY the bare ground: meet at the border of the detailed terrain and
    # let the difference fade out over 900 m
    bx, bz = np.clip(P[:, 0], ex0 + 30, ex1 - 30), np.clip(P[:, 2], ez0 + 30, ez1 - 30)
    db = np.hypot(P[:, 0] - bx, P[:, 2] - bz); nr = (db > 0) & (db < 900)
    df = dem_h(bx[nr], bz[nr]) + canopy_lift(bx[nr], bz[nr]) - _dem_i(np.c_[-bz[nr], bx[nr]])
    df = np.where(np.abs(df) < 60, df, 0.0)      # (no TINITALY data: abroad, sea)
    P[nr, 1] += df * np.cos(db[nr] / 900 * np.pi / 2) ** 2
    # inside: a strip under the border of the detailed terrain, then nothing
    inn = db == 0; P[inn, 1] = dem_h(P[inn, 0], P[inn, 2]) - 4.0
    m = step * 1.5
    deep = (P[:, 0] > ex0 + m) & (P[:, 0] < ex1 - m) & (P[:, 2] > ez0 + m) & (P[:, 2] < ez1 - m)
    I = strip_tris(nj, ni).reshape(-1, 3)
    I = orient_up(P, I[~deep[I].all(1)].reshape(-1)); P[deep, 1] -= 26.0
    N = vnormals(P, I)
    t_ = I.reshape(-1, 3); c = P[t_].mean(1); ft = far_tile(c[:, 0], c[:, 2]); n_ = 0
    for k in range(4 + NEAR_K ** 2):
        sel = t_[ft == k]
        if not len(sel): continue
        for used, inv in chunk_by_xy(P, sel.reshape(-1), 5000.0):
            add_node('FAR_TERRAIN_%03d' % n_, P[used], N[used], far_uv(P[used, 0], P[used, 2], k), inv, 'far%d' % k, cast_shadows=False); n_ += 1
    print('mountains: %d x %d points every %.0f m, %d triangles' % (nj, ni, step, len(t_)))


def build_under_layer(P):
    """safety ground 0.8-2 m under the detailed terrain: any crack or missing triangle shows grass, never the sky"""
    from scipy.ndimage import minimum_filter
    step = 8.0
    x0, x1, z0, z1 = P[:, 0].min(), P[:, 0].max(), P[:, 1].min(), P[:, 1].max()
    xs = np.arange(x0, x1 + step, step); zs = np.arange(z0, z1 + step, step)
    gx, gz = np.meshgrid(xs, zs)
    near = near_dist(gx.ravel(), gz.ravel()).reshape(gx.shape) < 420
    near = binary_dilation_(near, 2)
    h = np.full(gx.shape, np.nan)
    h[near] = TERRAIN_INTERP(gx[near], gz[near])
    valid = ~np.isnan(h)
    hf = np.where(valid, h, 1e9)
    hmin = minimum_filter(hf, size=3, mode='nearest')            # below the lowest neighbour: never pokes through
    hu = np.where(valid, np.minimum(hmin, h) - 0.8, np.nan)
    nz, nx = gx.shape
    idx = np.arange(nz * nx).reshape(nz, nx)
    q = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    a = idx[:-1, :-1][q]; b = idx[:-1, 1:][q]; c = idx[1:, 1:][q]; d = idx[1:, :-1][q]
    I = np.c_[a, b, c, a, c, d].reshape(-1)
    Pu = np.c_[gx.ravel(), np.nan_to_num(hu.ravel()), gz.ravel()]
    I = orient_up(Pu, I)
    k = 0
    for used, inv in chunk_by_xy(Pu, I, 300.0):
        add_node('GRASS_UNDER_%03d' % k, Pu[used], np.tile([0, 1.0, 0], (len(used), 1)), np.c_[Pu[used, 0] / 14, Pu[used, 2] / 14], inv, 'grass_dk',
                 cast_shadows=False)
        k += 1
    print('under layer: %d quads' % q.sum())


def binary_dilation_(m, it):
    from scipy.ndimage import binary_dilation
    return binary_dilation(m, iterations=it)


# ============================================================== trees
TREE_ATLAS = os.path.join(ROOT, 'data', 'tree_atlas') if CFG.get('kunos_trees') else os.path.join(APP, 'assets', 'tree_atlas'); ATLAS_EXT = '.png' if CFG.get('kunos_trees') else '.webp'


def road_profile_num(v):
    """'12', '12 m', '12,5' -> number or None"""
    try: return float(str(v).lower().replace('m', '').replace(',', '.').strip())
    except ValueError: return None


_LEAF = None
def leaf_at(X, Z):
    """leaf type of the wood mapped in OSM: 0 unknown, 1 broadleaved, 2 needleleaved, 3 mixed"""
    global _LEAF
    if _LEAF is None:
        x0, x1, z0, z1 = tin_extent(); res = 5.0; im = Image.new('L', (int((x1 - x0) / res) + 1, int((z1 - z0) / res) + 1), 0); d = ImageDraw.Draw(im)
        for w in WAYS.values():
            c = {'broadleaved': 1, 'needleleaved': 2, 'mixed': 3}.get(w['tags'].get('leaf_type')); ns = [n for n in w['nodes'] if n in NODES]
            if c and len(ns) > 3 and ns[0] == ns[-1]: d.polygon([((x - x0) / res, (z - z0) / res) for x, z in map(node_xz, ns)], fill=c)
        _LEAF = (np.asarray(im), x0, z0, res)
    im, x0, z0, res = _LEAF
    return im[np.clip(((np.asarray(Z) - z0) / res).astype(int), 0, im.shape[0] - 1), np.clip(((np.asarray(X) - x0) / res).astype(int), 0, im.shape[1] - 1)]


def build_trees(LU):
    items = []   # (x, z, h, slot, kind)  slot: 0 oak 1 robinia 2 poplar 3 cypress ; kind 0 tree 1 bush
    ex0, ex1, ez0, ez1 = tin_extent()
    for spacing, rmin, rmax in ((4.5, 0, 120), (7.5, 120, 380), (16.0, 380, 1100)):
        bx0, bx1, bz0, bz1 = scene_bbox(rmax)
        xs = np.arange(max(bx0, ex0), min(bx1, ex1), spacing)
        zs = np.arange(max(bz0, ez0), min(bz1, ez1), spacing)
        gx, gz = np.meshgrid(xs, zs); gx = gx.ravel() + rng.uniform(-0.45, 0.45, gx.size) * spacing; gz = gz.ravel() + rng.uniform(-0.45, 0.45, gz.size) * spacing
        dd, ii = road_dist(gx, gz); dn = np.minimum(dd, extra_dist(gx, gz))
        m = (dn >= rmin) & (dn < rmax) & (dd > HW[ii] + VERGE + 2.2) & (extra_dist(gx, gz) > 6.0)
        lu = lu_at(LU, gx, gz)
        f = m & (lu == 1)
        iso = m & (lu != 1) & (lu != 2) & (lu != 4) & (rng.random(gx.size) < 0.045 * (spacing / 4.5) ** 2 * 0.5)
        gardens = m & (lu == 4) & (rng.random(gx.size) < 0.03 * (spacing / 4.5) ** 2)
        for sel, kind in ((f, 'forest'), (iso, 'iso'), (gardens, 'garden')):
            n = sel.sum()
            if kind == 'forest':
                slot = rng.choice([0, 1, 2], n, p=[0.55, 0.35, 0.10]); h = rng.uniform(11, 20, n)
            elif kind == 'iso':
                slot = rng.choice([0, 1, 2, 3], n, p=[0.40, 0.20, 0.15, 0.25]); h = rng.uniform(7, 16, n)
            else:
                slot = rng.choice([0, 1, 3], n, p=[0.35, 0.25, 0.40]); h = rng.uniform(5, 12, n)
            h = np.where(slot == 3, h * 1.1, h)
            items.append(np.c_[gx[sel], gz[sel], h, slot, np.zeros(n)])
    if CANOPY is not None:
        # position and height of the real trees: in the woods the grid above, dropped in the gaps, with the height measured there;
        # outside the woods every single crown of the map (the top pixel of an 8 m window)
        from scipy.ndimage import maximum_filter
        B_ = np.concatenate([a_ for a_ in items[0::3]]); ct = canopy_at(B_[:, 0], B_[:, 1]); B_[:, 2] = np.clip(ct * rng.uniform(0.88, 1.08, len(B_)), 3.5, 42); items = [B_[ct >= 3]]
        x0_, x1_, z0_, z1_ = scene_bbox(420); lon = np.array([x0_, x1_]); qx, qy = _canopy_px(np.array([x0_, x1_]), np.array([z0_, z1_])); a0, a1, b0, b1 = max(int(qx[0]), 0), int(qx[1]) + 1, max(int(qy[0]), 0), int(qy[1]) + 1
        C_ = CANOPY[b0:b1, a0:a1]; J, I_ = np.where((C_ == maximum_filter(C_, 5)) & (C_ >= 3.5)); o_ = rng.permutation(len(J)); J, I_ = J[o_], I_[o_]
        lo_ = (I_ + a0 + _CX0 + 0.5) / _CN * 360 - 180; la_ = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (J + b0 + _CY0 + 0.5) / _CN)))); tx, tz = to_xz(la_, lo_)
        dd, ii = road_dist(tx, tz); dn = np.minimum(dd, extra_dist(tx, tz)); m = (dn < 400) & (lu_at(LU, tx, tz) != 1) & (dd > HW[ii] + VERGE + 1.5); tx, tz, ch = tx[m], tz[m], C_[J, I_][m]
        kd_t = cKDTree(np.c_[tx, tz]); pr = kd_t.query_pairs(4.5, output_type='ndarray'); keep = np.ones(len(tx), bool)      # a flat top gives several equal pixels
        keep[pr[:, 1]] = False; tx, tz, ch = tx[keep], tz[keep], ch[keep]; n = len(tx); slot = rng.choice([0, 1, 2, 3], n, p=[0.5, 0.3, 0.12, 0.08])
        items.append(np.c_[tx, tz, np.clip(ch * rng.uniform(0.95, 1.1, n), 3, 42), slot, np.zeros(n)]); print('trees from the canopy map: %d in the woods, %d single ones' % (len(items[0]), n))
    # undergrowth / bushes along forest edges near the road
    idx = np.arange(0, NS, 2)
    for side in (1, -1):
        for rep in range(2):
            o = (side_offset(HW + VERGE, side)[idx] + rng.uniform(2.2, 7, len(idx))) * side
            bx = CX[idx] + LEFT[idx, 0] * o; bz = CZ[idx] + LEFT[idx, 1] * o
            lu = lu_at(LU, bx, bz); sel = (lu == 1) & (rng.random(len(idx)) < 0.7)
            dd, ii = road_dist(bx, bz); sel &= dd > HW[ii] + VERGE + 1.8
            n = sel.sum()
            items.append(np.c_[bx[sel], bz[sel], rng.uniform(1.6, 3.5, n), rng.choice([0, 1], n), np.ones(n)])
    # trees mapped one by one in OSM
    tp = [(node_xz(k), t) for k, t in POI.items() if t.get('natural') == 'tree' and k in NODES]
    if tp:
        q = np.array([a_ for a_, _ in tp]); near = near_dist(q[:, 0], q[:, 1]) < 600
        hs = np.array([road_profile_num(t.get('height')) or 0 for _, t in tp]); nl = np.array([t.get('leaf_type') == 'needleleaved' for _, t in tp])
        hs = np.where((hs >= 2) & (hs <= 45), hs, np.where(nl, rng.uniform(10, 18, len(q)), rng.uniform(6, 12, len(q))))
        items.append(np.c_[q, hs, np.where(nl, 5, 4), np.zeros(len(q))][near]); print('single trees from OSM', near.sum())
    A = np.concatenate(items)
    if any(rb.get('pkg') is not None for rb in ROUNDABOUTS):     # no trees on a roundabout (island, asphalt, edges) or on its ramps
        A = A[(pkg_sdf(A[:, 0], A[:, 1]) > 3.0) & (ramp_dist(A[:, 0], A[:, 1])[0] > 6.0)]
    kd_s, _, Ws_ = side_strip_index()
    if kd_s is not None:            # no trees on the side roads either
        ds_, is_ = kd_s.query(A[:, :2], distance_upper_bound=30.0)
        A = A[~(np.isfinite(ds_) & (ds_ < Ws_[np.minimum(is_, len(Ws_) - 1)] + 1.8))]
    bm, bx_, bz_ = building_mask(); A = A[bm[np.clip((A[:, 1] - bz_).astype(int), 0, bm.shape[0] - 1), np.clip((A[:, 0] - bx_).astype(int), 0, bm.shape[1] - 1)] == 0]      # none inside a house
    Y = terrain_h(A[:, 0], A[:, 1])
    n = len(A); print('trees', n)
    SPR = json.load(open(TREE_ATLAS + '.json')); kinds = np.array([s_['kind'] for s_ in SPR])
    of = lambda *k: next((np.where(kinds == q_)[0] for q_ in k if (kinds == q_).any()), np.arange(len(SPR)))
    broad, fir, pine, bush = of('broad'), of('conifer', 'broad'), of('pine', 'conifer', 'broad'), of('bush', 'broad')
    # species: the leaf type mapped in OSM, otherwise the altitude (beech / oak below, spruce above; lower in the Alps than in the south)
    lt = leaf_at(A[:, 0], A[:, 1]); y0_ = 750 + 90 * np.clip(46 - LAT0, 0, 8)
    pc = np.clip((Y - y0_) / 700 + 0.12, 0.04, 0.96); pc = np.where(lt == 1, 0.03, np.where(lt == 2, 0.97, np.where(lt == 3, 0.5, pc)))
    patch = 0.5 + 0.5 * np.sin(A[:, 0] / 37.0) * np.cos(A[:, 1] / 43.0)         # groups of the same species, not salt and pepper
    con = 0.55 * rng.random(n) + 0.45 * patch < pc
    con = np.where(A[:, 3] == 4, False, np.where(A[:, 3] == 5, True, con)) & (A[:, 4] == 0)
    isp = con & (rng.random(n) < np.where(Y > y0_ + 150, 0.22, 0.45))
    spr = np.where(con, np.where(isp, rng.choice(pine, n), rng.choice(fir, n)), rng.choice(broad, n))
    spr = np.where((A[:, 4] == 1) | ((A[:, 2] < 4) & ~con), rng.choice(bush, n), spr)
    if CANOPY is None: A[:, 2] *= np.where(con & (A[:, 3] < 4), np.where(isp, 1.15, 1.4), 1.0)      # spruces are the tallest trees of the forest
    print('trees: %d broadleaved, %d spruce / fir, %d pine, %d bushes' % ((~con & (A[:, 4] == 0)).sum(), (con & ~isp).sum(), isp.sum(), (A[:, 4] == 1).sum()))
    UVR = np.array([SPR[i]['uv'] for i in spr]); ASP = np.array([SPR[i]['asp'] for i in spr])
    ASP = np.where(con, ASP * 0.80, ASP) * rng.uniform(0.90, 1.12, n)
    widthf = ASP / 2 * 0.95
    # keep crowns off the carriageway: push trees away so the crown edge stays >= 0.5 m outside the verge
    crown = widthf * A[:, 2] * 0.85
    dd0, ii0 = road_dist(A[:, 0], A[:, 1])
    need = HW[ii0] + VERGE + 0.5 + crown
    push = dd0 < need
    if push.any():
        cxp = CX[ii0[push]]; czp = CZ[ii0[push]]
        dx_ = A[push, 0] - cxp; dz_ = A[push, 1] - czp; ln_ = np.hypot(dx_, dz_) + 1e-6
        A[push, 0] = cxp + dx_ / ln_ * need[push]; A[push, 1] = czp + dz_ / ln_ * need[push]
        # pushed trees must not land on another part of the road (hairpins)
        dd1, ii1 = road_dist(A[:, 0], A[:, 1])
        keep = dd1 >= HW[ii1] + VERGE + 0.5 + crown * 0.6
        A, spr, UVR, ASP, widthf = A[keep], spr[keep], UVR[keep], ASP[keep], widthf[keep]
        n = len(A)
    if ZONE:                         # nor on the side roads: here they are as important as the course
        keep = side_out(A[:, :2]) > 0.5 + widthf * A[:, 2] * 0.5; A, spr, UVR, ASP, widthf = A[keep], spr[keep], UVR[keep], ASP[keep], widthf[keep]; n = len(A)
    Y = terrain_h(A[:, 0], A[:, 1])
    print('trees after crown clearance', n)
    rot = rng.uniform(0, math.pi, n)
    Ps, UVs = [], []
    for q in range(3):
        a = rot + q * math.pi / 3
        hw_ = widthf * A[:, 2]
        dx = np.cos(a) * hw_; dz = np.sin(a) * hw_
        sink = np.where(A[:, 4] == 1, 0.15, 0.4)
        y0 = Y - sink; y1 = Y + A[:, 2]
        u0 = UVR[:, 0]; u1 = UVR[:, 2]
        v0 = UVR[:, 1]
        P = np.stack([np.c_[A[:, 0] - dx, y0, A[:, 1] - dz], np.c_[A[:, 0] + dx, y0, A[:, 1] + dz],
                      np.c_[A[:, 0] + dx, y1, A[:, 1] + dz], np.c_[A[:, 0] - dx, y1, A[:, 1] - dz]], 1)
        vb = UVR[:, 3]
        UV = np.stack([np.c_[u0, vb], np.c_[u1, vb], np.c_[u1, v0], np.c_[u0, v0]], 1)
        Ps.append(P); UVs.append(UV)
    P = np.concatenate(Ps, 1); UV = np.concatenate(UVs, 1)
    out = P.copy(); out[..., 1] = 0; out[..., 0] -= A[:, None, 0]; out[..., 2] -= A[:, None, 1]
    ln = np.linalg.norm(out, axis=2, keepdims=True) + 1e-6
    Nn = out / ln * 0.55; Nn[..., 1] = 0.8 + (P[..., 1] - Y[:, None]) / np.maximum(A[:, None, 2], 1) * 0.3
    Nn /= np.linalg.norm(Nn, axis=2, keepdims=True)
    quad = np.array([0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2])
    dd, ii = road_dist(A[:, 0], A[:, 1]); y_road = H[ii]
    if ZONE: dd, y_road = near_dist(A[:, 0], A[:, 1]), road_under(A[:, 0], A[:, 1])
    key = (np.floor(A[:, 0] / 220).astype(int) * 1000 + np.floor(A[:, 1] / 220).astype(int))
    cnt = 0
    for k in np.unique(key):
        sel = np.where(key == k)[0]
        far = dd[sel].min() > 500
        for part in np.array_split(sel, max(1, int(math.ceil(len(sel) * 12 / 60000)))):
            m_ = len(part)
            Pp = P[part].reshape(-1, 3); UVp = UV[part].reshape(-1, 2); Np = Nn[part].reshape(-1, 3)
            I = (np.arange(m_ * 3)[:, None] * 4 + quad[None, :]).reshape(-1)
            add_node('TREES_%03d' % cnt, Pp, Np, UVp, I, 'trees', cast_shadows=not far, lod_out=2500.0)
            cnt += 1
    # the crowns of the broadleaved trees seen from above (hillsides and hairpins look down on the woods): one level quad each
    tops = np.where(kinds == 'top')[0]
    if len(tops):
        q_ = np.where((kinds[spr] == 'broad') & (dd < 700) & (A[:, 2] > 4) & (Y + A[:, 2] * 0.66 < y_road + 4))[0]; r_ = widthf[q_] * A[q_, 2] * 0.92; yq = Y[q_] + A[q_, 2] * 0.66; an = rng.uniform(0, 2 * math.pi, len(q_)); tu = np.array([SPR[i]['uv'] for i in rng.choice(tops, len(q_))])
        Pt = np.stack([np.c_[A[q_, 0] + r_ * 1.414 * np.cos(an + k_ * math.pi / 2), yq + r_ * 0.10 * np.cos(an * 3 + k_), A[q_, 1] + r_ * 1.414 * np.sin(an + k_ * math.pi / 2)] for k_ in range(4)], 1)
        Ut = np.stack([tu[:, [0, 1]], tu[:, [2, 1]], tu[:, [2, 3]], tu[:, [0, 3]]], 1); c4 = 0
        for k_ in np.unique(key[q_]):
            s_ = np.where(key[q_] == k_)[0]
            for part in np.array_split(s_, max(1, int(math.ceil(len(s_) * 4 / 60000)))):
                I = (np.arange(len(part))[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2])[None, :]).reshape(-1)
                add_node('TREETOPS_%03d' % c4, Pt[part].reshape(-1, 3), np.tile([0.0, 1.0, 0.0], (len(part) * 4, 1)), Ut[part].reshape(-1, 2), I, 'trees', cast_shadows=dd[q_[part]].min() < 200, lod_out=1500.0); c4 += 1
    # baked soft shadows on the ground (real-time shadows in AC only reach a few tens of metres)
    sel = np.where((dd < 260) & (A[:, 4] == 0))[0][:0]     # disabled
    sun = np.array([0.45, -0.75])                        # shadow cast direction (x, z), matches lighting.ini sun
    mb = MB(); cnt = 0
    for part in np.array_split(sel, max(1, int(math.ceil(len(sel) * 4 / 50000)))):
        m_ = len(part)
        r_ = widthf[part] * A[part, 2] * 1.05
        cxs = A[part, 0] + sun[0] * A[part, 2] * 0.25; czs = A[part, 1] + sun[1] * A[part, 2] * 0.25
        corners = np.stack([np.c_[cxs - r_, czs - r_], np.c_[cxs + r_, czs - r_], np.c_[cxs + r_, czs + r_], np.c_[cxs - r_, czs + r_]], 1)
        cdd, cii = road_dist(corners[..., 0].ravel(), corners[..., 1].ravel())
        okq = (cdd > HW[cii] + VERGE + 0.4).reshape(m_, 4).all(1)
        corners = corners[okq]; m_ = len(corners)
        if m_ == 0: continue
        cy = terrain_h(corners[..., 0].ravel(), corners[..., 1].ravel()).reshape(m_, 4) + 0.06
        # don't paint shadows on the road surface (it's drawn separately and would z-fight)
        P = np.stack([corners[..., 0], cy, corners[..., 1]], -1).reshape(-1, 3)
        UVs = np.tile(np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float), (m_, 1))
        I = (np.arange(m_)[:, None] * 4 + np.array([0, 2, 1, 0, 3, 2])[None, :]).reshape(-1)
        I = orient_up(P, I)
        NODES_OUT.append(kn5.Node('TREE_SHADOWS_%02d' % cnt, mesh=kn5.Mesh(P, np.tile([0, 1, 0], (len(P), 1)), UVs, I, 'tree_shadow',
                                                                             cast_shadows=False, transparent=True, lod_out=600.0)))
        cnt += 1


# ============================================================== vineyards
def build_vines(LU):
    from matplotlib.path import Path as MPath
    rows_P = []
    for wid, w in WAYS.items():
        t = w['tags']
        if t.get('landuse') != 'vineyard': continue
        ns = [n for n in w['nodes'] if n in NODES]
        if len(ns) < 4: continue
        poly = np.array([node_xz(n) for n in ns])
        cen = poly.mean(0)
        if near_dist([cen[0]], [cen[1]])[0] > 600: continue
        # rows follow the contour lines on slopes (girapoggio), else the long axis of the plot
        e = 8.0
        gx = (dem_h([cen[0] + e], [cen[1]]) - dem_h([cen[0] - e], [cen[1]]))[0] / (2 * e)
        gz = (dem_h([cen[0]], [cen[1] + e]) - dem_h([cen[0]], [cen[1] - e]))[0] / (2 * e)
        c = poly - cen
        if math.hypot(gx, gz) > 0.07:
            ax = np.array([-gz, gx]) / math.hypot(gx, gz)
        else:
            u, s_, vt = np.linalg.svd(c, full_matrices=False); ax = vt[0]
        pe = np.array([-ax[1], ax[0]])
        proj_a = c @ ax; proj_p = c @ pe
        mp = MPath(poly)
        for off in np.arange(proj_p.min() + 1.3, proj_p.max() - 1.0, 2.7):
            ts = np.arange(proj_a.min(), proj_a.max(), 2.0)
            pts = cen + np.outer(ts, ax) + off * pe
            inside = mp.contains_points(pts)
            dd, ii = road_dist(pts[:, 0], pts[:, 1]); inside &= dd > HW[ii] + VERGE + 2.5
            if ZONE and inside.any(): inside[inside] = side_out(pts[inside]) > 1.8
            k = 0
            while k < len(pts):
                if not inside[k]: k += 1; continue
                e_ = k
                while e_ + 1 < len(pts) and inside[e_ + 1]: e_ += 1
                if e_ > k: rows_P.append(pts[k:e_ + 1])
                k = e_ + 1
    if not rows_P: return
    allP = []; allUV = []; allI = []; allN = []; nv = 0; cnt = 0
    def flush():
        nonlocal allP, allUV, allI, allN, nv, cnt
        if not allP: return
        add_node('VINES_%03d' % cnt, np.concatenate(allP), np.concatenate(allN), np.concatenate(allUV), np.concatenate(allI), 'vines', lod_out=1500.0)
        cnt += 1; allP = []; allUV = []; allI = []; allN = []; nv = 0
    for seg in rows_P:
        y = terrain_h(seg[:, 0], seg[:, 1])
        n = len(seg)
        P = np.concatenate([np.c_[seg[:, 0], y - 0.08, seg[:, 1]], np.c_[seg[:, 0], y + 2.02, seg[:, 1]]])
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))] / 6.0
        UV = np.r_[np.c_[L, np.ones(n)], np.c_[L, np.zeros(n)]]
        tg = np.gradient(seg, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
        nrm = np.c_[tg[:, 1], np.full(n, 0.9), -tg[:, 0]]; nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        I = []
        for k in range(n - 1):
            a, b, c_, d_ = k, k + 1, n + k, n + k + 1
            I += [a, b, d_, a, d_, c_, a, d_, b, a, c_, d_]
        allP.append(P); allUV.append(UV); allN.append(np.r_[nrm, nrm]); allI.append(np.array(I) + nv); nv += len(P)
        if nv > 55000: flush()
    flush()
    print('vine rows', len(rows_P))


def build_pads():
    from matplotlib.path import Path as MPath
    for k_, (kind, poly) in enumerate(PADS):
        mp = MPath(poly)
        xs = np.arange(poly[:, 0].min(), poly[:, 0].max(), 1.2); zs = np.arange(poly[:, 1].min(), poly[:, 1].max(), 1.2)
        gx, gz = np.meshgrid(xs, zs); G_ = np.c_[gx.ravel(), gz.ravel()]; G_ = G_[mp.contains_points(G_)]
        # densify outline
        ring = []
        for a, b in zip(poly, np.roll(poly, -1, 0)):
            L = np.linalg.norm(b - a); m = max(1, int(L / 1.0))
            ring += [a + (b - a) * t for t in np.arange(m) / m]
        Q = np.r_[np.array(ring), G_]
        tri = Delaunay(Q).simplices
        c = Q[tri].mean(1); tri = tri[mp.contains_points(c)]
        cd, ci = road_dist(c[:, 0], c[:, 1]); tri = tri[(cd > HW[ci] - 0.05)[mp.contains_points(c)] if False else (road_dist(Q[tri].mean(1)[:, 0], Q[tri].mean(1)[:, 1])[0] > HW[road_dist(Q[tri].mean(1)[:, 0], Q[tri].mean(1)[:, 1])[1]] - 0.05)]
        y = pad_height(Q[:, 0], Q[:, 1])
        P3 = np.c_[Q[:, 0], y, Q[:, 1]]
        I = orient_up(P3, tri.reshape(-1))
        mat_ = 'pad_gravel' if kind == 'gravel' else 'road_side'
        add_node(('1DIRT_PAD_%d' if kind == 'gravel' else '1ROAD_PAD_%d') % k_, P3, vnormals(P3, I), np.c_[P3[:, 0] / 6, P3[:, 2] / 6], I, mat_)
    print('pads', len(PADS))


# ============================================================== roundabout packages
# A roundabout is built as one piece: ring + arms with curved fillets (one signed-distance field), island, painted
# splitter islands, give-way and centre lines, edge lines that follow the fillets. The course and the side roads are cut
# at the end of each arm (E) and join it there at the same height.
RB_LA_COURSE, RB_LA_SIDE, RB_FILLET, RB_RES = 14.0, 12.0, 5.0, 0.2
RB_GRADE, RB_RAMP = 0.12, 70.0      # side arms: max grade, and length of the ramp that leads the road back to the ground
COVERED = np.zeros(NS, bool)      # course samples replaced by a roundabout package (course road mesh not built there)
RB_PLANNED = False


def side_hw(t):
    """half width of a side road: measured width or lanes from OSM where mapped, else typical for its class"""
    if t.get('junction') in ('roundabout', 'circular'): return 3.5
    w = road_profile.metres(t.get('width') or t.get('est_width')); one = t.get('oneway') in ('yes', '1', 'true', '-1')
    if w and 2.2 <= w <= 16: return w / 2
    n = road_profile.lanes(t); c = t.get('highway')
    if n and n >= 3: return n * 3.25 / 2 + 0.3
    if n == 1 and c in ('unclassified', 'residential', 'living_street'): return 1.9
    return {'motorway': 5.2, 'trunk': 4.0, 'primary': 3.5, 'secondary': 3.25, 'tertiary': 3.0, 'unclassified': 2.6, 'residential': 2.5,
            'living_street': 2.3, 'service': 2.0, 'track': 1.7, 'motorway_link': 2.6, 'trunk_link': 2.6, 'primary_link': 2.4,
            'secondary_link': 2.3, 'tertiary_link': 2.2}.get(c, 2.3) - (0.4 if one and c in ('primary', 'secondary', 'tertiary') else 0)


def side_kind(t):
    """material of a side road"""
    ring = t.get('junction') in ('roundabout', 'circular'); c = t.get('highway'); w = side_hw(t)
    if is_unpaved(t) and not ring: return 'road_dirt'          # dirt: no painted lines, DIRT physics
    if ring or c.endswith('_link') or t.get('oneway') in ('yes', '1', 'true', '-1'): return 'road_edge' if w >= 2.2 else 'road_side'
    return 'road_centre' if c in ('trunk', 'primary', 'secondary', 'tertiary') or w >= 3.0 else 'road_edge' if w >= 2.5 else 'road_side'


def _seg_dist(P, A):
    d = np.full(len(P), np.inf)
    for a, b in zip(A[:-1], A[1:]):
        ab = b - a; L2 = max(float(ab @ ab), 1e-9)
        t = np.clip(((P - a) @ ab) / L2, 0, 1)
        q = P - (a + t[:, None] * ab)
        d = np.minimum(d, np.hypot(q[:, 0], q[:, 1]))
    return d


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def _resample(pl, step):
    pl = np.asarray(pl, float)
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))]
    s = np.arange(0, L[-1], step)
    if not len(s) or L[-1] - s[-1] > 1e-6: s = np.r_[s, L[-1]]
    return np.c_[np.interp(s, L, pl[:, 0]), np.interp(s, L, pl[:, 1])], s


def _arm_from_polyline(pl, c, Ro, La):
    """B = where the arm leaves the ring circle, E = La further along it; None if the arm is too short"""
    q, s = _resample(pl, 0.25)
    dc = np.hypot(q[:, 0] - c[0], q[:, 1] - c[1])
    out = np.where(dc >= Ro)[0]
    if not len(out): return None
    jb = out[0]; sb = s[jb]
    if s[-1] - sb < 6.0: return None
    se = min(sb + La, s[-1]); je = int(np.searchsorted(s, se)); je = min(je, len(s) - 1)
    E = q[je]; d_ = q[je] - q[max(je - 4, 0)]; o = d_ / (np.linalg.norm(d_) + 1e-9)
    db = q[min(jb + 4, len(q) - 1)] - q[jb]; ob = db / (np.linalg.norm(db) + 1e-9)
    inner = q[:jb + 1]; inner = inner[np.hypot(inner[:, 0] - c[0], inner[:, 1] - c[1]) > max(Ro - 5.0, 0.5)]
    poly = np.r_[inner, q[jb:je + 1]] if len(inner) else q[jb:je + 1]
    return dict(B=q[jb], E=E, out=o, outB=ob, pl=poly, path=q[jb:je + 1], La=se - sb, beyond=q[je:])


def plan_roundabouts():
    """arms, signed-distance field and height field of every roundabout near the course (before road and terrain)"""
    global RB_PLANNED
    RB_PLANNED = True
    if not ROUNDABOUTS: return
    node_ways = {}
    for wid, w in WAYS.items():
        for n in w['nodes']: node_ways.setdefault(n, []).append(wid)
    C = np.c_[CX, CZ]
    for k_, rb in enumerate(ROUNDABOUTS):
        c = np.asarray(rb['c'], float); r = rb['r']; Ro = r + 3.5; Ri = max(r - 3.75, 0.0)     # inner edge under the island kerb
        cf = rb.get('plane')
        plane = (lambda X, Z, cf=cf, c=c: cf[0] * (X - c[0]) + cf[1] * (Z - c[1]) + cf[2]) if cf is not None else \
                (lambda X, Z, h=rb['h']: np.full(np.shape(X), h, float))
        arms = []
        # --- course arms: where the course enters / leaves the ring
        d = np.hypot(CX - c[0], CZ - c[1]); idx = np.where(d < Ro)[0]
        if len(idx):
            runs_ = []
            for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):     # leaves and re-enters the ring soon: one pass
                if runs_ and S[run[0]] - S[runs_[-1][1]] < 2 * RB_LA_COURSE + 4: runs_[-1][1] = int(run[-1])
                else: runs_.append([int(run[0]), int(run[-1])])
            for a, b in runs_:
                COVERED[a:b + 1] = True
                for side, anchor in ((-1, a), (1, b)):
                    i = anchor
                    while 0 < i < NS - 1 and abs(S[i] - S[anchor]) < RB_LA_COURSE: i += side
                    if not (0 < i < NS - 1): continue
                    lo_, hi_ = min(i, anchor), max(i, anchor)
                    if side < 0: COVERED[i + 1:a] = True
                    else: COVERED[b + 1:i] = True
                    seq = np.arange(anchor, i + side, side)
                    pl = np.r_[C[[max(min(anchor - side * k, NS - 1), 0) for k in (3, 2, 1)]], C[seq]]
                    o = T[i] * side
                    B = C[anchor]
                    arms.append(dict(B=B, E=C[i], out=o, outB=T[anchor] * side, pl=pl, path=C[seq], La=abs(S[i] - S[anchor]),
                                     hw=float(HW[i]), course=True, twoway=True, inflow=None, idx=seq, i_e=i))
        # --- side arms: OSM roads sharing a node with the ring, followed outwards through connected ways
        for wid, w in WAYS.items():
            t = w['tags']
            if t.get('highway') not in ROADT or t.get('junction') in ('roundabout', 'circular'): continue
            ns = [n for n in w['nodes'] if n in NODES]
            for j, n in enumerate(ns):
                if n not in rb['nodes']: continue
                for sd in (-1, 1):
                    if not (0 <= j + sd < len(ns)): continue
                    seq = ns[j::sd]; pts = [node_xz(m) for m in seq]; used = {wid}
                    while len(pts) >= 2 and np.sum(np.linalg.norm(np.diff(np.array(pts), axis=0), axis=1)) < Ro + RB_LA_SIDE + RB_RAMP + 5:
                        end = seq[-1]; dir0 = np.array(pts[-1]) - np.array(pts[-2]); dir0 /= np.linalg.norm(dir0) + 1e-9
                        best = None
                        for w2 in node_ways.get(end, ()):
                            if w2 in used: continue
                            t2 = WAYS[w2]['tags']
                            if t2.get('highway') not in ROADT or t2.get('junction') in ('roundabout', 'circular'): continue
                            ns2 = [m for m in WAYS[w2]['nodes'] if m in NODES]
                            if end not in ns2: continue
                            p2 = ns2.index(end)
                            for sd2 in (-1, 1):
                                if not (0 <= p2 + sd2 < len(ns2)): continue
                                dv = np.array(node_xz(ns2[p2 + sd2])) - np.array(pts[-1]); dv /= np.linalg.norm(dv) + 1e-9
                                if dv @ dir0 > 0.3 and (best is None or dv @ dir0 > best[0]): best = (dv @ dir0, w2, ns2[p2::sd2])
                        if best is None: break
                        used.add(best[1]); seq = seq + best[2][1:]; pts += [node_xz(m) for m in best[2][1:]]
                    if len(pts) < 2: continue
                    arm = _arm_from_polyline(np.array(pts), c, Ro, RB_LA_SIDE)
                    if arm is None: continue
                    hw = side_hw(t)
                    if any(np.linalg.norm(arm['B'] - a_['B']) < a_['hw'] + hw + 1.0 or
                           np.linalg.norm(arm['E'] - a_['E']) < a_['hw'] + hw + 1.0 for a_ in arms): continue   # same road twice
                    ow = t.get('oneway') in ('yes', '1', 'true'); rev = t.get('oneway') == '-1'
                    arm.update(wids=set(used), hw=hw, course=False, twoway=not (ow or rev), inflow=((sd == -1) != rev) if (ow or rev) else None)
                    P0e = float(plane(arm['E'][0], arm['E'][1]))
                    he = float(dem_h(np.array([arm['E'][0]]), np.array([arm['E'][1]]))[0]) + 0.07
                    arm['hE'] = float(np.clip(he, P0e - 0.09 * arm['La'], P0e + 0.09 * arm['La']))     # smoothstep peak ~13.5 %
                    # ramp beyond E: the road leaves the arm at hE and climbs / drops at most RB_GRADE until it meets the ground
                    bq = arm['beyond']
                    if len(bq) >= 2:
                        bq, bs = _resample(bq, 1.0)
                        yt = dem_h(bq[:, 0], bq[:, 1]) + 0.07
                        if len(yt) > 5: yt = gaussian_filter1d(yt, 4, mode='nearest')
                        yr = np.clip(yt, arm['hE'] - RB_GRADE * bs, arm['hE'] + RB_GRADE * bs)
                        free = np.where(np.abs(yr - yt) < 0.05)[0]
                        end = min(len(bs) - 1, (free[0] + 10) if len(free) else len(bs) - 1)
                        arm['ramp'] = dict(p=bq[:end + 1], s=bs[:end + 1], y=yr[:end + 1])
                    arms.append(arm)
        # --- signed distance field (<0 = asphalt) and heights on a local grid
        R_ext = max([np.linalg.norm(a_['E'] - c) for a_ in arms] + [Ro]) + 8.0
        xs = np.arange(c[0] - R_ext, c[0] + R_ext + RB_RES, RB_RES); zs = np.arange(c[1] - R_ext, c[1] + R_ext + RB_RES, RB_RES)
        GX, GZ = np.meshgrid(xs, zs); G = np.c_[GX.ravel(), GZ.ravel()]
        dc = np.hypot(G[:, 0] - c[0], G[:, 1] - c[1])
        sdf = dc - Ro; arm_sdf = []
        for a_ in arms:
            sa = np.maximum(_seg_dist(G, a_['pl']) - a_['hw'], (G - a_['E']) @ a_['out'])
            arm_sdf.append(sa); sdf = _smin(sdf, sa, RB_FILLET)
        P0 = plane(G[:, 0], G[:, 1]); acc = np.zeros(len(G)); ms = np.zeros(len(G)); part = []
        Cc = np.c_[CX, CZ]
        for a_, sa in zip(arms, arm_sdf):
            m = np.clip(1 - np.maximum(sa, 0) / (RB_FILLET * 2.5), 0, 1)       # gentle crossfall into the fillets
            s_ = np.clip(((G - a_['B']) @ a_['outB']) / max(a_['La'], 1e-3), 0, 1)
            if a_['course']:
                ids = np.sort(a_['idx']); kd_ = cKDTree(Cc[ids]); kk = kd_.query(G)[1]
                # project on the course segment around the nearest sample: heights interpolated (no 2 m steps)
                j0 = np.clip(kk - 1, 0, len(ids) - 2); fi = ids[kk].astype(float)
                for jj in (j0, np.clip(kk, 0, len(ids) - 2)):
                    A_ = Cc[ids[jj]]; B_ = Cc[ids[jj + 1]]; ab = B_ - A_; L2 = np.maximum((ab * ab).sum(1), 1e-9)
                    tq = ((G - A_) * ab).sum(1) / L2; okq = (tq >= 0) & (tq <= 1)
                    fi = np.where(okq, ids[jj] + tq * (ids[jj + 1] - ids[jj]), fi)
                i_lo = np.clip(np.floor(fi).astype(int), 0, NS - 2); fr_ = fi - i_lo
                Hf = H[i_lo] * (1 - fr_) + H[i_lo + 1] * fr_; Sf = S[i_lo] * (1 - fr_) + S[i_lo + 1] * fr_
                ii_ = np.clip(np.round(fi).astype(int), 0, NS - 1)
                # the course is already blended into the ring plane (equal inside r + 4): the ring keeps its plane,
                # outside it the asphalt follows the course - no second ramp along the arm
                s_ = np.clip((dc - (Ro - 0.5)) / 3.0, 0, 1)
                o_ = (G[:, 0] - CX[ii_]) * LEFT[ii_, 0] + (G[:, 1] - CZ[ii_]) * LEFT[ii_, 1]
                tgt = Hf + road_y(o_, HW[ii_])
                a_['hE'] = float(H[a_['i_e']] + road_y(0.0, HW[a_['i_e']]))
            else:
                tgt = np.full(len(G), a_['hE'])
            tt = s_ * s_ * (3 - 2 * s_)
            part.append((m * tt, tgt - P0, np.clip(1 - np.maximum(sa, 0) / 0.8, 0, 1) * tt))
        for q, (w_, dy, _) in enumerate(part):
            for r_, (_, _, own) in enumerate(part):          # two arms close together: on the end of an arm only its own height counts (no step where the road joins it)
                if r_ != q: w_ = w_ * (1 - own)
            acc += w_ * dy; ms += w_
        hgrid = P0 + acc / np.maximum(ms, 1.0)      # one arm: P0 + m*t*(target-P0); overlapping arms: weighted mean
        rb['pkg'] = dict(x0=xs[0], z0=zs[0], nx=len(xs), nz=len(zs), xs=xs, zs=zs, sdf=sdf.reshape(GX.shape),
                         h=hgrid.reshape(GX.shape), Ro=Ro, Ri=Ri, arms=arms)
        print('roundabout %d: package with %d arms (%d course, %d side)' % (k_, len(arms), sum(a_['course'] for a_ in arms),
                                                                          sum(not a_['course'] for a_ in arms)))


def _pkg_sample(pk, key, X, Z):
    fx = (np.asarray(X, float) - pk['x0']) / RB_RES; fz = (np.asarray(Z, float) - pk['z0']) / RB_RES
    inb = (fx >= 0) & (fz >= 0) & (fx <= pk['nx'] - 1.001) & (fz <= pk['nz'] - 1.001)
    fx = np.clip(fx, 0, pk['nx'] - 1.001); fz = np.clip(fz, 0, pk['nz'] - 1.001)
    i0 = fx.astype(int); j0 = fz.astype(int); u = fx - i0; v = fz - j0; g = pk[key]
    val = (g[j0, i0] * (1 - u) * (1 - v) + g[j0, i0 + 1] * u * (1 - v) + g[j0 + 1, i0] * (1 - u) * v + g[j0 + 1, i0 + 1] * u * v)
    return val, inb


def pkg_sdf(X, Z):
    """signed distance to the nearest roundabout package asphalt (inf when none)"""
    X = np.atleast_1d(np.asarray(X, float)); Z = np.atleast_1d(np.asarray(Z, float)); out = np.full(len(X), np.inf)
    for rb in ROUNDABOUTS:
        pk = rb.get('pkg')
        if pk is None: continue
        v, inb = _pkg_sample(pk, 'sdf', X, Z); out = np.where(inb, np.minimum(out, v), out)
    return out


def pkg_h(X, Z):
    X = np.atleast_1d(np.asarray(X, float)); Z = np.atleast_1d(np.asarray(Z, float)); out = np.full(len(X), np.nan)
    best = np.full(len(X), np.inf)
    for rb in ROUNDABOUTS:
        pk = rb.get('pkg')
        if pk is None: continue
        s, inb = _pkg_sample(pk, 'sdf', X, Z); h, _ = _pkg_sample(pk, 'h', X, Z)
        sel = inb & (s < best); out[sel] = h[sel]; best[sel] = s[sel]
    return out


def ramp_dist(X, Z):
    """distance to the nearest side-arm ramp centreline, its height there and the arm half width"""
    X = np.atleast_1d(np.asarray(X, float)); Z = np.atleast_1d(np.asarray(Z, float))
    best = np.full(len(X), np.inf); yy = np.zeros(len(X)); hw = np.zeros(len(X))
    for rb in ROUNDABOUTS:
        for a_ in (rb.get('pkg') or {}).get('arms', []):
            rp = a_.get('ramp')
            if rp is None or len(rp['p']) < 2: continue
            pp = rp['p']; d_, i_ = cKDTree(pp).query(np.c_[X, Z])
            # height at the projection on the ramp centreline (not at the nearest 1 m sample)
            i0_ = np.clip(i_ - 1, 0, len(pp) - 2); i1_ = np.clip(i_, 0, len(pp) - 2); yv = rp['y'][i_].astype(float)
            for ia in (i0_, i1_):
                A_ = pp[ia]; B_ = pp[ia + 1]; ab = B_ - A_; L2 = np.maximum((ab * ab).sum(1), 1e-9)
                tq = ((np.c_[X, Z] - A_) * ab).sum(1) / L2
                ok_ = (tq >= 0) & (tq <= 1)
                yv = np.where(ok_, rp['y'][ia] + (rp['y'][ia + 1] - rp['y'][ia]) * np.clip(tq, 0, 1), yv)
            sel = d_ < best; best[sel] = d_[sel]; yy[sel] = yv[sel]; hw[sel] = a_['hw']
    return best, yy, hw


def _ribbon(mb, pl, w, lift=0.03, closed=False):
    pl = np.asarray(pl, float)
    if closed: pl = np.r_[pl, pl[:1]]
    if len(pl) < 2: return
    q, s = _resample(pl, 0.4)
    if len(q) < 2: return
    tg = np.gradient(q, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
    nl = np.c_[tg[:, 1], -tg[:, 0]] * (w / 2)
    L_, R_ = q + nl, q - nl
    y = np.r_[pkg_h(L_[:, 0], L_[:, 1]), pkg_h(R_[:, 0], R_[:, 1])]
    y = np.where(np.isnan(y), 0, y) + lift
    P = np.stack([np.c_[L_[:, 0], y[:len(q)], L_[:, 1]], np.c_[R_[:, 0], y[len(q):], R_[:, 1]]], 1).reshape(-1, 3)
    mb.add(P, np.tile([0, 1, 0], (len(P), 1)), np.c_[np.repeat(s / 2, 2), np.tile([0, 1], len(q))], orient_up(P, strip_tris(len(q), 2)))


def _quad(mb, corners, lift=0.035):
    Q = np.asarray(corners, float)
    y = pkg_h(Q[:, 0], Q[:, 1]); y = np.where(np.isnan(y), 0, y) + lift
    P = np.c_[Q[:, 0], y, Q[:, 1]]
    mb.add(P, np.tile([0, 1, 0], (4, 1)), [(0, 0), (1, 0), (1, 1), (0, 1)], orient_up(P, np.array([0, 1, 2, 0, 2, 3])))


def build_roundabout_islands():
    import contourpy
    for k_, rb in enumerate(ROUNDABOUTS):
        pk = rb.get('pkg')
        if pk is None: continue
        c = np.asarray(rb['c'], float); Ri, Ro, arms = pk['Ri'], pk['Ro'], pk['arms']
        cg = contourpy.contour_generator(pk['xs'], pk['zs'], pk['sdf'])
        # --- asphalt: outline + island circle + inner grid, Delaunay, keep what is inside
        outl = [l for l in cg.lines(0.0) if len(l) > 3]
        pts = [_resample(l, 0.6)[0] for l in outl]
        n_i = max(24, int(2 * np.pi * Ri / 0.8)) if Ri > 0.5 else 0
        if n_i:
            ai = np.linspace(0, 2 * np.pi, n_i, endpoint=False); pts.append(np.c_[c[0] + np.cos(ai) * Ri, c[1] + np.sin(ai) * Ri])
        gx, gz = np.meshgrid(np.arange(pk['xs'][0], pk['xs'][-1], 1.2), np.arange(pk['zs'][0], pk['zs'][-1], 1.2))
        Gg = np.c_[gx.ravel(), gz.ravel()]
        sg = pkg_sdf(Gg[:, 0], Gg[:, 1]); dg = np.hypot(Gg[:, 0] - c[0], Gg[:, 1] - c[1])
        pts.append(Gg[(sg < -0.4) & (dg > Ri + 0.4)])
        Q = np.concatenate(pts)
        Q = Q[np.r_[True, np.linalg.norm(np.diff(Q, axis=0), axis=1) > 1e-4]]
        tri = Delaunay(Q).simplices; cc = Q[tri].mean(1)
        keep = (pkg_sdf(cc[:, 0], cc[:, 1]) < 0) & (np.hypot(cc[:, 0] - c[0], cc[:, 1] - c[1]) > Ri)
        for a_, b_ in ((0, 1), (1, 2), (2, 0)):
            mid = (Q[tri[:, a_]] + Q[tri[:, b_]]) / 2
            keep &= pkg_sdf(mid[:, 0], mid[:, 1]) < 0.05
        tri = tri[keep]
        yq = pkg_h(Q[:, 0], Q[:, 1])
        P3 = np.c_[Q[:, 0], yq, Q[:, 1]]
        used, inv = np.unique(tri.reshape(-1), return_inverse=True)
        P3 = P3[used]; I = orient_up(P3, inv.astype(np.int64))
        add_node('1ROAD_RING_%d' % k_, P3, vnormals(P3, I), np.c_[P3[:, 0] / 5, P3[:, 2] / 5], I, 'road_apex')
        # --- skirt along the outline (no see-through gap where the ground is lower)
        sk = MB()
        for l in outl:
            q, s = _resample(l, 0.8)
            if len(q) < 2: continue
            tg = np.gradient(q, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
            nrm = np.c_[tg[:, 1], -tg[:, 0]]
            flip = pkg_sdf(*(q + nrm * 0.3).T) < pkg_sdf(*q.T); nrm[flip] *= -1
            y = pkg_h(q[:, 0], q[:, 1]); n = len(q)
            top = np.c_[q[:, 0], y, q[:, 1]]; bot = np.c_[q[:, 0] + nrm[:, 0] * 0.4, y - 1.0, q[:, 1] + nrm[:, 1] * 0.4]
            Ps = np.r_[top, bot]; Is = []
            for j in range(n - 1): Is += [j, j + 1, n + j + 1, j, n + j + 1, n + j]
            out = np.c_[nrm[:, 0], np.full(n, 0.4), nrm[:, 1]]
            Is = facing(Ps, np.array(Is), np.repeat(out[:-1], 2, 0))
            sk.add(Ps, np.r_[out, out], np.c_[np.r_[s, s] / 3, np.r_[np.zeros(n), np.ones(n) * 0.2]], Is)
        if sk.nv: NODES_OUT.append(kn5.Node('RING_EDGE_%d' % k_, mesh=sk.mesh('verge', cast_shadows=False)))
        # --- painted lines
        ln = MB()
        for l in cg.lines(-0.25):                       # edge line, following the fillets; open at every arm end
            l = np.asarray(l)
            if len(l) < 3: continue
            ok = np.ones(len(l), bool)
            for a_ in arms: ok &= ((l - a_['E']) @ a_['out']) < -0.4
            idx = np.where(ok)[0]
            if not len(idx): continue
            for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
                if len(run) >= 2: _ribbon(ln, l[run], 0.12)
        if Ri > 1.0:
            ai = np.linspace(0, 2 * np.pi, 96, endpoint=False)
            _ribbon(ln, np.c_[c[0] + np.cos(ai) * (Ri + 0.3), c[1] + np.sin(ai) * (Ri + 0.3)], 0.12, closed=True)
        gw = MB(); ns_split = 0
        for a_ in arms:
            hw = a_['hw']; ob = a_['outB']; path = a_['path']
            q, s = _resample(path, 0.25)
            inward = -ob; right = np.array([-inward[1], inward[0]])
            split = a_['twoway'] and hw >= 2.9
            wb = min(2.4, 0.7 * hw)
            base = q[min(int(np.searchsorted(s, 0.8)), len(q) - 1)]
            if split:                                   # painted splitter island: outline + stripes, then solid centre line
                Ls = min(9.0, a_['La'] - 3.0)
                jt = min(int(np.searchsorted(s, Ls)), len(q) - 1); tip = q[jt]
                pb = np.array([-ob[1], ob[0]])
                c1, c2 = base + pb * wb / 2, base - pb * wb / 2
                for p_, q_ in ((c1, tip), (c2, tip), (c1, c2)): _ribbon(ln, np.array([p_, q_]), 0.12)
                for f in np.arange(0.18, 0.85, 0.16):
                    m_ = base + (tip - base) * f; hwid = wb / 2 * (1 - f) - 0.12
                    if hwid > 0.15: _ribbon(ln, np.array([m_ + pb * hwid, m_ - pb * hwid]), 0.3)
                if jt < len(q) - 2: _ribbon(ln, q[jt:max(len(q) - 2, jt + 2)], 0.12)
                ns_split += 1
            # give-way: dashes across the entry lane, just outside the ring
            if a_['inflow'] is False: continue
            lat0 = (wb / 2 + 0.2) if split else (0.15 if a_['twoway'] else None)
            def edge_at(sign):
                for o in np.arange(0.2, 12.0, 0.1):
                    pt = base + right * o * sign
                    if pkg_sdf([pt[0]], [pt[1]])[0] > -0.3: return o
                return 12.0
            o_end = min(edge_at(1), hw + 1.2)          # the entry lane only, never across the ring
            o_start = lat0 if lat0 is not None else -min(edge_at(-1), hw + 1.2)
            o = o_start
            while o + 0.5 <= o_end:
                p0 = base + right * o; p1 = base + right * (o + 0.5)
                _quad(gw, [p0 - ob * 0.15, p1 - ob * 0.15, p1 + ob * 0.15, p0 + ob * 0.15])
                o += 1.0
        if ln.nv: NODES_OUT.append(kn5.Node('RING_LINES_%d' % k_, mesh=ln.mesh('line', cast_shadows=False)))
        if gw.nv: NODES_OUT.append(kn5.Node('RING_GIVEWAY_%d' % k_, mesh=gw.mesh('line', cast_shadows=False)))
        print('roundabout %d: %d arms, %d splitter islands' % (k_, len(arms), ns_split))
        # --- central island (grass, concrete kerb)
        r_in = rb['r'] - 3.6
        if r_in < 1.5: continue
        n = 48; a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        ring = np.c_[c[0] + np.cos(a) * r_in, c[1] + np.sin(a) * r_in]
        ringh = pkg_h(ring[:, 0] + np.cos(a) * 0.3, ring[:, 1] + np.sin(a) * 0.3)
        rb['h'] = float(np.nanmedian(ringh)); ringh = np.where(np.isnan(ringh), rb['h'], ringh)
        top = ringh + 0.16
        P = np.r_[np.c_[ring[:, 0], top, ring[:, 1]], [[c[0], top.mean() + 0.25, c[1]]]]
        I = []
        for i_ in range(n): I += [i_, (i_ + 1) % n, n]
        I = orient_up(P, np.array(I))
        add_node('1GRASS_ISLAND_%d' % k_, P, vnormals(P, I), np.c_[P[:, 0] / 4, P[:, 2] / 4], I, 'lawn')
        Pk = np.r_[np.c_[ring[:, 0], ringh - 0.1, ring[:, 1]], np.c_[ring[:, 0], top, ring[:, 1]]]
        Ik = []
        for i_ in range(n): j_ = (i_ + 1) % n; Ik += [i_, j_, n + j_, i_, n + j_, n + i_]
        outw = np.c_[np.cos(a), np.zeros(n), np.sin(a)]
        Ik = facing(Pk, np.array(Ik), np.repeat(outw, 2, 0))
        add_node('ROUNDABOUT_KERB_%d' % k_, Pk, np.r_[outw, outw], np.c_[np.r_[a, a] * r_in / 2, np.r_[np.zeros(n), np.ones(n) * 0.1]], Ik, 'plinth')
    print('roundabout islands', len(ROUNDABOUTS))


def build_bridges():
    if not BRIDGE.any(): return
    near_ring = np.zeros(NS, bool)
    for rb in ROUNDABOUTS:        # no parapets inside a roundabout: they would cut the ring
        near_ring |= np.hypot(CX - rb['c'][0], CZ - rb['c'][1]) < rb['r'] + 8
    idx = np.where(BRIDGE_D & ~near_ring)[0]
    if not len(idx): return
    runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
    vis = MB(); phys = MB(); nb = 0
    for r in runs:
        r = np.arange(max(r[0] - 1, 0), min(r[-1] + 2, NS))
        n = len(r)
        for side in (1, -1):
            o = (HW[r] + VERGE) * side
            edge = np.c_[CX[r] + LEFT[r, 0] * o, H[r] + road_y(HW[r], HW[r]) - 0.1, CZ[r] + LEFT[r, 1] * o]
            outw = np.c_[LEFT[r, 0] * side, np.zeros(n), LEFT[r, 1] * side]
            # deck side (1.2 m) + parapet (1.0 m) as one outer face, inner parapet face, top
            lo, hi = edge - [0, 1.2, 0], edge + [0, 1.0, 0]
            inner = edge - outw * 0.3
            for A_, B_, nrm in ((lo, hi, outw), (inner + [0, 1.0, 0], inner, -outw)):
                P = np.r_[A_, B_]; I = []
                for j in range(n - 1): I += [j, j + 1, n + j + 1, j, n + j + 1, n + j]
                I = facing(P, np.array(I), np.repeat(nrm[:-1], 2, 0))
                vis.add(P, np.r_[nrm, nrm], np.c_[np.r_[S[r], S[r]] / 3, np.r_[np.zeros(n), np.ones(n) * 0.7]], I)
            P = np.r_[hi, inner + [0, 1.0, 0]]; I = []
            for j in range(n - 1): I += [j, j + 1, n + j + 1, j, n + j + 1, n + j]
            I = orient_up(P, np.array(I)); vis.add(P, np.tile([0, 1, 0], (2 * n, 1)), np.zeros((2 * n, 2)), I)
            # collision wall
            wall_prism(phys, edge - outw * 0.15, -0.3, 1.3, 0.3)
        # deck underside
        lft = np.c_[CX[r] + LEFT[r, 0] * (HW[r] + VERGE), H[r] - 1.3, CZ[r] + LEFT[r, 1] * (HW[r] + VERGE)]
        rgt = np.c_[CX[r] - LEFT[r, 0] * (HW[r] + VERGE), H[r] - 1.3, CZ[r] - LEFT[r, 1] * (HW[r] + VERGE)]
        P = np.r_[lft, rgt]; I = []
        for j in range(n - 1): I += [j, j + 1, n + j + 1, j, n + j + 1, n + j]
        I = facing(P, np.array(I), np.array([0, -1.0, 0])); vis.add(P, np.tile([0, -1, 0], (2 * n, 1)), np.zeros((2 * n, 2)), I)
        # piers every ~18 m where the ground is more than 2 m below
        for j in r[::9]:
            g_ = dem_h([CX[j]], [CZ[j]])[0]
            if H[j] - 1.3 - g_ < 2.0: continue
            c = np.array([CX[j], 0, CZ[j]]); f = np.array([T[j, 0], 0, T[j, 1]]); l = np.array([LEFT[j, 0], 0, LEFT[j, 1]])
            w2, d2 = HW[j] * 0.8, 0.6
            corners = [c + l * w2 + f * d2, c - l * w2 + f * d2, c - l * w2 - f * d2, c + l * w2 - f * d2]
            Pp = np.array([q + [0, g_ - 1, 0] for q in corners] + [q + [0, H[j] - 1.3, 0] for q in corners]); Ip = []
            for k in range(4): a_, b_ = k, (k + 1) % 4; Ip += [a_, b_, 4 + b_, a_, 4 + b_, 4 + a_]
            tri = np.array(Ip).reshape(-1, 3); Ip = facing(Pp, np.array(Ip), Pp[tri].mean(1) - (c + [0, (g_ + H[j]) / 2, 0]))
            vis.add(Pp, vnormals(Pp, Ip), np.c_[Pp[:, 0] * 0, Pp[:, 1] / 3], Ip)
        nb += 1
    put_mesh('BRIDGES', vis, 'plinth'); put_mesh('1WALL_BRIDGES', phys, 'plinth', cast_shadows=False, renderable=False)
    print('bridges', nb)


OSM_BARRIERS = None
def osm_barriers():
    """barrier ways from OSM near the course, resampled every 2 m and clipped off the road"""
    global OSM_BARRIERS
    if OSM_BARRIERS is not None: return OSM_BARRIERS
    out = []; c_s = _side_rows(); kd_s = cKDTree(c_s['q']) if c_s is not None else None
    for wid, w in WAYS.items():
        kind = w['tags'].get('barrier')
        if kind not in ('guard_rail', 'wall', 'retaining_wall', 'jersey_barrier', 'city_wall'): continue
        ns = [n for n in w['nodes'] if n in NODES]
        if len(ns) < 2: continue
        pts = np.array([node_xz(n) for n in ns])
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        if L[-1] < 2: continue
        sl_ = np.linspace(0, L[-1], max(2, int(round(L[-1] / 2.0)) + 1)); q = np.c_[np.interp(sl_, L, pts[:, 0]), np.interp(sl_, L, pts[:, 1])]
        dd, ii = road_dist(q[:, 0], q[:, 1])
        if (near_dist(q[:, 0], q[:, 1]) if ZONE else dd).min() > 80: continue
        # mapped a little inside the built road (the real width is seldom known): moved to its edge, not cut away
        off = HW[ii] + 0.40; m = (dd < off) & (dd > off - 2.2); u = (q - np.c_[CX, CZ][ii]) / np.maximum(dd, 0.1)[:, None]; q[m] = (np.c_[CX, CZ][ii] + u * off[:, None])[m]
        if c_s is not None:
            fin, j, al, e, _ = _side_eval(c_s, kd_s, q); r = np.arange(len(q)); j = j[r, np.argmin(e + 0.05 * np.abs(al), 1)]; d = q - c_s['q'][j]; al, la = (d * c_s['tg'][j]).sum(1), (d * c_s['lf'][j]).sum(1)
            w = np.where(la >= 0, c_s['wl'][j], c_s['wr'][j]) + 0.35; m = fin[:, 0] & (np.abs(al) < 1.2) & (np.abs(la) < w) & (np.abs(la) > w - 1.6)
            q[m] = (q + c_s['lf'][j] * (np.sign(la) * (w - np.abs(la)))[:, None])[m]
        dd, ii = road_dist(q[:, 0], q[:, 1]); ok = dd > HW[ii] + 0.3
        if c_s is not None: ok &= _side_eval(c_s, kd_s, q)[3].min(1) > 0.25
        k = 0
        while k < len(q):
            if not ok[k]: k += 1; continue
            e = k
            while e + 1 < len(q) and ok[e + 1]: e += 1
            if e > k: out.append((kind, q[k:e + 1]))
            k = e + 1
    OSM_BARRIERS = out
    return out


def build_osm_barriers():
    spec = {'guard_rail': (0.78, 0.0), 'wall': (1.2, 0.45), 'city_wall': (3.0, 1.0), 'retaining_wall': (1.0, 0.35), 'jersey_barrier': (0.8, 0.5)}
    vis = {}; phys = MB(); n_ = 0
    for kind, q in osm_barriers():
        top_h, thick = spec[kind]
        y = terrain_h(q[:, 0], q[:, 1])
        n = len(q)
        tg = np.gradient(q, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9
        nrm = np.c_[tg[:, 1], np.zeros(n), -tg[:, 0]]
        base = np.c_[q[:, 0], y, q[:, 1]]
        mat_ = 'armco' if kind == 'guard_rail' else ('plinth' if kind in ('retaining_wall', 'jersey_barrier') else 'rock')
        mb = vis.setdefault(mat_, MB())
        if kind == 'guard_rail':
            for sgn in (1, -1):
                off = nrm * 0.03 * sgn
                lo = base + off + [0, 0.45, 0]; hi = base + off + [0, 0.78, 0]
                P = np.r_[lo, hi]; I = []
                for j in range(n - 1): I += [j, j + 1, n + j + 1, j, n + j + 1, n + j]
                I = facing(P, np.array(I), np.repeat(nrm[:-1] * sgn, 2, 0))
                L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
                mb.add(P, np.r_[nrm * sgn, nrm * sgn], np.r_[np.c_[L_ / 4, np.ones(n)], np.c_[L_ / 4, np.zeros(n)]], I)
            for j in range(0, n, 1):
                c = base[j]; pb = np.array([[-0.05, 0, -0.05], [0.05, 0, -0.05], [0.05, 0, 0.05], [-0.05, 0, 0.05]])
                Pp = np.r_[c + pb + [0, -0.3, 0], c + pb + [0, 0.74, 0]]; Ip = []
                for f in range(4): a_, b_ = f, (f + 1) % 4; Ip += [a_, b_, 4 + b_, a_, 4 + b_, 4 + a_]
                tri = np.array(Ip).reshape(-1, 3); Ip = facing(Pp, np.array(Ip), Pp[tri].mean(1) - (c + [0, 0.2, 0]))
                mb.add(Pp, vnormals(Pp, Ip), np.zeros((8, 2)), Ip)
        else:
            L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
            for sgn in (1, -1):
                off = nrm * thick / 2 * sgn
                lo = base + off - [0, 0.4, 0]; hi = base + off + [0, top_h, 0]
                P = np.r_[lo, hi]; I = []
                for j in range(n - 1): I += [j, j + 1, n + j + 1, j, n + j + 1, n + j]
                I = facing(P, np.array(I), np.repeat(nrm[:-1] * sgn, 2, 0))
                mb.add(P, np.r_[nrm * sgn, nrm * sgn], np.r_[np.c_[L_ / 3, np.full(n, (top_h + 0.4) / 3)], np.c_[L_ / 3, np.zeros(n)]], I)
            P = np.r_[base + nrm * thick / 2 + [0, top_h, 0], base - nrm * thick / 2 + [0, top_h, 0]]; I = []
            for j in range(n - 1): I += [j, j + 1, n + j + 1, j, n + j + 1, n + j]
            I = orient_up(P, np.array(I)); mb.add(P, np.tile([0, 1, 0], (2 * n, 1)), np.c_[np.r_[L_, L_] / 3, np.r_[np.zeros(n), np.ones(n) * 0.15]], I)
        wall_prism(phys, base, -0.5, max(top_h, 1.0) + 0.2, max(thick, 0.25))
        n_ += 1
    for k_, (m_, mb) in enumerate(vis.items()):
        if mb.nv: put_mesh('OSM_BARRIER_%d' % k_, mb, m_)
    if phys.nv: put_mesh('1WALL_OSM_BARRIERS', phys, 'armco', cast_shadows=False, renderable=False)
    print('OSM barriers', n_)


def block_row(vis, phys, p, f, l, w):
    """red/white concrete blocks across a road, with their collision wall. p: centre, f / l: along / across the road, w: half length"""
    nb = int(math.ceil(2 * w / 2.0))
    for k in range(nb):
        c = p + l * (-w + (k + 0.5) * 2 * w / nb)
        c[1] = p[1] - 0.05
        # jersey block: trapezoid section, 2 m long
        hl = (2 * w / nb) / 2 - 0.03
        sec = [(-0.30, 0.0), (0.30, 0.0), (0.10, 0.25), (0.08, 0.80), (-0.08, 0.80), (-0.10, 0.25)]
        ring = []
        for sx, sy in sec: ring.append((sx, sy))
        P = []
        for e in (-hl, hl):
            for sx, sy in ring: P.append(c + l * e + f * sx + [0, sy, 0])
        P = np.array(P); m = len(ring); I = []
        for j in range(m):
            a_, b_ = j, (j + 1) % m; I += [a_, b_, m + b_, a_, m + b_, m + a_]
        for j in range(1, m - 1): I += [0, j, j + 1, m, m + j + 1, m + j]
        tri = np.array(I).reshape(-1, 3); cen = c + [0, 0.35, 0]
        I = facing(P, np.array(I), P[tri].mean(1) - cen)
        u = 0.0 if k % 2 == 0 else 0.5
        vis.add(P, vnormals(P, I), np.c_[np.full(len(P), u + 0.25), 1 - P[:, 1] + c[1]], I)
    line_ = np.array([p - l * (w + 1.0) + t_ * 2 * (w + 1.0) * l for t_ in np.linspace(0, 1, 6)])
    line_[:, 1] = p[1]
    wall_prism(phys, line_, -0.6, 1.4, 0.7)


def build_end_blocks():
    """stage closed at both ends of the generated road: red/white concrete blocks + collision"""
    vis = MB(); phys = MB()
    for i, fwd in ((1, -1), (NS - 2, 1)):
        p, f, l = frame(i)
        block_row(vis, phys, p, f, l, HW[i] + VERGE + 0.6)
    NODES_OUT.append(kn5.Node('END_BLOCKS', mesh=vis.mesh('jersey')))
    NODES_OUT.append(kn5.Node('1WALL_END_BLOCKS', mesh=phys.mesh('jersey', cast_shadows=False, renderable=False)))


ZONE_WALL, ZONE_ROADS = 30.0, 90.0      # open world: the wall is this far outside the square, the roads go on in sight behind it


def build_spine_ends():
    """open world: asphalt from the last cross-section of the main road to the first ones of the road that carries it on, at both ends
    (on a stage these joints are behind the end blocks). 1 cm lower, so that it only shows where something is missing"""
    u = np.linspace(-1, 1, 5)[:, None]
    for k, (i, sg) in enumerate(((0, -1), (NS - 1, 1))):
        E, f = np.array([CX[i], CZ[i]]), T[i] * sg; o = u[:, 0] * HW[i]; best = None
        def row(d_): X = E + LEFT[i] * o[:, None] + f * d_; return np.c_[X[:, 0], H[i] + sg * _GR[i] * d_ + road_y(o, HW[i]), X[:, 1]]
        for st in SIDE_STRIPS:
            al = (st['q'] - E) @ f; m = np.where((al > 0.6) & (np.linalg.norm(st['q'] - E, axis=1) < 7))[0]
            if len(m) and (best is None or al[m].min() < best[0]): best = (al[m].min(), st, m[np.argsort(al[m])][:2])
        rows = [row(-0.3), row(0.0)]
        if best is None: rows.append(row(1.2))
        else:
            st = best[1]
            for j in best[2]:
                l, r = st['q'][j] + st['lf'][j] * st['wl'][j], st['q'][j] - st['lf'][j] * st['wr'][j]; yl, yr = st['yl'][j], st['yr'][j]
                if (l - r) @ LEFT[i] < 0: l, r, yl, yr = r, l, yr, yl
                v = (u + 1) / 2; X = r + (l - r) * v; rows.append(np.c_[X[:, 0], yr + (yl - yr) * v[:, 0], X[:, 1]])
        P = np.concatenate(rows) - [0, 0.01, 0]; I = orient_up(P, strip_tris(len(rows), 5)); add_node('1ROAD_JOINT_%d' % k, P, vnormals(P, I), P[:, [0, 2]] / 5, I, 'road_apex')


def build_zone_blocks():
    """a row of blocks where each road meets the invisible wall around an open world"""
    vis = MB(); phys = MB(); n_ = 0
    for st in SIDE_STRIPS:
        o = zone_out(st['q'][:, 0], st['q'][:, 1]) - (ZONE_WALL - 2.0)
        for k in np.where((o[:-1] > 0) != (o[1:] > 0))[0]:
            u = o[k] / (o[k] - o[k + 1]); g = lambda a_: a_[k] * (1 - u) + a_[k + 1] * u; l = g(st['lf']); l = np.array([l[0], 0, l[1]]) / np.linalg.norm(l); wl, wr = g(st['wl']), g(st['wr'])
            q = g(st['q']) + l[[0, 2]] * (wl - wr) / 2; p = np.array([q[0], (g(st['yl']) + g(st['yr'])) / 2, q[1]]); block_row(vis, phys, p, np.array([-l[2], 0, l[0]]), l, (wl + wr) / 2 + 0.8); n_ += 1
    if n_: put_mesh('ZONE_BLOCKS', vis, 'jersey'); put_mesh('1WALL_ZONE_BLOCKS', phys, 'jersey', cast_shadows=False, renderable=False)
    print('zone: closed by an invisible wall %.0f m outside the square, blocks on %d roads' % (ZONE_WALL, n_))


def build_boundary():
    """invisible wall around the detailed terrain so cars cannot drive off the generated area"""
    ex0, ex1, ez0, ez1 = tin_extent(); m = 60.0
    x0, x1, z0, z1 = ex0 + m, ex1 - m, ez0 + m, ez1 - m
    if ZONE: x0, x1, z0, z1 = np.array(ZONE) + ZONE_WALL * np.array([-1, 1, -1, 1])          # (ground, houses and trees go on beyond it)
    ring = []
    for (ax, az), (bx, bz) in (((x0, z0), (x1, z0)), ((x1, z0), (x1, z1)), ((x1, z1), (x0, z1)), ((x0, z1), (x0, z0))):
        L = math.hypot(bx - ax, bz - az); k = max(2, int(L / 20))
        for t in np.linspace(0, 1, k, endpoint=False): ring.append((ax + (bx - ax) * t, az + (bz - az) * t))
    ring.append(ring[0]); ring = np.array(ring)
    y = terrain_h(ring[:, 0], ring[:, 1])
    mb = MB()
    for k in range(len(ring) - 1):   # short prisms follow the ground (each side ~20 m)
        seg = np.array([[ring[k, 0], y[k], ring[k, 1]], [ring[k + 1, 0], y[k + 1], ring[k + 1, 1]]])
        wall_prism(mb, seg, -25, 60, 2.0)
    put_mesh('1WALL_BOUNDARY', mb, 'jersey', cast_shadows=False, renderable=False)


def ai_points():
    """points of the AI line: a little off the vertices of the road mesh (5 cm to the side, 0.3 of a step ahead), because a ray that
    falls exactly on the seam between two triangles may hit neither"""
    i = np.arange(5, NS - 5); C = np.c_[CX, H, CZ]; d = C[i + 1] - C[i]; s = np.c_[-d[:, 2], d[:, 0]] / np.maximum(np.hypot(d[:, 0], d[:, 2]), 1e-6)[:, None]
    Pp = C[i] + 0.3 * d; Pp[:, [0, 2]] += 0.05 * s; Pp[:, 1] += 0.05
    for rb in ROUNDABOUTS:
        d_ = np.hypot(Pp[:, 0] - rb['c'][0], Pp[:, 2] - rb['c'][1]); m_ = d_ < rb['r'] + 3.5
        if m_.any():
            ux = (Pp[m_, 0] - rb['c'][0]) / np.maximum(d_[m_], 1e-6); uz = (Pp[m_, 2] - rb['c'][1]) / np.maximum(d_[m_], 1e-6)
            Pp[m_, 0] = rb['c'][0] + ux * rb['r']; Pp[m_, 2] = rb['c'][1] + uz * rb['r']
            hh = roundabout_h(Pp[m_, 0], Pp[m_, 2])[1]
            Pp[m_, 1] = np.where(hh == 0, Pp[m_, 1], hh + 0.05)
    return Pp


def fit_ai_to_road(max_iter=4):
    """AC casts a vertical ray at each AI point and +-0.6 m to the sides: the first physics surface hit must be ROAD.
    Lower ground that pokes through and add invisible road patches where there is no asphalt, until all rays pass
    (each ray is tried together with four others 1 cm around it, so that hairline gaps are found too)."""
    import re as _re
    Pp = ai_points(); tg = np.gradient(Pp[:, [0, 2]], axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; nr = np.c_[tg[:, 1], -tg[:, 0]]
    rays = np.concatenate([Pp[:, [0, 2]] + nr * o for o in (0.0, 0.6, -0.6)]); ry = np.tile(Pp[:, 1], 3); kd = cKDTree(rays); n = len(rays)
    sh = np.array([[0, 0], [.01, 0], [-.01, 0], [0, .01], [0, -.01]]); X = (rays[None] + sh[:, None]).reshape(-1, 2); YR = np.tile(ry, 5)
    phys = lambda node: node.mesh is not None and _re.match(r'^(\d+)([A-Z]+)', node.name)

    def top(R, kind, X, Z, Y):
        """highest surface not more than 2 m over the line: height and kind"""
        y = np.full(len(X), -1e9); k = np.full(len(X), '', dtype=object); r, t, h = R.hits(X, Z); m = h <= Y[r] + 2; r, t, h = r[m], t[m], h[m]; o = np.lexsort((h, r)); y[r[o]] = h[o]; k[r[o]] = kind[t[o]]
        return y, k
    patches = MB(); npatch = 0
    for it in range(max_iter):
        tris, kinds = [], []
        for node in NODES_OUT:
            if not phys(node): continue
            t = np.asarray(node.mesh.pos, np.float32).astype(float)[node.mesh.idx.reshape(-1, 3)]; c = t.mean(1)[:, [0, 2]]
            near = kd.query(c, distance_upper_bound=5 + float(np.linalg.norm(t[:, :, [0, 2]] - c[:, None], axis=2).max(initial=0)))[0] < 1e9
            if near.any(): tris.append(t[near]); kinds += [phys(node).group(2)] * int(near.sum())
        R = Rays(np.concatenate(tris), None); kinds = np.array(kinds, dtype=object); _, k = top(R, kinds, X[:, 0], X[:, 1], YR)
        wrong = (k != 'ROAD').reshape(5, n); bad = np.where(wrong.any(0))[0]
        print('AI ray check pass %d: %d bad rays, %d beside a hairline gap' % (it + 1, wrong[0].sum(), len(bad) - wrong[0].sum()))
        if not len(bad): break
        # 1) push down any non-road physics vertex around the ray
        for node in NODES_OUT:
            if not phys(node) or phys(node).group(2) == 'ROAD': continue
            pos = node.mesh.pos; d, q = cKDTree(rays[bad]).query(pos[:, [0, 2]], distance_upper_bound=3.0); m = np.where(np.isfinite(d))[0]; lim = ry[bad][q[m]] - 0.35; m, lim = m[pos[m, 1] > lim], lim[pos[m, 1] > lim]; pos[m, 1] = lim
        # 2) invisible asphalt triangle just under the road and leaning like it, with the ray in its middle
        a_ = np.array([0.3, 0.3 + 2 * np.pi / 3, 0.3 + 4 * np.pi / 3]); cor = rays[bad][:, None] + np.c_[np.cos(a_), np.sin(a_)]; yr = np.repeat(ry[bad], 3); isr = np.where(kinds == 'ROAD')[0]
        y, _ = top(Rays(R.T[isr], None), kinds[isr], cor[..., 0].ravel(), cor[..., 1].ravel(), yr - 1.0); y = np.where(np.abs(y - yr) < 0.6, y, yr - 0.05).reshape(-1, 3) - 0.01
        for c, h in zip(cor, y): Pd = np.c_[c[:, 0], h, c[:, 1]]; patches.add(Pd, np.tile([0, 1, 0], (3, 1)), np.zeros((3, 2)), orient_up(Pd, np.array([0, 1, 2]))); npatch += 1
        NODES_OUT[:] = [x for x in NODES_OUT if x.name != '1ROAD_AIFIX']; NODES_OUT.append(kn5.Node('1ROAD_AIFIX', mesh=patches.mesh('road_side', cast_shadows=False, renderable=False)))
    print('AI fit: %d invisible road patches' % npatch)


def split_large_meshes(max_r=600.0, tile=450.0):
    """AC culls by bounding sphere: meshes wider than ~800 m vanish depending on the camera -> split them in tiles"""
    out = []; nsplit = 0
    for node in NODES_OUT:
        m = node.mesh
        if m is None or len(m.pos) == 0: out.append(node); continue
        c = (m.pos.min(0) + m.pos.max(0)) / 2; r = float(np.linalg.norm(m.pos - c, axis=1).max())
        if r <= max_r or node.name.startswith('FAR_TERRAIN'): out.append(node); continue
        tri = m.idx.reshape(-1, 3); cen = m.pos[tri].mean(1)
        key = np.floor(cen[:, 0] / tile).astype(int) * 100000 + np.floor(cen[:, 2] / tile).astype(int)
        for k, kk in enumerate(np.unique(key)):
            sel = tri[key == kk]; used, inv = np.unique(sel.reshape(-1), return_inverse=True)
            out.append(kn5.Node('%s_%d' % (node.name, k), mesh=kn5.Mesh(m.pos[used], m.nrm[used], m.uv[used], inv, m.mat, cast_shadows=m.cast_shadows,
                                visible=m.visible, transparent=m.transparent, lod_out=m.lod_out, renderable=m.renderable)))
        nsplit += 1
    NODES_OUT[:] = out
    print('split %d oversized meshes' % nsplit)


def build_rocks():
    """boulders at the foot of rock cuts along the road + a few in the woods"""
    if 'ROCK_TRIS' not in globals(): return
    cen, cd, fn = ROCK_TRIS
    r = np.random.default_rng(7)
    # base sphere
    t = (1 + 5 ** 0.5) / 2
    V = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t], [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    F = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
                  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
    near = np.where(cd < 18)[0]
    pick = near[r.random(len(near)) < 0.035]
    mb = MB(); n = 0
    for k in pick:
        c = cen[k].copy(); d_out = -np.array([fn[k][0], 0, fn[k][2]]); d_out /= np.linalg.norm(d_out) + 1e-9
        base = c[[0, 2]] - d_out[[0, 2]] * r.uniform(0.5, 2.0) * 0       # at the face
        dd, ii = road_dist([base[0]], [base[1]])
        if dd[0] < HW[ii[0]] + VERGE + 0.8: continue
        sz = r.uniform(0.35, 1.3)
        sc = np.array([r.uniform(0.8, 1.4), r.uniform(0.5, 0.9), r.uniform(0.8, 1.3)]) * sz
        Pv = V * sc * (1 + r.uniform(-0.18, 0.18, (12, 1)))
        a = r.uniform(0, 2 * math.pi); R = np.array([[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]])
        Pv = Pv @ R.T
        gy = terrain_h([base[0]], [base[1]])[0]
        Pv = Pv + np.array([base[0], gy + sc[1] * 0.35, base[1]])
        I = F.reshape(-1)
        I = facing(Pv, I, Pv[F].mean(1) - Pv.mean(0))
        mb.add(Pv, vnormals(Pv, I), np.c_[(Pv[:, 0] + Pv[:, 2]) / 2.5, -Pv[:, 1] / 2.5], I); n += 1
    if n: put_mesh('ROCKS', mb, 'rock')
    print('boulders', n)


# ============================================================== buildings
FACADES = [((232, 216, 184), (62, 92, 58)), ((228, 192, 132), (104, 72, 46)), ((226, 194, 178), (70, 96, 66)),
           ((236, 233, 224), (96, 70, 48)), ((234, 214, 150), (60, 86, 60)), ((222, 172, 140), (112, 80, 52))]
RUSTIC = [(196, 168, 140), (170, 168, 160)]


@cached
def tex_facade(wall, shutter, seed, rustic=False, garage=False):
    """1024x1024: top half = upper-floor pair of modules, bottom half = ground floor (window + door). 1 module = 3.2 m x 2.9 m"""
    S_ = 1024
    n = fft_noise(S_, 1.1, seed) * 0.35 + fft_noise(S_, 0.3, seed + 50) * 0.15
    img = colorize(n, np.array(wall) * 0.9, np.array(wall) * 1.03)
    wall = np.array(wall, float)
    for row in (0, 512):
        y = (np.arange(512)[:, None, None]) / 512
        img[row:row + 512] *= 1 - 0.10 * np.clip((y - 0.86) / 0.14, 0, 1)
        img[row:row + 14] = wall * 1.07                                # marcapiano / cornice
        img[row + 14:row + 18] = wall * 0.85
    def window(x, row):
        x0, x1, y0, y1 = x - 50, x + 50, row + 106, row + 335
        img[y0 - 12:y1 + 4, x0 - 10:x1 + 10] = wall * 1.12               # light stucco frame
        img[y1:y1 + 10, x0 - 14:x1 + 14] = (210, 205, 195)              # stone sill
        img[y1 + 10:y1 + 13, x0 - 14:x1 + 14] = wall * 0.7
        img[y0:y1, x0:x1] = (34, 33, 34)
        img[y0 + 4:y0 + 60, x0 + 6:x1 - 6] = (70, 78, 88)               # sky reflection
        img[y0:y1, x - 3:x + 3] = (228, 228, 222); img[y0 + 110:y0 + 116, x0:x1] = (228, 228, 222)
        for sx in (x0 - 62, x1 + 8):
            img[y0:y1, sx:sx + 54] = shutter
            img[y0:y1, sx + 52:sx + 54] = np.array(shutter) * 0.6
            for k in range(y0 + 6, y1, 11): img[k:k + 3, sx + 4:sx + 50] = np.array(shutter) * 0.72
    if not rustic:
        for x in (256, 768): window(x, 0)
        if not garage: window(256, 512)
        if garage:   # ground floor: roll-up garage door instead of the window
            gx0, gx1, gy0 = 256 - 150, 256 + 150, 512 + 175
            img[gy0 - 18:1024, gx0 - 18:gx1 + 18] = (196, 192, 184)
            img[gy0:1024, gx0:gx1] = (150, 150, 146)
            for k in range(gy0 + 6, 1024, 16): img[k:k + 4, gx0:gx1] = (120, 120, 116)
        # front door with stone frame
        x0, x1, y0, y1 = 768 - 70, 768 + 70, 512 + 150, 1024
        img[y0 - 22:y1, x0 - 22:x1 + 22] = (200, 196, 186)
        img[y0:y1, x0:x1] = (92, 62, 40)
        for k in range(x0 + 10, x1, 28): img[y0 + 10:y1 - 10, k:k + 3] = (70, 46, 30)
        img[y0 + 10:y0 + 70, x0 + 14:x1 - 14] = (40, 38, 38)            # transom
    else:
        img[60:150, 210:300] = (45, 40, 36); img[60:150, 724:814] = (45, 40, 36)
        img[512 + 120:1024, 600:930] = (70, 56, 44)                     # big barn door
        for k in range(612, 930, 36): img[512 + 130:1024, k:k + 4] = (52, 40, 32)
        img[512 + 108:512 + 120, 588:942] = wall * 0.75
    return dds.encode(np.clip(img, 0, 255).astype(np.uint8))


def min_rect(poly):
    from scipy.spatial import ConvexHull
    h = poly[ConvexHull(poly).vertices]
    best = None
    for k in range(len(h)):
        e = h[(k + 1) % len(h)] - h[k]; e = e / (np.linalg.norm(e) + 1e-12); nrm = np.array([-e[1], e[0]])
        pu = h @ e; pv = h @ nrm
        area = (pu.max() - pu.min()) * (pv.max() - pv.min())
        if best is None or area < best[0]:
            c = e * (pu.max() + pu.min()) / 2 + nrm * (pv.max() + pv.min()) / 2
            best = (area, c, e, nrm, (pu.max() - pu.min()) / 2, (pv.max() - pv.min()) / 2)
    area, c, e, nrm, a, b = best
    if b > a: e, nrm, a, b = nrm, -e, b, a
    return c, e, nrm, a, b, area


BUILDING_QA = []        # outline and base heights of every building (checked against the final terrain by check_terrain.py)


def offset_poly(poly, d):
    """polygon (counter-clockwise in x, z as used by build_buildings) with every side moved out by d[k]"""
    n = len(poly); a = poly; b = np.roll(poly, -1, 0); t = b - a; L = np.linalg.norm(t, axis=1, keepdims=True); t = t / np.maximum(L, 1e-9); o = np.c_[t[:, 1], -t[:, 0]]; out = []
    for k in range(n):
        j = k - 1; c = t[j][0] * t[k][1] - t[j][1] * t[k][0]; p0, p1 = a[j] + o[j] * d[j], a[k] + o[k] * d[k]
        q = p0 + t[j] * (((p1 - p0)[0] * t[k][1] - (p1 - p0)[1] * t[k][0]) / c) if abs(c) > 0.08 else a[k] + o[k] * max(d[j], d[k])
        v = q - a[k]; m = np.linalg.norm(v); lim = 1.6 * max(d[j], d[k], 0.02); out.append(a[k] + v * min(1, lim / max(m, 1e-9)))
    return np.array(out)


def poly_roof(ext, hmax, pitch):
    """hipped roof over any outline: one slope from every side, as high as the distance from the eaves; the points of the grid next
    to a ridge or a valley are moved onto it, so that it comes out straight.
    Returns (corners of the triangles x, z; height over the eaves; texture coordinates)"""
    from matplotlib.path import Path as MP
    n = len(ext); nx = np.roll(ext, -1, 0); t = nx - ext; L = np.linalg.norm(t, axis=1); t = t / np.maximum(L, 1e-9)[:, None]; o = np.c_[-t[:, 1], t[:, 0]]          # o: into the house
    st = max(0.95, math.sqrt(np.ptp(ext[:, 0]) * np.ptp(ext[:, 1])) / 13); B = np.concatenate([ext[k] + (nx[k] - ext[k]) * np.linspace(0, 1, max(1, int(math.ceil(L[k] / st))) + 1)[:-1, None] for k in range(n)])
    gx, gz = np.meshgrid(np.arange(ext[:, 0].min() + st / 2, ext[:, 0].max(), st), np.arange(ext[:, 1].min() + st / 2, ext[:, 1].max(), st))

    def dist(P):
        d = P[:, None] - ext[None]; u = np.clip((d * t).sum(-1), 0, L); return np.linalg.norm(d - u[..., None] * t, axis=2)
    path = MP(ext); G_ = np.c_[gx.ravel(), gz.ravel()]; G_ = G_[path.contains_points(G_)]
    if len(G_):
        for _ in range(2):
            D = dist(G_); k = np.argsort(D, 1)[:, :2]; r = np.arange(len(G_)); v = o[k[:, 0]] - o[k[:, 1]]; q2 = (v * v).sum(1); df = D[r, k[:, 1]] - D[r, k[:, 0]]; m = (q2 > 0.05) & (df < 0.62 * st * np.sqrt(q2))
            G2 = G_.copy(); G2[m] += v[m] * (df[m] / q2[m])[:, None]; ok = path.contains_points(G2); G_[ok] = G2[ok]
        keep = np.ones(len(G_), bool); pr = cKDTree(G_).query_pairs(0.45 * st, output_type='ndarray')
        for a, b in pr:
            if keep[a] and keep[b]: keep[b] = False
        G_ = G_[keep]; G_ = G_[dist(G_).min(1) > st * 0.40]
    P = np.r_[B, G_]
    try: T_ = Delaunay(P).simplices
    except Exception: return None
    ar = np.abs((P[T_[:, 1], 0] - P[T_[:, 0], 0]) * (P[T_[:, 2], 1] - P[T_[:, 0], 1]) - (P[T_[:, 1], 1] - P[T_[:, 0], 1]) * (P[T_[:, 2], 0] - P[T_[:, 0], 0])); T_ = T_[path.contains_points(P[T_].mean(1)) & (ar > 1e-3)]
    if not len(T_): return None
    h = np.minimum(dist(P).min(1) * pitch, hmax); h[:len(B)] = 0; k = np.argmin(dist(P[T_].mean(1)), 1); V = P[T_]; d = V - ext[k][:, None]
    return V.reshape(-1, 2), h[T_].reshape(-1), np.stack([(d * t[k][:, None]).sum(-1) / 3, -(d * o[k][:, None]).sum(-1) / 3], -1).reshape(-1, 2)


def build_buildings():
    from matplotlib.path import Path as MP
    groups = {}; OUTL = []                     # every building outline, to know which walls lean against another house
    for wid, w in WAYS.items():
        if 'building' not in w['tags']: continue
        q_ = [node_xz(n) for n in w['nodes'] if n in NODES]
        if len(q_) > 3: q_ = np.array(q_); OUTL.append((wid, MP(q_), q_.mean(0), np.linalg.norm(q_ - q_.mean(0), axis=1).max()))
    OKD = cKDTree(np.array([o_[2] for o_ in OUTL])) if OUTL else None; ORM = max([o_[3] for o_ in OUTL], default=0)

    def leaning(wid, a, b, out, reach=1.1):
        """is there another building right outside this side?"""
        P = np.concatenate([a + (b - a) * np.array([[0.15], [0.5], [0.85]]) + out * r_ for r_ in (0.25, reach)]); m = (a + b) / 2
        return any(OUTL[i][0] != wid and np.hypot(*(OUTL[i][2] - m)) < OUTL[i][3] + np.linalg.norm(b - a) / 2 + reach and OUTL[i][1].contains_points(P).any() for i in OKD.query_ball_point(m, min(ORM, 80) + np.linalg.norm(b - a) / 2 + reach))
    def G_(key): return groups.setdefault(key, [[], [], [], []])
    def put(key, P, N, UV, I):
        g = G_(key); g[0].append(np.asarray(P, float)); g[1].append(np.asarray(N, float)); g[2].append(np.asarray(UV, float)); g[3].append(np.asarray(I))
    nb = on_road = 0; PASSAGES = []          # roads that go through a house (OSM tunnel=building_passage): both ends of every piece, half width, heights
    for w in WAYS.values():
        t = w['tags']; ns = [n for n in w['nodes'] if n in NODES]
        if t.get('tunnel') != 'building_passage' or t.get('highway') not in ROADT or len(ns) < 2: continue
        q = np.array([node_xz(n) for n in ns])
        if near_dist(q[:, 0], q[:, 1]).min() > 450: continue
        q[0] -= (q[1] - q[0]) / (np.linalg.norm(q[1] - q[0]) + 1e-9) * 0.6; q[-1] += (q[-1] - q[-2]) / (np.linalg.norm(q[-1] - q[-2]) + 1e-9) * 0.6; y = road_under(q[:, 0], q[:, 1])
        for a, b, ya, yb in zip(q[:-1], q[1:], y[:-1], y[1:]): PASSAGES.append((a, b, min(side_hw(t), 2.2), ya, yb, float(np.linalg.norm(b - a))))
    RUSTIC_T = ('barn', 'farm_auxiliary', 'shed', 'industrial', 'warehouse', 'commercial', 'garage', 'garages', 'greenhouse',
                'hut', 'stable', 'cowshed', 'roof', 'carport', 'service')
    for wid, w in WAYS.items():
        t = w['tags']
        if 'building' not in t: continue
        ns = [n for n in w['nodes'] if n in NODES]
        if len(ns) < 4 or ns[0] != ns[-1]: continue
        poly = np.array([node_xz(n) for n in ns[:-1]])
        cen = poly.mean(0)
        dd = near_dist([cen[0]], [cen[1]])
        if dd[0] > 450: continue
        dense = np.concatenate([a_ + (b_ - a_) * np.linspace(0, 1, max(2, int(np.linalg.norm(b_ - a_) / 0.5)), endpoint=False)[:, None]
                                for a_, b_ in zip(poly, np.roll(poly, -1, 0))])
        pd, pi = road_dist(dense[:, 0], dense[:, 1])
        if (pd < HW[pi] + 0.6).any(): continue          # any part of the footprint on the asphalt -> skip
        if side_blocked(dense): on_road += 1; continue
        area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))
        if area < 10: continue
        hr = np.random.default_rng(int(wid))
        rustic = t.get('building') in RUSTIC_T or t.get('building') == 'collapsed' or (t.get('building') == 'yes' and area > 380)
        try: levels = float(t.get('building:levels'))
        except Exception: levels = (1 if area < 70 else int(hr.choice([2, 2, 2, 3]))) if not rustic else 1
        levels = max(1, int(math.ceil(levels - 0.01)))
        floor_h = 2.9 if not rustic else hr.uniform(4.0, 5.5)
        # ground along the whole outline (every 0.5 m), not only at the corners: a wall never spans a dip in the air
        yd = terrain_h(dense[:, 0], dense[:, 1]); yb = terrain_h(poly[:, 0], poly[:, 1])
        y0 = min(yd.min(), yb.min()) - 0.6; ybase = min(float(np.median(yd)) + 0.35, float(yd.min()) + 1.2)
        BUILDING_QA.append(dict(id=str(wid), y0=float(y0), ybase=float(ybase), y0_corners=float(yb.min() - 0.6),
                                outline=dense[::2].round(2).tolist()))
        yt = ybase + floor_h * levels + 0.25
        sgn = np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
        if sgn < 0: poly = poly[::-1]          # so that (dz, 0, -dx) of each edge points OUT of the building
        n = len(poly)
        if rustic: fkey = 'rustic%d' % (int(wid) % len(RUSTIC))
        else: fkey = ('facadeg%d' if hr.random() < 0.3 else 'facade%d') % (int(wid) % len(FACADES))
        near = dd[0] < 45 or ZONE is not None and zone_out(*cen) < ZONE_WALL          # solid wherever a car can get
        thru = [q_ for q_ in PASSAGES if np.hypot(*(q_[0] - cen)) < 80 + q_[5]]
        # walls: plinth (y0..ybase+0.4) + facade (ybase..yt)
        for k in range(n):
            a, b = poly[k], poly[(k + 1) % n]; L = np.linalg.norm(b - a)
            if L < 0.05: continue
            nn = np.array([b[1] - a[1], 0, -(b[0] - a[0])]) / L; open_ = False
            for p_, q_, w_, y_p, y_q, _ in thru:          # a road goes in under the house: dark archway, and this wall does not stop the cars
                M_ = np.c_[b - a, p_ - q_]; dt_ = np.linalg.det(M_)
                if abs(dt_) < 1e-6: continue
                u_, v_ = np.linalg.solve(M_, p_ - a)
                if not (0 <= u_ <= 1 and 0 <= v_ <= 1): continue
                open_ = True; c0, c1 = max(u_ * L - w_, 0.1), min(u_ * L + w_, L - 0.1); yr_ = y_p + (y_q - y_p) * v_; t_ = (b - a) / L; o_ = nn[[0, 2]] * 0.04
                Pp_ = np.array([[*(a + t_ * c_ + o_), h_] for c_, h_ in ((c0, yr_ - 0.3), (c1, yr_ - 0.3), (c1, min(yr_ + 3.4, yt - 0.3)), (c0, min(yr_ + 3.4, yt - 0.3)))])[:, [0, 2, 1]]
                put(('tunnel_dark', False), Pp_, [nn] * 4, [(0, 0)] * 4, facing(Pp_, np.array([0, 1, 2, 0, 2, 3]), nn))
            nmod = max(1, int(round(L / 3.2))) if L > 2.2 else L / 3.2
            um = nmod / 2.0
            quads = [('plinth', y0, ybase + 0.05, ((ybase + 0.05 - y0) / 2, 0), (0, 0), L / 2)]
            for fl in range(int(levels)):
                fy0 = ybase + fl * floor_h; fy1 = fy0 + floor_h + (0.25 if fl == int(levels) - 1 else 0)
                vtop = 0.5 if fl == 0 else 0.0
                quads.append((fkey, max(fy0, ybase + 0.05), fy1, (vtop + 0.5, vtop + 0.5 - (fy1 - fy0) / floor_h * 0.5 * 0 ), (vtop, vtop), um))
            for key, ya, yb_, (va, _x), (vb, _y), ur in quads:
                P = [(a[0], ya, a[1]), (b[0], ya, b[1]), (b[0], yb_, b[1]), (a[0], yb_, a[1])]
                if key == 'plinth': UV = [(0, va), (ur, va), (ur, 0), (0, 0)]
                else:
                    vb2 = va - (yb_ - ya) / floor_h * 0.5
                    UV = [(0, va), (ur, va), (ur, vb2), (0, vb2)]
                I = facing(np.array(P), np.array([0, 1, 2, 0, 2, 3]), nn)
                put((key, near and not open_), P, [nn] * 4, UV, I)
        c, e, nv, ha, hb, rarea = min_rect(poly)
        e3 = np.array([e[0], 0, e[1]]); n3 = np.array([nv[0], 0, nv[1]]); c3 = np.array([c[0], 0, c[1]])
        rect_ok = area / max(rarea, 1e-6) > 0.93            # only a real rectangle gets the two-slope roof, the others one of their own shape
        if rect_ok:   # the rectangular roof (+ eaves) must stay off the road
            rc = np.array([c + e * sx * (ha + 0.6) + nv * sz * (hb + 0.6) for sx in (-1, 1) for sz in (-1, 1)])
            rcd, rci = road_dist(rc[:, 0], rc[:, 1])
            if (rcd < HW[rci] + VERGE).any(): rect_ok = False
        pitch = 0.42 if not rustic else 0.26
        ov = 0.55 if not rustic else 0.35
        def box(key, cen_, du, dv, h0, h1, hu, hv):
            cs = [cen_ + du * a * hu + dv * b * hv for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            Pb = np.array([q_ + [0, h0, 0] for q_ in cs] + [q_ + [0, h1, 0] for q_ in cs]); Ib = []
            for f_ in range(4): a_, b_ = f_, (f_ + 1) % 4; Ib += [a_, b_, 4 + b_, a_, 4 + b_, 4 + a_]
            Ib += [4, 5, 6, 4, 6, 7, 0, 2, 1, 0, 3, 2]      # top and bottom (balconies are seen from below)
            tri_ = np.array(Ib).reshape(-1, 3); Ib = facing(Pb, np.array(Ib), Pb[tri_].mean(1) - (cen_ + [0, (h0 + h1) / 2, 0]))
            put(key, Pb, vnormals(Pb, Ib), np.c_[Pb[:, 0] * 0.3, Pb[:, 1] * 0.3], Ib)
        hip = rect_ok and not rustic and ha > hb * 1.05 and hr.random() < 0.5
        if rect_ok:
            # overhang side by side: none against the next house; the slab lies on the walls (12 cm), never level with their top
            e2_, n2_ = np.asarray(e, float), np.asarray(nv, float); cr_ = {(sx, sz): c + e2_ * sx * ha + n2_ * sz * hb for sx in (1, -1) for sz in (1, -1)}
            lean_ = {'A': any(leaning(wid, cr_[(sx, -1)], cr_[(sx, 1)], e2_ * sx) for sx in (1, -1)), 'B': any(leaning(wid, cr_[(-1, sz)], cr_[(1, sz)], n2_ * sz) for sz in (1, -1))}
            A_, B_ = ha + (0.02 if lean_['A'] else ov * 0.6), hb + (0.04 if lean_['B'] else ov)
            ridge = yt + pitch * hb + 0.12; eave = yt - pitch * (B_ - hb) + 0.12
            q = lambda u, v, y: c3 + e3 * u + n3 * v + np.array([0, y, 0])
            rl = max(A_ - B_, 0.3) if hip else A_
            for side in (1, -1):
                gc = (q(-A_, side * B_, 0) + q(A_, side * B_, 0)) / 2
                box(('gutter', False), gc, e3, n3, eave - 0.14, eave - 0.02, A_, 0.07)
                for end in (1, -1):
                    pc = q(end * (ha - 0.12), side * (hb + 0.07), 0)
                    box(('gutter', False), pc, e3, n3, ybase - 0.1, eave - 0.1, 0.05, 0.05)
            if hip:
                for side in (1, -1):
                    P = [q(-A_, side * B_, eave), q(A_, side * B_, eave), q(rl, 0, ridge), q(-rl, 0, ridge)]
                    nn = n3 * side * pitch + np.array([0, 1.0, 0]); nn /= np.linalg.norm(nn)
                    I = facing(np.array(P), np.array([0, 1, 2, 0, 2, 3]), nn)
                    put(('roof', False), P, [nn] * 4, [(0, 1), (2 * A_ / 3, 1), (rl / 1.5 + A_ / 3, 0), (A_ / 3 - rl / 1.5, 0)], I)
                for end in (1, -1):
                    P = [q(end * A_, -B_, eave), q(end * A_, B_, eave), q(end * rl, 0, ridge)]
                    nn = e3 * end * pitch + np.array([0, 1.0, 0]); nn /= np.linalg.norm(nn)
                    I = facing(np.array(P), np.array([0, 1, 2]), nn)
                    put(('roof', False), P, [nn] * 3, [(0, 1), (2 * B_ / 3, 1), (B_ / 3, 0)], I)
            # soffit (eave underside, seen from the street below) + fascia band around the eaves
            ring_ = [q(-A_, -B_, eave), q(A_, -B_, eave), q(A_, B_, eave), q(-A_, B_, eave)]
            Ps_ = np.array([q(sx * (A_ - 0.03), sz * (B_ - 0.03), eave - 0.12) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            put(('plinth', False), Ps_, [[0, -1, 0]] * 4, [(0, 0)] * 4, facing(Ps_, np.array([0, 1, 2, 0, 2, 3]), np.array([0, -1.0, 0])))
            for k2 in range(4):
                a3, b3 = ring_[k2], ring_[(k2 + 1) % 4]
                Pf = np.array([a3, b3, b3 - [0, 0.20, 0], a3 - [0, 0.20, 0]])
                nf = (a3 + b3) / 2 - c3; nf[1] = 0; nf /= np.linalg.norm(nf) + 1e-9
                put(('gutter', False), Pf, [nf] * 4, [(0, 0)] * 4, facing(Pf, np.array([0, 1, 2, 0, 2, 3]), nf))
            if not rustic and levels >= 2 and hr.random() < 0.55:
                # balcony on a real wall of the footprint (the min rectangle can be off the walls)
                ed = [(k2, float(np.linalg.norm(poly[(k2 + 1) % n] - poly[k2]))) for k2 in range(n)]
                ed = [e_ for e_ in ed if e_[1] >= 4.0]
                if ed:
                    k2, L2 = ed[int(hr.integers(len(ed)))]
                    a2, b2 = poly[k2], poly[(k2 + 1) % n]
                    du = np.array([b2[0] - a2[0], 0, b2[1] - a2[1]]) / L2
                    dv = np.array([b2[1] - a2[1], 0, -(b2[0] - a2[0])]) / L2          # outward (poly is CCW)
                    bw = min(2.4, L2 * 0.3); by = ybase + floor_h - 0.05
                    mid = np.array([a2[0], 0, a2[1]]) + du * hr.uniform(bw + 0.3, L2 - bw - 0.3)
                    bc = mid + dv * 0.53                       # slab from 3 cm inside the wall to 1.08 m out
                    tip = bc + dv * 0.55
                    tdd, tii = road_dist([tip[0]], [tip[2]])
                    if tdd[0] > HW[tii[0]] + VERGE + 0.5:
                        box(('plinth', False), bc, du, dv, by - 0.18, by, bw, 0.55)
                        masonry = hr.random() < 0.5
                        for cen_p, du_, hu_, dv_, hv_ in ((bc + dv * 0.49, du, bw, dv, 0.06),
                                                           (bc - du * (bw - 0.06), dv, 0.55, du, 0.06),
                                                           (bc + du * (bw - 0.06), dv, 0.55, du, 0.06)):
                            if masonry:
                                box(('plinth', False), cen_p, du_, dv_, by, by + 1.0, hu_, hv_)
                            else:
                                box(('plinth', False), cen_p, du_, dv_, by + 0.93, by + 1.03, hu_, 0.04)
                                a0 = cen_p - du_ * hu_; a1 = cen_p + du_ * hu_; L_ = 2 * hu_
                                Pq = np.array([a0 + [0, by, 0], a1 + [0, by, 0], a1 + [0, by + 0.95, 0], a0 + [0, by + 0.95, 0]])
                                nq = np.cross(a1 - a0, [0, 1, 0]); nq = nq / (np.linalg.norm(nq) + 1e-9)
                                put(('railing', False), np.r_[Pq, Pq], [nq] * 4 + [-nq] * 4, [(0, 1), (L_ / 1.6, 1), (L_ / 1.6, 0), (0, 0)] * 2,
                                    np.r_[facing(Pq, np.array([0, 1, 2, 0, 2, 3]), nq), facing(Pq, np.array([0, 1, 2, 0, 2, 3]), -nq) + 4])
            for side in ((1, -1) if not hip else ()):
                P = [q(-A_, side * B_, eave), q(A_, side * B_, eave), q(A_, 0, ridge), q(-A_, 0, ridge)]
                slope = math.hypot(B_, ridge - eave)
                UV = [(0, slope / 3), (2 * A_ / 3, slope / 3), (2 * A_ / 3, 0), (0, 0)]
                nn = n3 * side * pitch + np.array([0, 1.0, 0]); nn /= np.linalg.norm(nn)
                I = facing(np.array(P), np.array([0, 1, 2, 0, 2, 3]), nn)
                put(('roof', False), P, [nn] * 4, UV, I)
                # underside of the eaves
                Pu = np.array(P) - np.array([0, 0.10, 0])
                I2 = facing(Pu, np.array([0, 1, 2, 0, 2, 3]), -nn)
                put(('plinth', False), Pu, [-nn] * 4, [(0, 0)] * 4, I2)
            for end in ((1, -1) if not hip else ()):    # gable triangles
                P = [q(end * ha, -hb, yt - 0.02), q(end * ha, hb, yt - 0.02), q(end * ha, 0, ridge - 0.06)]
                nn = e3 * end
                I = facing(np.array(P), np.array([0, 1, 2]), nn)
                put((fkey, near), P, [nn] * 3, [(0, 0.03), (1, 0.03), (0.5, 0.02)], I)
            if not rustic and hr.random() < 0.6:   # chimney
                u = hr.uniform(-ha * 0.6, ha * 0.6)
                cb = q(u, hb * 0.25, 0); h0 = yt + pitch * hb * 0.75 - 0.3; h1 = ridge + 0.9
                for f in range(4):
                    ang = f * math.pi / 2; d1 = e3 * math.cos(ang) + n3 * math.sin(ang); d2 = e3 * math.cos(ang + math.pi / 2) + n3 * math.sin(ang + math.pi / 2)
                    P = [cb + d1 * 0.25 - d2 * 0.25 + [0, h0, 0], cb + d1 * 0.25 + d2 * 0.25 + [0, h0, 0], cb + d1 * 0.25 + d2 * 0.25 + [0, h1, 0], cb + d1 * 0.25 - d2 * 0.25 + [0, h1, 0]]
                    I = facing(np.array(P), np.array([0, 1, 2, 0, 2, 3]), d1)
                    put(('plinth', False), P, [d1] * 4, [(0, 0), (0.25, 0), (0.25, 0.5), (0, 0.5)], I)
        else:
            sd_ = np.array([0.03 if leaning(wid, poly[k], poly[(k + 1) % n], np.array([poly[(k + 1) % n][1] - poly[k][1], -(poly[(k + 1) % n][0] - poly[k][0])]) / max(np.linalg.norm(poly[(k + 1) % n] - poly[k]), 1e-6)) else ov * 0.8 for k in range(n)])
            ext = offset_poly(poly, sd_); rcd, rci = road_dist(ext[:, 0], ext[:, 1])
            if (rcd < HW[rci] + 0.4).any(): ext = offset_poly(poly, np.minimum(sd_, 0.05))
            r3 = poly_roof(ext, 1.6 if rustic and area > 380 else 3.4, pitch)
            if r3 is not None:              # flat faces: every triangle with its own corners
                Pq_, h_, uv_ = r3; V_ = np.c_[Pq_[:, 0], yt - 0.02 + h_, Pq_[:, 1]]; Ir = orient_up(V_, np.arange(len(V_))); f_ = V_[Ir].reshape(-1, 3, 3); fn_ = np.cross(f_[:, 1] - f_[:, 0], f_[:, 2] - f_[:, 0]); fn_ /= np.linalg.norm(fn_, axis=1, keepdims=True) + 1e-12
                put(('roof', False), V_[Ir], np.repeat(fn_, 3, 0), uv_[Ir], np.arange(len(V_)))
            # soffit + fascia (from below the roof was invisible)
            Ps_ = np.r_[np.c_[ext[:, 0], np.full(n, yt - 0.10), ext[:, 1]], np.c_[poly[:, 0], np.full(n, yt - 0.10), poly[:, 1]]]; Is_ = []           # underside of the eaves, between wall and edge
            for k2 in range(n): Is_ += [k2, (k2 + 1) % n, n + (k2 + 1) % n, k2, n + (k2 + 1) % n, n + k2]
            Is_ = facing(Ps_, np.array(Is_), np.array([0, -1.0, 0]))
            put(('plinth', False), Ps_, [[0, -1, 0]] * (2 * n), [(0, 0)] * (2 * n), Is_)
            for k2 in range(n):
                a3, b3 = ext[k2], ext[(k2 + 1) % n]
                Pf = np.array([[a3[0], yt - 0.02, a3[1]], [b3[0], yt - 0.02, b3[1]], [b3[0], yt - 0.24, b3[1]], [a3[0], yt - 0.24, a3[1]]])
                nf = np.array([b3[1] - a3[1], 0, -(b3[0] - a3[0])]); nf /= np.linalg.norm(nf) + 1e-9
                put(('gutter', False), Pf, [nf] * 4, [(0, 0)] * 4, facing(Pf, np.array([0, 1, 2, 0, 2, 3]), nf))
        nb += 1
    cnt = 0
    for (tex, near), (Ps, Ns, UVs, Is) in groups.items():
        allP, allN, allUV, allI, nv_ = [], [], [], [], 0
        def flush():
            nonlocal allP, allN, allUV, allI, nv_, cnt
            if not allP: return
            nm = ('1WALL_HOUSE_%03d' if near else 'HOUSE_%03d') % cnt
            add_node(nm, np.concatenate(allP), np.concatenate(allN), np.concatenate(allUV), np.concatenate(allI), tex)
            cnt += 1; allP, allN, allUV, allI, nv_ = [], [], [], [], 0
        for P, N, UV, I in zip(Ps, Ns, UVs, Is):
            allP.append(P); allN.append(N); allUV.append(UV); allI.append(I + nv_); nv_ += len(P)
            if nv_ > 50000: flush()
        flush()
    print('buildings', nb)
    print('houses left out because a side road runs through them: %d' % on_road)


# ============================================================== guardrails
def build_guardrails():
    """guardrails of the course. "guardrails" in the stage file:
       "osm"   only where OpenStreetMap has them (their real position, see build_osm_barriers)
       "auto"  (default) the same; where nobody has mapped any guardrail in the area, estimated on the real drops only
       "off"   none
       [["R", 1.20, 1.45], ...]  side, from km, to km: the ones you know, besides those of OSM"""
    vis = MB(); phys = MB(); nrail = 0; mode = CFG.get('guardrails', 'auto'); est = 0.0
    if mode == 'off': print('guardrails: off'); return
    rails = [q for k_, q in osm_barriers() if k_ == 'guard_rail']; real = sum(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q in rails)
    near_ = sum(w['tags'].get('barrier') == 'guard_rail' and road_dist(*np.array([node_xz(n) for n in w['nodes'] if n in NODES]).T)[0].min() < 400 for w in WAYS.values() if 'barrier' in w['tags'] and any(n in NODES for n in w['nodes']))
    mouths = side_mouths(1.5); km = (S - S[I_START]) / 1000
    for side in (1, -1):
        c_ = 0 if side > 0 else 1; o_base = side_offset(HW + 0.35, side); need = np.zeros(NS, bool)
        if isinstance(mode, list):
            for sd, a_, b_ in mode: need |= (km >= a_) & (km <= b_) & (str(sd).upper()[:1] == 'LR'[c_])
        elif mode == 'auto' and near_ < 3:
            def drop(o):
                o1 = (side_offset(HW + VERGE, side) + o) * side; return H + road_y(HW, HW) - dem_h(CX + LEFT[:, 0] * o1, CZ + LEFT[:, 1] * o1)
            need = (drop(5.0) > 3.0) & (drop(10.0) > 5.0) & (CLEAR > 9)          # a real drop: steeper than 1 in 2 for ten metres, no houses
            rx_ = CX + LEFT[:, 0] * o_base * side; rz_ = CZ + LEFT[:, 1] * o_base * side
            dpts, didx = KD.query(np.c_[rx_, rz_], k=80); other = np.zeros(NS, bool)
            for kk in range(80):
                oi = DIDX[didx[:, kk]]; other |= (np.abs(oi - np.arange(NS)) > 15) & (dpts[:, kk] < HW[oi] + VERGE + 4.0)
            need &= ~((np.sign(KAPPA) == -side) & (np.abs(KAPPA) > 1 / 45.0)) & ~other & ~ring_zone(14.0)
            need = binary_closing(need, np.ones(11)); need = binary_opening(need, np.ones(12)); need[:0 if ZONE else max(I_START - 20, 0)] = False
        # never across a side road, never twice, never on a bridge (it has its own parapet)
        need &= ~mouths[:, c_] & ~BRIDGE_D & ~COVERED
        if rails:
            dr = cKDTree(np.concatenate(rails)).query(np.c_[CX + LEFT[:, 0] * o_base * side, CZ + LEFT[:, 1] * o_base * side])[0]; need &= dr > 5.0
        need = binary_opening(need, np.ones(5)); est += need.sum() * STEP
        k = 0
        while k < NS:
            if not need[k]: k += 1; continue
            e = k
            while e + 1 < NS and need[e + 1]: e += 1
            idx = np.arange(k, min(e + 1, NS))
            o = o_base[idx] * side
            base = np.c_[CX[idx] + LEFT[idx, 0] * o, H[idx] + road_y(HW[idx], HW[idx]) - 0.03, CZ[idx] + LEFT[idx, 1] * o]
            n = len(idx)
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base[:, [0, 2]], axis=0), axis=1))]
            # W-beam: front & back faces, 0.45..0.78
            for face, dsgn in ((0, 1), (1, -1)):
                off = np.c_[LEFT[idx, 0], np.zeros(n), LEFT[idx, 1]] * (0.04 * side * dsgn * -1)
                lo = base + off + np.array([0, 0.45, 0]); hi = base + off + np.array([0, 0.78, 0])
                P = np.r_[lo, hi]; UV = np.r_[np.c_[L / 4, np.ones(n)], np.c_[L / 4, np.zeros(n)]]
                I = []
                for j in range(n - 1): I += [j, j + 1, n + j + 1, j, n + j + 1, n + j]
                want = np.repeat(np.c_[LEFT[idx[:-1], 0], np.zeros(n - 1), LEFT[idx[:-1], 1]] * (-side * dsgn), 2, 0)
                I = facing(P, np.array(I), want)
                Nn = np.repeat(np.c_[LEFT[idx, 0], np.zeros(n), LEFT[idx, 1]] * (-side * dsgn), 2, 0)
                vis.add(P, np.r_[Nn[0::2], Nn[0::2]], UV, I)
            # posts every 2 m (every sample)
            for j in range(0, n, 1):
                c = base[j] + np.array([LEFT[idx[j], 0], 0, LEFT[idx[j], 1]]) * 0.10 * side
                pb = np.array([[-0.05, 0, -0.05], [0.05, 0, -0.05], [0.05, 0, 0.05], [-0.05, 0, 0.05]])
                Pp = np.r_[c + pb + [0, -0.4, 0], c + pb + [0, 0.74, 0]]
                Ip = []
                for f in range(4): a_, b_ = f, (f + 1) % 4; Ip += [a_, b_, 4 + b_, a_, 4 + b_, 4 + a_]
                cen = c + [0, 0.2, 0]
                tri = np.array(Ip).reshape(-1, 3); want = Pp[tri].mean(1) - cen
                Ip = facing(Pp, np.array(Ip), want)
                vis.add(Pp, vnormals(Pp, Ip), np.c_[Pp[:, 0] * 0, Pp[:, 1] * 0], Ip)
            # physics wall: vertical strip (double sided)
            wall_prism(phys, base, -0.3, 1.1, 0.25)
            nrail += 1
            k = e + 1
    if nrail:
        put_mesh('GUARDRAILS', vis, 'armco'); put_mesh('1WALL_GUARDRAIL', phys, 'armco', cast_shadows=False, renderable=False)
    print('guardrails: %.0f m at their real position (OpenStreetMap), %.0f m %s' % (real, est, 'from the stage file' if isinstance(mode, list) else
          'ESTIMATED on the steepest drops (nobody has mapped any in this area: set "guardrails" in the stage file)' if est else 'estimated'))


# ============================================================== side roads (junctions)
SIDE_STRIPS = []      # side roads planned before the terrain (the ground is shaped around them), built after it


def ground0(X, Z):
    """ground height before the terrain mesh exists: DTM blended into the course edges like build_terrain does"""
    X = np.atleast_1d(np.asarray(X, float)); Z = np.atleast_1d(np.asarray(Z, float))
    return corridor_h(X, Z, dem_h(X, Z))[0]


class _Course:
    """the course as a surface: distance from the edge of the asphalt (< 0 inside), height, sample index"""
    def __init__(self, nodes):
        self.Q, self.S, self.H, self.HW, self.air = np.c_[CX, CZ], S, H, HW, BRIDGE | COVERED; self.lay = np.array([lay(WAYS[names0[s_][2]]['tags']) for s_ in SEG]); self.lo, self.hi = self.Q.min(0) - 12, self.Q.max(0) + 12
        self.nodes = [(n, float(S[road_dist([x], [z])[1][0]])) for n, (x, z) in nodes.items()]        # OSM nodes on the course and where
        self.gr = np.gradient(H, S); self.kd = cKDTree(self.Q)

    def around(self, V):
        """height just outside the edges, continuous also between the two legs of a hairpin"""
        d, j = self.kd.query(V, k=min(24, NS)); u = (d / HW[j]) ** 2; w = np.exp(-2.5 * (u - u.min(1)[:, None])); al = ((V[:, None] - self.Q[j]) * T[j]).sum(-1)
        return (w * (H[j] + road_y(HW[j], HW[j]) + self.gr[j] * np.clip(al, -4, 4))).sum(1) / w.sum(1)

    def __call__(self, V):
        dd, k = KD.query(V); i = DIDX[k]; al = ((V - np.c_[DCX, DCZ][k]) * T[i]).sum(1); sk = _dc[k]
        hw = np.interp(sk, S, HW); y = np.interp(sk, S, H); sl = np.interp(np.minimum(sk + 1, S[-1]), S, H) - np.interp(np.maximum(sk - 1, 0), S, H)
        e = dd - hw; end = ((k == 0) & (al < 0)) | ((k == len(_dc) - 1) & (al > 0))
        lat = np.sqrt(np.maximum(dd ** 2 - al ** 2, 0))
        e = np.where(end, np.where(lat < hw, np.abs(al), np.hypot(lat - hw, al)), e)           # nothing beyond the two ends
        y = y + sl / 2 * np.clip(al, -1, 1) + road_y(np.minimum(dd, hw), hw); k = TIGHT[i] > 0
        if k.any(): y[k] = course_y(V[k, 0], V[k, 1], i[k], np.minimum(dd, hw)[k])
        return np.where(COVERED[i], 99.0, e), y, i

    def nearest(self, p): k = KD.query(p)[1]; return np.array([DCX[k], DCZ[k]])
    def bridge(self, i): return BRIDGE[i]
    def is_end(self, i): return (i <= 2) | (i >= NS - 3)


COURSE_EDGES = []     # OSM node pairs the course is built on (for tools/check_roads.py)
SIDE_MOUTHS = []      # junctions of the side roads with the course: (point on the edge, half width)


def plan_side_roads():
    """centreline, cross-section and height of every side road, before the terrain is built (see road_network.py)"""
    global _SR
    SIDE_STRIPS.clear(); SIDE_MOUTHS.clear(); _SR = None
    built = (s0 >= s_orig[0]) & (s0 <= s_orig[-1])           # nodes of the route that are on the built course
    skip = set(frozenset(path[i:i + 2]) for i in range(len(path) - 1) if built[i] and built[i + 1])
    COURSE_EDGES[:] = [sorted(map(str, e)) for e in skip]
    on = set(n for n, b_ in zip(path, built) if b_); rings = set(n for rb in ROUNDABOUTS for n in rb['nodes'])
    ways = {}; xz = {}
    for wid, w in WAYS.items():
        t = w['tags']
        if t.get('highway') not in ROADT or t.get('area') == 'yes': continue
        ns = [n for n in w['nodes'] if n in NODES]
        if len(ns) < 2: continue
        if t.get('junction') in ('roundabout', 'circular') and rings & set(ns): continue      # built whole in build_roundabout_islands
        pts = np.array([node_xz(n) for n in ns])
        if ZONE:                 # every way with a part inside (its box: nodes can be far apart)
            (a0, b0), (a1, b1) = pts.min(0), pts.max(0)
            if max(ZONE[0] - a1, a0 - ZONE[1], ZONE[2] - b1, b0 - ZONE[3]) > ZONE_ROADS: continue
        elif road_dist(pts[:, 0], pts[:, 1])[0].min() > 700 and wid not in EXTRA_WAYS: continue
        ways[wid] = (ns, t); xz.update(zip(ns, pts))

    ends = {}                    # the road goes on beyond the two ends of the course: from the exact last cross-section
    for j, tail, i in ((int(np.argmax(built)) - 1, 0, 0), (len(built) - int(np.argmax(built[::-1])) - 1, 1, NS - 1)):
        if j < 0 or j + 1 >= len(path): continue
        a_, b_ = path[j], path[j + 1]; wid = names0[j][2]; k = '_end%d' % i; out_ = b_ if tail else a_
        skip.add(frozenset((a_, b_))); xz[k] = np.array([CX[i], CZ[i]]); xz[out_] = np.array(node_xz(out_)); on.add(k)
        if np.linalg.norm(xz[k] - xz[out_]) > 1: ways[(wid, k)] = ([k, out_], WAYS[wid]['tags']); ends[k] = (float(HW[i]), LEFT[i])

    def near(q, wid):
        """within 220 m of the course, then on to 450 m so that no road ends in the middle of a field close by"""
        if ZONE: return zone_out(q[:, 0], q[:, 1]) < ZONE_ROADS
        dd = road_dist(q[:, 0], q[:, 1])[0]; de = extra_dist(q[:, 0], q[:, 1]); ex = np.array([w in EXTRA_WAYS for w in wid])
        core = (dd < 220) | (de < np.where(ex, 400, 120)); wide = core | (dd < 450); out = np.zeros(len(q), bool)
        for a_, b_, v_ in ((r[0], r[-1] + 1, wide[r[0]]) for r in np.split(np.arange(len(q)), np.where(np.diff(wide.astype(int)) != 0)[0] + 1)):
            if v_ and core[a_:b_].any(): out[a_:b_] = True
        return out

    arms = [a_ for rb in ROUNDABOUTS for a_ in (rb.get('pkg') or {}).get('arms', []) if not a_['course']]
    pkg = lambda V: (pkg_sdf(V[:, 0], V[:, 1]), np.nan_to_num(pkg_h(V[:, 0], V[:, 1])), None)
    strips, mouths = road_network.plan(ways, xz, skip, on, _Course({n: xz[n] if n in xz else node_xz(n) for n in on}), pkg, arms, lambda V: ground0(V[:, 0], V[:, 1]), side_hw, side_kind, near, ends, walls=house_walls())
    SIDE_MOUTHS.extend(mouths)
    todo = strips[::-1]; crumbs = 0
    while todo:
        st = todo.pop(); n = len(st['q']); l_ = st['q'] + st['lf'] * st['wl'][:, None]; r_ = st['q'] - st['lf'] * st['wr'][:, None]
        # left and right edge, then the three inner points used only where the surface is not flat across (junctions)
        u5 = np.array([0, .25, .5, .75, 1.0]); X5 = np.stack([l_, st['q'] + st['lf'] * st['wl'][:, None] / 2, st['q'], st['q'] - st['lf'] * st['wr'][:, None] / 2, r_])
        P5 = np.stack([X5[..., 0], st['y5'], X5[..., 1]], -1); od = [0, 4, 1, 2, 3]; row = {k: od.index(k) * n for k in range(5)}; I = []
        for j in range(n - 1):
            for a_, b_ in (((0, 1), (1, 2), (2, 3), (3, 4)) if st['bent'][j] or st['bent'][j + 1] else ((0, 4),)):
                a0, b0 = row[a_] + j, row[b_] + j; I += [a0, a0 + 1, b0 + 1, a0, b0 + 1, b0]
        P, UV, I = P5[od].reshape(-1, 3), np.c_[np.repeat(u5[od], n), np.tile(st['sl'] / 12, 5)], np.array(I); e5 = st['e5'][od].ravel()
        if (e5 < 0).any(): P, UV, I = road_network.clip(P, UV, I, e5)
        if not len(I): continue
        if len(P) > 5 * n and not st.get('tidy'):
            new = road_network.no_crumbs(st, P, I, UV)
            if new: crumbs += 1; todo.append(new); continue
        st.update(P=P, I=orient_up(P, I), UV=UV)
        SIDE_STRIPS.append(st)
    tri_ = np.concatenate([nd.mesh.pos[nd.mesh.idx.reshape(-1, 3)].astype(float) for nd in NODES_OUT if nd.name.startswith('1ROAD_')])
    print('side roads: edges welded to the road they join (largest correction %.0f cm), %d corners past the junction left out' % (100 * road_network.weld(SIDE_STRIPS, tri_), crumbs))


def _side_rows():
    """cross-sections of all the side roads (not bridges) in flat arrays"""
    st = [s_ for s_ in SIDE_STRIPS if not s_['bridge']]
    if not st: return None
    c = {k: np.concatenate([s_[k] for s_ in st]) for k in ('q', 'tg', 'lf', 'wl', 'wr', 'yl', 'yr', 'sl')}
    c['y'] = (c['yl'] * c['wr'] + c['yr'] * c['wl']) / (c['wl'] + c['wr'])
    c['grade'] = np.concatenate([np.gradient((s_['yl'] + s_['yr']) / 2, s_['sl']) for s_ in st])
    c['sid'] = np.concatenate([np.full(len(s_['q']), k) for k, s_ in enumerate(st)]); c['six'] = np.concatenate([np.arange(len(s_['q'])) for s_ in st])
    return c


def side_strip_index(with_ids=False):
    """KD-tree over side-road centreline points (not bridges): (tree, height, half width[, strip id, index in strip])"""
    c = _side_rows()
    if c is None: return (None,) * (5 if with_ids else 3)
    out = (cKDTree(c['q']), c['y'], np.maximum(c['wl'], c['wr'])); return out + (c['sid'], c['six']) if with_ids else out


_SR = None
def side_rows_tree():
    """_side_rows and its KD-tree, computed once (the side roads do not change after plan_side_roads)"""
    global _SR
    if _SR is None:
        c = _side_rows(); _SR = (c, cKDTree(c['q']) if c is not None else None)
        if c is not None: c['end'] = np.concatenate([np.minimum(s_['sl'] - s_['sl'][0], s_['sl'][-1] - s_['sl']) for s_ in SIDE_STRIPS if not s_['bridge']])          # metres to the nearer end of the strip
    return _SR


def side_out(P):
    """distance of the points (x, z) from the edge of the nearest side road: 0 on its asphalt, inf beyond 40 m"""
    P = np.asarray(P, float).reshape(-1, 2); c, kd_ = side_rows_tree()
    if c is None or not len(P): return np.full(len(P), np.inf)
    return np.concatenate([_side_eval(c, kd_, P[a:a + 50000])[3].min(1) for a in range(0, len(P), 50000)])


def side_blocked(P):
    """does this outline (a point every 50 cm) cross the middle of a side road? A wall at the edge of the road is a narrow street, not an obstacle"""
    c, kd_ = side_rows_tree()
    if c is None: return False
    dk, j = kd_.query(P, k=min(6, len(c['q'])), distance_upper_bound=3.0); ok = np.isfinite(dk); j = np.minimum(j, len(c['q']) - 1); d = P[:, None] - c['q'][j]
    ok &= c['end'][j] > 4.0          # (a drive that ends at the house)
    ok = ok & (np.abs((d * c['tg'][j]).sum(-1)) < 1.1) & (np.abs((d * c['lf'][j]).sum(-1)) < 0.95)
    if not ok.any(): return False
    if (ok & (np.abs((d * c['lf'][j]).sum(-1)) < 0.45)).any(): return True
    from matplotlib.path import Path
    return bool(Path(P).contains_points(c['q'][np.unique(j[ok])]).any())          # the road goes in; one that only runs along the wall stays outside


def room_above(Q, y):
    """height over y of the lowest road that passes above the points Q (inf = none): what stands there must stay under its asphalt"""
    dd, ii = road_dist(Q[:, 0], Q[:, 1]); m = (dd < HW[ii] + VERGE) & (H[ii] > y + 2.0); r = float((H[ii][m] - y).min()) if m.any() else np.inf
    c, kd_ = side_rows_tree()
    if c is not None:
        ds, j = kd_.query(Q); m = (ds < np.maximum(c['wl'], c['wr'])[j] + 0.5) & (c['y'][j] > y + 2.0)
        if m.any(): r = min(r, float((c['y'][j][m] - y).min()))
    return r


def road_under(X, Z):
    """height of the asphalt of the nearest road, course or side road"""
    dd, ii = road_dist(X, Z); c, kd_ = side_rows_tree()
    if c is None: return H[ii]
    ds, j = kd_.query(np.c_[X, Z]); return np.where(ds < dd, c['y'][j], H[ii])


def side_ground(P, base, K=None):
    """ground shaped around the side roads: 6 cm under the edges (also where the road leans), back to `base` over 9 m. Two
    different roads close to each other (parallel streets on a slope) both pull, weighted: no jump half way between them."""
    c = _side_rows()
    if c is None: return base
    kd_ = cKDTree(c['q']); h = base.copy()
    for a in range(0, len(P), 50000):
        p = P[a:a + 50000]; fin, j, al, e, y = _side_eval(c, kd_, p); r = np.arange(len(p)); sc = e + 0.05 * np.abs(al); i1 = np.argmin(sc, 1)
        oth = fin & ((c['sid'][j] != c['sid'][j[r, i1]][:, None]) | (np.abs(c['sl'][j] - c['sl'][j[r, i1]][:, None]) > 16))
        i2 = np.argmin(np.where(oth, sc, np.inf), 1); has2 = oth.any(1)
        def pull(i_, ok_):
            e_ = np.where(ok_, e[r, i_], np.inf); t = np.clip((e_ - 0.3) / 9.0, 0, 1); t = t * t * (3 - 2 * t)
            return np.where(np.isfinite(e_), 1 - t, 0.0), y[r, i_] - 0.06, e_
        w1, y1, e1 = pull(i1, fin[:, 0]); w2, y2, e2 = pull(i2, has2)
        w2 = np.where(e2 < 0.3, 1.0, w2) * (w1 < 0.999)        # on the road itself only that road counts
        b_ = base[a:a + 50000]; h[a:a + 50000] = b_ + (w1 * (y1 - b_) + w2 * (y2 - b_)) / np.maximum(w1 + w2, 1.0)
    for st in SIDE_STRIPS:              # bridges: the ground stays under the deck (the DTM often has the road level there)
        if not st['bridge']: continue
        d, j = cKDTree(st['q']).query(P, distance_upper_bound=st['hw'].max() + 5.0); m = np.isfinite(d)
        if m.any(): e = np.maximum(d[m] - st['hw'][j[m]] - 0.6, 0); h[m] = np.minimum(h[m], (np.minimum(st['yl'], st['yr'])[j[m]] - 0.35) + 0.9 * e)
    return h if K is None else np.where(K == 1, base, h)


def _side_eval(c, kd_, p):
    """nearest cross-sections of the side roads for every point: valid, row, position along it, distance outside the edge, height"""
    dk, j = kd_.query(p, k=min(32, len(c['q'])), distance_upper_bound=40.0); fin = np.isfinite(dk); j = np.minimum(j, len(c['q']) - 1)
    d = p[:, None] - c['q'][j]; al = (d * c['tg'][j]).sum(-1); la = (d * c['lf'][j]).sum(-1); w = np.where(la >= 0, c['wl'][j], c['wr'][j])
    e = np.hypot(np.maximum(np.abs(la) - w, 0), np.maximum(np.abs(al) - 1.05, 0)); e = np.where(fin, e, np.inf)
    y = c['y'][j] + c['grade'][j] * np.clip(al, -1.5, 1.5) + (np.where(la >= 0, c['yl'][j], c['yr'][j]) - c['y'][j]) * np.clip(np.abs(la) / np.maximum(w, 0.1), 0, 1)
    return fin, j, al, e, y


def lower_verges(VE):
    """the grass verge of the course goes under the side roads that join it (no strip of grass across the junction)"""
    c = _side_rows()
    if c is None: return
    kd_ = cKDTree(c['q']); n_ = 0
    def low(P):
        k = np.where(kd_.query(P[:, [0, 2]], distance_upper_bound=12.0)[0] < 12)[0]
        if not len(k): return 0
        fin, j, al, e, y = _side_eval(c, kd_, P[k][:, [0, 2]]); b = np.argmin(e + 0.05 * np.abs(al), 1); r = np.arange(len(k)); m = (e[r, b] < 0.05) & (np.abs(y[r, b] - P[k, 1]) < 0.6)
        P[k[m], 1] = np.minimum(P[k[m], 1], y[r, b][m] - 0.05); return int(m.sum())
    for nd in NODES_OUT:
        if nd.name.startswith('1GRASS_VERGE_'): n_ += low(nd.mesh.pos)
    for side in VE: low(VE[side])
    print('junctions with the course: %d, %d verge points lowered under them' % (len(SIDE_MOUTHS), n_))


def build_side_roads():
    MBS = {'road_side': MB(), 'road_edge': MB(), 'road_centre': MB(), 'road_dirt': MB()}; cnt = 0; SK = MB(); PD, PF, PW = MB(), MB(), MB()
    pref = lambda m: '1DIRT_SIDE' if m == 'road_dirt' else '1ROAD_SIDE'
    for st in SIDE_STRIPS:
        P, UV, I, mname, lf, sl = st['P'], st['UV'], st['I'], st['mname'], st['lf'], st['sl']; n = len(st['q'])
        l_, r_ = P[:n, [0, 2]], P[n:2 * n, [0, 2]]
        mb = MBS[mname]; used, inv = np.unique(I, return_inverse=True)
        if mb.nv + len(used) > 65535: NODES_OUT.append(kn5.Node('%s_%02d' % (pref(mname), cnt), mesh=mb.mesh(mname))); cnt += 1; mb = MBS[mname] = MB()
        mb.add(P[used], vnormals(P[used], inv) if ZONE else np.tile([0, 1, 0], (len(used), 1)), UV[used], inv)
        for e_, sd_, ye_ in ((l_, 1, P[:n, 1]), (r_, -1, P[n:2 * n, 1])):   # skirt down to the ground on both edges (no see-through gap)
            top = np.c_[e_[:, 0], ye_, e_[:, 1]]
            bot = np.c_[e_[:, 0] + lf[:, 0] * sd_ * 0.35, ye_ - 0.7, e_[:, 1] + lf[:, 1] * sd_ * 0.35]
            Ps = np.r_[top, bot]; Is = []
            for j in range(n - 1): Is += [j, j + 1, n + j + 1, j, n + j + 1, n + j]
            out = np.c_[lf[:, 0] * sd_, np.full(n, 0.4), lf[:, 1] * sd_]
            Is = facing(Ps, np.array(Is), np.repeat(out[:-1], 2, 0))
            SK.add(Ps, np.r_[out, out], np.c_[np.r_[sl, sl] / 6, np.r_[np.zeros(n), np.ones(n) * 0.2]], Is)
        for on_, k, k1 in ((st['portal'][0], 0, 1), (st['portal'][1], n - 1, n - 2)):          # tunnel mouth: dark opening in a concrete front
            if not on_: continue
            c_, d_ = (l_[k] + r_[k]) / 2, st['q'][k] - st['q'][k1]; d_ = d_ / (np.linalg.norm(d_) + 1e-9); u_ = np.array([d_[1], -d_[0]]); w_ = np.linalg.norm(l_[k] - r_[k]) / 2 + 0.5; y_ = min(P[k, 1], P[n + k, 1])
            top_ = min(6.0, room_above(np.array([c_ + u_ * a + d_ * b for a in np.linspace(-w_ - 4.0, w_ + 4.0, 13) for b in np.linspace(-1.0, 12.0, 14)]), y_) - 0.6)
            if top_ < 2.2: continue          # no room for a mouth under the road above
            open_ = min(4.6, top_ - 0.5)
            def panel(m_, a0, a1, h0, h1, back):
                Q = np.array([[*(c_ + u_ * a - d_ * back), h] for a, h in ((a0, h0), (a1, h0), (a1, h1), (a0, h1))])[:, [0, 2, 1]]; N = np.array([-d_[0], 0, -d_[1]])
                m_.add(Q, np.tile(N, (4, 1)), np.array([[a0, -h0], [a1, -h0], [a1, -h1], [a0, -h1]]) / 4, facing(Q, np.array([0, 1, 2, 0, 2, 3]), N))
            panel(PD, -w_, w_, y_ - 0.5, y_ + open_, 0.0)
            wall_prism(PW, np.array([[*(c_ + u_ * a + d_ * 0.5), y_] for a in np.linspace(-w_ - 3.5, w_ + 3.5, 5)])[:, [0, 2, 1]], -1.5, top_, 0.6)          # (nobody drives through the dark panel)
            for a0, a1, h0, h1 in ((-w_ - 3.5, -w_, y_ - 1.5, y_ + top_), (w_, w_ + 3.5, y_ - 1.5, y_ + top_), (-w_, w_, y_ + open_, y_ + top_)): panel(PF, a0, a1, h0, h1, 0.15)
            for a0, a1, h0, h1, N in ((-w_ - 3.5, -w_ - 3.5, y_ - 1.5, y_ + top_, [-u_[0], 0, -u_[1]]), (w_ + 3.5, w_ + 3.5, y_ - 1.5, y_ + top_, [u_[0], 0, u_[1]]), (-w_ - 3.5, w_ + 3.5, y_ + top_, y_ + top_, [0, 1, 0])):
                e0, e1 = c_ + u_ * a0 - d_ * 0.15, c_ + u_ * a1 - d_ * 0.15; b_ = d_ * 11.0       # sides and top go back into the slope
                Q = np.array([[e0[0], h0, e0[1]], [e1[0], h1, e1[1]], [e1[0] + b_[0], h1, e1[1] + b_[1]], [e0[0] + b_[0], h0, e0[1] + b_[1]]]); PF.add(Q, np.tile(N, (4, 1)), np.array([[0, 0], [0, 1], [2.7, 1], [2.7, 0]]), facing(Q, np.array([0, 1, 2, 0, 2, 3]), np.array(N, float)))
        if mb.nv > 50000:
            NODES_OUT.append(kn5.Node('%s_%02d' % (pref(mname), cnt), mesh=mb.mesh(mname))); cnt += 1; MBS[mname] = MB()
    for mname, mb in MBS.items():
        if mb.nv: NODES_OUT.append(kn5.Node('%s_%02d' % (pref(mname), cnt), mesh=mb.mesh(mname))); cnt += 1
    if PD.nv: put_mesh('TUNNEL_DARK', PD, 'tunnel_dark', cast_shadows=False); put_mesh('TUNNEL_FRONTS', PF, 'plinth'); put_mesh('1WALL_TUNNELS', PW, 'plinth', cast_shadows=False, renderable=False)
    if SK.nv:
        Pk = np.concatenate(SK.p); Ik = np.concatenate(SK.i).astype(np.int64); Nk = np.concatenate(SK.n); Uk = np.concatenate(SK.uv)
        for k, (used, inv) in enumerate(chunk_by_xy(Pk, Ik, 300.0)):
            add_node('SIDE_SKIRT_%03d' % k, Pk[used], Nk[used], Uk[used], inv, 'grass_dk', cast_shadows=False)


def build_side_parapets():
    """bridges of the side roads: a parapet on each edge where the ground is more than 1.2 m lower, open where another road joins"""
    if not any(s_['bridge'] for s_ in SIDE_STRIPS): return
    Q = np.concatenate([s_['q'] for s_ in SIDE_STRIPS] + [np.c_[CX, CZ]]); Y = np.concatenate([s_['y5'][2] for s_ in SIDE_STRIPS] + [H]); R = np.concatenate([np.maximum(s_['wl'], s_['wr']) for s_ in SIDE_STRIPS] + [HW])
    own = np.concatenate([np.full(len(s_['q']), k) for k, s_ in enumerate(SIDE_STRIPS)] + [np.full(NS, -1)]); kd = cKDTree(Q); vis, phys = MB(), MB(); m = 0.0
    for k, st in enumerate(SIDE_STRIPS):
        n = len(st['q'])
        if not st['bridge'] or n < 3: continue
        for row, sg in ((slice(0, n), 1), (slice(n, 2 * n), -1)):
            e = st['P'][row] + np.c_[st['lf'][:, 0], np.zeros(n), st['lf'][:, 1]] * 0.26 * sg; o = e + np.c_[st['lf'][:, 0], np.zeros(n), st['lf'][:, 1]] * 1.4 * sg
            up = e[:, 1] - terrain_h(o[:, 0], o[:, 2]) > 1.2; d, j = kd.query(e[:, [0, 2]], k=min(24, len(Q)))
            up &= ~((own[j] != k) & (d < R[j] + 0.4) & (np.abs(Y[j] - e[:, 1:2]) < 2.5)).any(1)
            for r in np.split(np.arange(n), np.where(np.diff(up.astype(int)) != 0)[0] + 1):
                if not up[r[0]] or len(r) < 2: continue
                wall_prism(vis, e[r], -0.9, 0.95, 0.3); wall_prism(phys, e[r], -0.3, 1.2, 0.3); m += float(np.linalg.norm(np.diff(e[r], axis=0), axis=1).sum())
    if vis.nv: put_mesh('SIDE_PARAPETS', vis, 'plinth'); put_mesh('1WALL_SIDE_PARAPETS', phys, 'plinth', cast_shadows=False, renderable=False)
    print('parapets on the bridges of the side roads: %.0f m' % m)


def side_mouths(margin=0.0):
    """course samples where a side road joins: (NS, 2) left, right"""
    acc = np.zeros((NS, 2), bool)
    for q, w in SIDE_MOUTHS:
        j = int(road_dist([q[0]], [q[1]])[1][0]); sg = (q - np.array([CX[j], CZ[j]])) @ LEFT[j]
        r = int(math.ceil((w + margin) / STEP)); acc[max(0, j - r):j + r + 1, 0 if sg > 0 else 1] = True
    return acc


def build_road_lines():
    """painted lines of the course: strips of constant width laid on the asphalt (non-physical), so they follow the real
    width of the road. Edge lines are dashed 1/1 across side roads, all lines stop at the roundabout packages."""
    lift = 0.012; mb = MB(); w_c = np.where(np.isin([t.get('highway') for t in COURSE_TAGS], ['primary', 'secondary', 'tertiary']), 0.12, 0.10)
    free = ~COVERED
    urban = np.array([t.get('highway') in ('residential', 'living_street') for t in COURSE_TAGS])
    urban |= gaussian_filter1d((CLEAR < 15).astype(float), 60 / STEP, mode='nearest') > 0.4

    def row(o, side):
        """line at offset o from the centre: on the same cross-section as the road mesh"""
        x, z = CX + LEFT[:, 0] * o * side, CZ + LEFT[:, 1] * o * side; return np.c_[x, course_y(x, z, np.arange(NS), o) + lift, z]

    def strip(a, b, s0, s1, ok):
        """quad strip between two rows from s0 to s1, following the mesh rows"""
        i0, i1 = np.searchsorted(S, s0, 'right'), np.searchsorted(S, s1, 'left')
        if not ok[max(i0 - 1, 0):i1 + 1].all(): return
        s = np.r_[s0, S[i0:i1], s1]; s = s[np.r_[True, np.diff(s) > 0.02]]
        if len(s) < 2: return
        P = np.stack([np.stack([np.interp(s, S, r[:, k]) for k in range(3)], 1) for r in (a, b)], 1).reshape(-1, 3)
        mb.add(P, np.tile([0, 1, 0], (len(P), 1)), np.c_[np.repeat(s / 2, 2), np.tile([0, 0.25], len(s))], orient_up(P, strip_tris(len(s), 2)))

    # --- centre line
    ca, cb = row(w_c / 2, 1), row(w_c / 2, -1); nc = 0
    for s0, s1 in road_profile.dashes(LINES, urban, S): strip(ca, cb, s0, s1, free); nc += 1
    # --- edge lines
    acc = side_mouths()                              # side road joining here (left, right)
    w_e = np.where(w_c > 0.11, 0.15, 0.12)
    for c, side in ((0, 1), (1, -1)):
        lim = side_offset(HW, side)
        a, b = row(np.maximum(lim - 0.12, 0.3), side), row(np.maximum(lim - 0.12 - w_e, 0.2), side)
        full = np.c_[CX + LEFT[:, 0] * lim * side, H, CZ + LEFT[:, 1] * lim * side]
        moved = np.linalg.norm(unfold(full, T) - full, axis=1) > 0.05
        ok = free & (LINES > 0) & (lim > HW - 0.02) & ~(np.convolve(moved, np.ones(5), 'same') > 0)
        idx = np.where(ok)[0]
        for s_, e_ in road_profile._runs((~ok & free & (LINES > 0)).astype(int)):       # for the log: places to look at
            if not ok[s_] and free[s_] and LINES[s_] > 0 and (e_ - s_) * STEP > 15:
                print('  no %s edge line at km %.2f-%.2f (inside of a tight bend)' % ('left' if side > 0 else 'right', (S[s_] - S[I_START]) / 1000, (S[e_ - 1] - S[I_START]) / 1000))
        if not len(idx): continue
        for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            for x, y in road_profile._runs(acc[run, c].astype(int)):
                s0, s1 = S[run[x]], S[run[min(y, len(run) - 1)]]
                if not acc[run[x], c]: strip(a, b, s0, s1, ok); continue
                for s_ in np.arange(s0 + 1.0, s1, 2.0): strip(a, b, s_, min(s_ + 1.0, s1), ok)
    if not mb.nv: return
    P = np.concatenate(mb.p); N = np.concatenate(mb.n); U = np.concatenate(mb.uv); I = np.concatenate(mb.i).astype(np.int64)
    for k, (used, inv) in enumerate(chunk_by_xy(P, I, 300.0)):
        add_node('COURSE_LINES_%03d' % k, P[used], N[used], U[used], inv, 'line', cast_shadows=False)
    print('road lines: solid centre %.0f%%, dashed %.0f%%, edge only %.0f%%, none %.0f%%' % tuple(100 * np.mean(LINES == k) for k in (3, 2, 1, 0)))


# ============================================================== stage furniture
def frame(i, o=0.0, back=0.0):
    """position on the road at sample i, lateral offset o (+left), and the forward / left vectors"""
    f = np.array([T[i, 0], 0, T[i, 1]]); l = np.array([LEFT[i, 0], 0, LEFT[i, 1]])
    p = np.array([CX[i], H[i], CZ[i]]) + l * o - f * back
    return p, f, l


def dummy_matrix(p, f):
    up = np.array([0, 1.0, 0]); x = np.cross(up, f); x /= np.linalg.norm(x)
    M = np.eye(4, dtype=np.float32); M[0, :3] = x; M[1, :3] = up; M[2, :3] = f; M[3, :3] = p
    return M


def panel(mb, c, f, w, h, y0, facing_dir):
    """vertical board centred at c (ground point), facing facing_dir (unit), width w, height h, bottom at y0"""
    rt = np.cross(np.array([0, 1.0, 0]), facing_dir); rt /= np.linalg.norm(rt)
    P = np.array([c - rt * w / 2 + [0, y0, 0], c + rt * w / 2 + [0, y0, 0], c + rt * w / 2 + [0, y0 + h, 0], c - rt * w / 2 + [0, y0 + h, 0]])
    I = facing(P, np.array([0, 1, 2, 0, 2, 3]), facing_dir)
    mb.add(P, [facing_dir] * 4, [(0, 1), (1, 1), (1, 0), (0, 0)], I)
    # back side grey
    return P


def build_furniture():
    if not ZONE: build_signs()
    if not ZONE or TAPPE: build_arrows()
    # AC dummies
    for k in range(4):
        i = max(I_START - 2 - k * 4, 0)
        p, f, l = frame(i)
        p = p + np.array([0, 0.3, 0])
        M = dummy_matrix(p, f)
        NODES_OUT.append(kn5.Node('AC_START_%d' % k, matrix=M))
        NODES_OUT.append(kn5.Node('AC_PIT_%d' % k, matrix=M.copy()))
    p, f, l = frame(max(I_START - 2, 0)); NODES_OUT.append(kn5.Node('AC_HOTLAP_START_0', matrix=dummy_matrix(p + [0, 0.3, 0], f)))
    for nm, i in (('AC_AB_START', I_START), ('AC_AB_FINISH', I_FINISH)):
        p, f, l = frame(i)
        NODES_OUT.append(kn5.Node(nm + '_L', matrix=dummy_matrix(p + l * (HW[i] + 1.5) + [0, 1, 0], f)))
        NODES_OUT.append(kn5.Node(nm + '_R', matrix=dummy_matrix(p - l * (HW[i] + 1.5) + [0, 1, 0], f)))
    i_mid = (I_START + I_FINISH) // 2
    p, f, l = frame(i_mid)
    NODES_OUT.append(kn5.Node('AC_TIME_0_L', matrix=dummy_matrix(p + l * (HW[i_mid] + 1.5) + [0, 1, 0], f)))
    NODES_OUT.append(kn5.Node('AC_TIME_0_R', matrix=dummy_matrix(p - l * (HW[i_mid] + 1.5) + [0, 1, 0], f)))


ARROWS = (0, 45, 90, -45, -90)


def build_arrows():
    """the way to go on a special stage: a yellow arrow 30 m before every junction and roundabout, and a second one across the junction
    where the stage turns off. The surrounding roads can be driven too, so the stage must be recognisable"""
    kd_, _, _, sid, _ = side_strip_index(with_ids=True); st_ = [s_ for s_ in SIDE_STRIPS if not s_['bridge']]; hw_ = house_walls(); ev = []; ang = lambda a, b: math.degrees(math.atan2(T[b] @ LEFT[a], T[b] @ T[a]))
    for q, _ in SIDE_MOUTHS:
        j = int(road_dist([q[0]], [q[1]])[1][0]); w = st_[sid[int(kd_.query(q)[1])]]['wdt'] if kd_ is not None else 3.0
        if w >= 2.4 or abs(ang(max(j - 9, 0), min(j + 9, NS - 1))) > 35: ev.append((j, j, w >= 2.4))          # (drives and tracks only where the stage bends there)
    cov = np.where(COVERED)[0]
    if len(cov): ev += [(int(r[0]), int(r[-1]), True) for r in np.split(cov, np.where(np.diff(cov) > 1)[0] + 1)]
    grp = []
    for a, b, _ in sorted(ev):
        if grp and a - grp[-1][1] < 9 and (a - grp[-1][0] < 18 or b > a): grp[-1][1] = max(b, grp[-1][1])          # (corners of the same junction)
        elif I_START - 5 < a and b < I_FINISH + 5: grp.append([a, b])
    mb = {k: MB() for k in ARROWS}; post = MB(); n = 0; last = (-999, 0)

    def put(i, side, k):
        """board beside the road near sample i: off every road, away from walls"""
        nonlocal n
        for sd in (side, -side):
            for back in (0, 4, -4, 8, -8, 12):
                for off in (1.5, 2.2, 3.0):
                    p, f, l = frame(i, (HW[i] + off) * sd, back); x = np.array([[p[0], p[2]]]); d, m = road_dist(x[:, 0], x[:, 1])
                    if d[0] < HW[m[0]] + 0.8 or side_out(x)[0] < 0.8 or hw_ is not None and hw_.query(x[0])[0] < 1.0: continue
                    p[1] = max(float(terrain_h([p[0]], [p[2]])[0]), H[i] - 0.4); panel(mb[k], p, f, 0.85, 0.85, 1.05, -f); panel(post, p + f * 0.02, f, 0.06, 1.85, 0.0, -f); panel(post, p + f * 0.03, f, 0.85, 0.85, 1.05, f); n += 1; return
    for a, b in grp:
        i0, i1 = max(a - 10, 0), min(b + 10, NS - 1); t = ang(i0, i1); k = min(ARROWS, key=lambda v: abs(v - max(-90, min(90, t)))); at = max(a - 15, 1)
        if k == 0 and last[1] == 0 and at - last[0] < 40: continue          # straight on again a moment later: one board is enough
        put(at, -1, k); last = (at, k)
        if abs(k) > 45 and b - a < 12: put(min(b + 4, NS - 2), -1 if k > 0 else 1, k)
    for k in ARROWS:
        if mb[k].nv: NODES_OUT.append(kn5.Node('STAGE_ARROWS_%d' % ARROWS.index(k), mesh=mb[k].mesh('arrow%d' % ARROWS.index(k))))
    if n: NODES_OUT.append(kn5.Node('STAGE_ARROWS_POSTS', mesh=post.mesh('sign_back')))
    print('direction arrows: %d boards at %d junctions and roundabouts' % (n, len(grp)))


def build_signs():
    """start and finish of a stage: signs, gantry with the banner, painted lines"""
    def sign(name, i, side, tex, back=0.0, size=0.9):
        p, f, l = frame(i, (HW[i] + 1.2) * side, back)
        p[1] = terrain_h([p[0]], [p[2]])[0] if abs(back) > 0 or True else p[1]
        p[1] = max(p[1], H[i] - 0.2)
        mb = MB(); panel(mb, p, f, size, size, 1.0, -f)
        NODES_OUT.append(kn5.Node(name, mesh=mb.mesh(tex)))
        pm = MB(); panel(pm, p + f * 0.02, f, 0.06, 1.0 + size, 0.0, -f); panel(pm, p + f * 0.03, f, size, size, 1.0, f)
        NODES_OUT.append(kn5.Node(name + '_POST', mesh=pm.mesh('sign_back')))
    # stage start: yellow clock (time control) ~ 30 m before, red clock at the line
    i_s = I_START
    sign('SIGN_START_YELLOW', max(i_s - 25, 0), 1, 'sign_start_yellow')
    sign('SIGN_START_RED', i_s, 1, 'sign_start_red')
    sign('SIGN_START_RED_R', i_s, -1, 'sign_start_red')
    # flying finish: yellow chequered 100 m before, red chequered at line, STOP ~ 150 m after
    i_f = I_FINISH
    for side in (1, -1):
        sign('SIGN_FIN_YELLOW_%d' % side, max(i_f - 50, 0), side, 'sign_finish_yellow')
        sign('SIGN_FIN_RED_%d' % side, i_f, side, 'sign_finish_red')
    sign('SIGN_STOP', min(i_f + 75, NS - 1), 1, 'sign_stop')
    # start gantry with banner
    p, f, l = frame(i_s, 0, -1.5)
    hw = HW[i_s] + 1.4
    g = MB()
    for s_ in (1, -1):
        c = p + l * hw * s_
        cy = terrain_h([c[0]], [c[2]])[0]
        bp = np.array([[-0.08, 0, -0.08], [0.08, 0, -0.08], [0.08, 0, 0.08], [-0.08, 0, 0.08]])
        Pp = np.r_[c + bp + [0, cy - c[1] - 0.3, 0], c + bp + [0, 4.9, 0]]
        Ip = []
        for k in range(4): a_, b_ = k, (k + 1) % 4; Ip += [a_, b_, 4 + b_, a_, 4 + b_, 4 + a_]
        tri = np.array(Ip).reshape(-1, 3); want = Pp[tri].mean(1) - (c + [0, 2, 0])
        Ip = facing(Pp, np.array(Ip), want); g.add(Pp, vnormals(Pp, Ip), np.zeros((8, 2)), Ip)
    NODES_OUT.append(kn5.Node('GANTRY_POSTS', mesh=g.mesh('sign_back')))
    b = MB(); panel(b, p, f, 2 * hw, 1.1, 3.8, -f); NODES_OUT.append(kn5.Node('BANNER_START', mesh=b.mesh('banner_start')))
    b2 = MB(); panel(b2, p + f * 0.03, f, 2 * hw, 1.1, 3.8, f); NODES_OUT.append(kn5.Node('BANNER_START_BACK', mesh=b2.mesh('banner_start')))
    # painted lines across the road
    for nm, i in (('LINE_START', I_START), ('LINE_FINISH', I_FINISH)):
        mb = MB()
        p, f, l = frame(i)
        w = HW[i]
        P = np.array([p - l * w - f * 0.15, p + l * w - f * 0.15, p + l * w + f * 0.15, p - l * w + f * 0.15]) + [0, 0.012, 0]
        P[:, 1] = H[i] + 0.012 - CROWN * np.minimum(np.abs(np.array([-w, w, w, -w])), w) * 0
        mb.add(P, [(0, 1, 0)] * 4, [(0, 0), (1, 0), (1, 1), (0, 1)], orient_up(P, np.array([0, 1, 2, 0, 2, 3])))
        NODES_OUT.append(kn5.Node(nm, mesh=mb.mesh('line', cast_shadows=False)))


# ============================================================== street furniture from OSM
def build_street():
    """traffic lights, signs, zebra crossings, lamps, bus stops, benches, power lines at their OSM position; delineators
    and bend chevrons (not in OSM) placed by rule on main roads"""
    g = street.Geo(); amber = street.Geo(); wires = street.Geo(); zeb = MB(); phys = MB(); cnt = {}
    kd_s, Ys_, Ws_, sid_, six_ = side_strip_index(with_ids=True); strips = [s_ for s_ in SIDE_STRIPS if not s_['bridge']]
    v3 = lambda d: np.array([d[0], 0.0, d[1]])
    def count(k): cnt[k] = cnt.get(k, 0) + 1
    def ground(x, z): return np.array([x, float(terrain_h([x], [z])[0]), z])

    def road_at(x, z, lim=6.0):
        """built road under a point: (centre, half width, direction, course sample or None, strip, index) or None"""
        d, i = road_dist([x], [z]); d, i = float(d[0]), int(i[0])
        ds, j = kd_s.query([x, z]) if kd_s is not None else (np.inf, 0)
        if d <= min(ds, lim): return None if COVERED[i] else (np.array([CX[i], CZ[i]]), HW[i], T[i], i, None, 0)
        if ds > lim: return None
        s_ = strips[sid_[j]]; k = int(six_[j]); lf = s_['lf'][k]; return s_['q'][k], s_['wdt'], np.array([-lf[1], lf[0]]), None, s_, k

    def clear(x, z, m=0.25):
        """off every carriageway"""
        d, i = road_dist([x], [z])
        if d[0] < HW[i[0]] + m or pkg_sdf([x], [z])[0] < m: return False
        if kd_s is None: return True
        ds, j = kd_s.query([x, z]); return ds > Ws_[j] + m

    def post(p, r=0.06, h=3.0):
        if (near_dist([p[0]], [p[2]]) if ZONE else road_dist([p[0]], [p[2]])[0])[0] < 14:            # collision only where a car can get
            wall_prism(phys, np.array([p - [r, 0, 0], p + [r, 0, 0]]), -0.3, h, 2 * r)

    def kerb(r, d, off=1.15):
        """foot of a sign on the right-hand side of a road for traffic going along d; moved out until it is off the asphalt"""
        c, hw = r[0], r[1]; rt = np.array([-d[1], d[0]])
        for o in (off, off + 0.8, off + 1.8):
            q = c + rt * (hw + o)
            if clear(*q): return ground(*q)
        return None

    ways_of = {}; lights = []
    for wid, w in WAYS.items():
        if w['tags'].get('highway') in ROADT:
            for k, n in enumerate(w['nodes']):
                if n in POI: ways_of.setdefault(n, []).append((wid, k))

    def headings(n, t, r, key):
        """travel directions controlled by a node: from its direction tag, else towards the nearer end of its way"""
        out = []
        for wid, k in ways_of.get(n, [])[:1]:
            ns = WAYS[wid]['nodes']; a, b = max(k - 1, 0), min(k + 1, len(ns) - 1)
            if a == b or ns[a] not in NODES or ns[b] not in NODES: continue
            fwd = np.subtract(node_xz(ns[b]), node_xz(ns[a])); fwd = r[2] * (1 if fwd @ r[2] >= 0 else -1)
            v = t.get(key) or t.get('direction')
            if v == 'forward': out = [fwd]
            elif v == 'backward': out = [-fwd]
            elif t['highway'] == 'traffic_signals' or v == 'both': out = [fwd] if WAYS[wid]['tags'].get('oneway') == 'yes' else [fwd, -fwd]
            else: out = [fwd if len(ns) - 1 - k <= k else -fwd]
        return out

    def zebra(r):
        """white bars 0.5 m wide every 1 m, 2.8 m long (DPR 495/1992 art. 145)"""
        c, hw, d, i, s_, k = r; lf = np.array([d[1], -d[0]]); n = int((2 * hw - 0.5) // 1.0) + 1; ts = np.linspace(-1.4, 1.4, 3)
        if i is not None:
            if i < 3 or i > NS - 4 or COVERED[i - 2:i + 3].any(): return False
            y = lambda t, o: np.interp(S[i] + t, S, H) + road_y(o, hw) + 0.016
            px = lambda t: np.array([np.interp(S[i] + t, S, CX), np.interp(S[i] + t, S, CZ)])
        else:
            m = len(s_['q'])
            if k < 1 or k > m - 2: return False
            ys = (s_['yl'] + s_['yr']) / 2; sl = s_['sl'] - s_['sl'][k]; sg = 1 if (s_['q'][k + 1] - s_['q'][k]) @ d > 0 else -1
            y = lambda t, o: np.interp(t * sg, sl, ys) + 0.022
            px = lambda t: np.array([np.interp(t * sg, sl, s_['q'][:, 0]), np.interp(t * sg, sl, s_['q'][:, 1])])
        for b in range(n):
            o0 = -(n - 1) / 2 + b - 0.25; P = []
            for t in ts:
                q = px(t)
                for o in (o0, o0 + 0.5): e = q + lf * o; P.append([e[0], y(t, o), e[1]])
            P = np.array(P); zeb.add(P, np.tile([0, 1, 0], (6, 1)), np.c_[np.repeat(ts / 2, 2), np.tile([0, .25], 3)], orient_up(P, strip_tris(3, 2)))
        return True

    for n, t in POI.items():
        if n not in NODES: continue
        hwy, am = t.get('highway'), t.get('amenity'); x, z = node_xz(n)
        lamp = hwy == 'street_lamp'
        if not (hwy in ('traffic_signals', 'stop', 'give_way', 'crossing', 'bus_stop') or lamp or am in ('bench', 'waste_basket') or t.get('man_made') == 'street_cabinet'): continue
        if near_dist([x], [z])[0] > (350 if lamp else 220): continue
        if hwy in ('traffic_signals', 'stop', 'give_way', 'crossing'):
            r = road_at(x, z)
            if r is None: continue
            sig = hwy == 'traffic_signals' or t.get('crossing') == 'traffic_signals'
            if hwy == 'crossing':
                if t.get('crossing') in ('unmarked', 'no') or t.get('crossing:markings') == 'no': continue
                if t.get('crossing') is None and t.get('crossing:markings') is None: continue
                if zebra(r): count('zebra crossings')
                hd = [r[2], -r[2]]
            else: hd = headings(n, t, r, 'traffic_signals:direction' if sig else 'direction')
            for d in hd:
                p = kerb(r, d - 0.0)
                if p is None: continue
                if sig:
                    p = p - v3(d) * 2.0 if hwy == 'crossing' else p; p[1] = ground(p[0], p[2])[1]
                    if not clear(p[0], p[2]) or any(np.hypot(p[0] - q[0], p[2] - q[1]) < 16 and d @ e > 0.7 for q, e in lights): continue   # signal and crossing mapped apart
                    lights.append((p[[0, 2]], d)); big = r[1] >= 3.2; street.traffic_light(g, amber, p, -v3(d), v3([d[1], -d[0]]) * (r[1] / 2 + 1.0) if big else None); count('traffic lights')
                elif hwy == 'crossing':
                    if r[1] < 2.4: continue
                    street.sign(g, p, -v3(d), 'cross', 0.6, 2.1); count('crossing signs')
                else: street.sign(g, p, -v3(d), 'stop' if hwy == 'stop' else 'give', 0.7, 1.9); count('stop / give way signs')
                post(p)
            continue
        if not clear(x, z, 0.3):                     # mapped on the road line: move it to the edge
            r = road_at(x, z)
            if r is None: continue
            sd = 1 if (np.array([x, z]) - r[0]) @ np.array([-r[2][1], r[2][0]]) >= 0 else -1; p = kerb(r, r[2] * sd, 0.9)
            if p is None: continue
        else: p = ground(x, z)
        r = road_at(p[0], p[2], 22.0); to = r[0] - p[[0, 2]] if r is not None else np.array([1.0, 0.0]); to = v3(to / (np.linalg.norm(to) + 1e-9))
        if lamp:
            h = road_profile_num(t.get('height')); h = h if h and 3 <= h <= 15 else (8.0 if r is not None and r[1] >= 2.6 else 5.0)
            street.street_lamp(g, p, to, h); post(p, 0.08); count('street lamps')
        elif hwy == 'bus_stop':
            d = np.array([to[2], -to[0]]); street.sign(g, p, v3(d), 'bus', 0.55, 2.0, both=True); post(p); count('bus stops')
        elif am == 'bench': street.bench(g, p, to); count('benches')
        elif am == 'waste_basket': g.box(p + [0, 0.55, 0], to, (0.36, 0.6, 0.36), 'bin'); g.tube(p - [0, 0.2, 0], p + [0, 0.5, 0], 0.03, 0.03, 'dark'); count('bins')
        else: g.box(p + [0, 0.6, 0], to, (1.0, 1.3, 0.4), 'cabinet'); post(p, 0.3, 1.2); count('cabinets')

    # --- speed limits where they change along the course
    last = None
    for i in range(0, NS, 5):
        v = COURSE_TAGS[i].get('maxspeed', '')
        if v == last or not v.isdigit(): continue
        last = v
        if int(v) in street.LIMITS and not COVERED[i]:
            p = kerb((np.array([CX[i], CZ[i]]), HW[i]), T[i])
            if p is not None: street.sign(g, p, -v3(T[i]), 'lim' + v, 0.6, 1.9); post(p); count('speed limits')

    # --- by rule (OSM does not have them): delineators outside towns every 50 m (25 m in bends), chevrons on tight bends
    main_ = np.isin([t.get('highway') for t in COURSE_TAGS], ['primary', 'secondary', 'tertiary', 'unclassified'])
    town = gaussian_filter1d((CLEAR < 18).astype(float), 60 / STEP, mode='nearest') > 0.35
    ok = main_ & ~town & ~COVERED & ~BRIDGE; nxt = 0.0
    for i in range(2, NS - 2):
        if S[i] < nxt or not ok[i]: continue
        nxt = S[i] + (25 if abs(KAPPA[i]) > 1 / 120 else 50)
        for d in (T[i], -T[i]):
            q = np.array([CX[i], CZ[i]]) + np.array([-d[1], d[0]]) * (HW[i] + 0.75)
            if clear(*q, 0.5): street.delineator(g, ground(*q), -v3(d)); count('delineators')
    tight = np.abs(gaussian_filter1d(KAPPA, 3)) > 1 / 38.0
    for s0, s1 in road_profile._runs(tight.astype(int)):
        if not tight[s0] or (s1 - s0) * STEP < 8 or not main_[s0:s1].all(): continue
        for i in range(s0, s1, max(3, int(9 / STEP))):
            sg = 1 if KAPPA[i] < 0 else -1; out_ = -LEFT[i] * sg            # outer side of the bend
            q = np.array([CX[i], CZ[i]]) + out_ * (HW[i] + 1.7); f = -T[i] * 0.8 - out_ * 0.6; f /= np.linalg.norm(f)
            if clear(*q, 0.8): street.sign(g, ground(*q), v3(f), 'chev', 0.6, 0.75, flip=sg < 0); count('bend chevrons')

    # --- power lines
    ex0, ex1, ez0, ez1 = tin_extent(); inside = lambda q: ex0 + 40 < q[0] < ex1 - 40 and ez0 + 40 < q[1] < ez1 - 40; tops = {}
    for w in WAYS.values():
        kind = w['tags'].get('power')
        if kind not in ('line', 'minor_line'): continue
        ns = [n for n in w['nodes'] if n in NODES]; Q = [np.array(node_xz(n)) for n in ns]
        for k, (n, q) in enumerate(zip(ns, Q)):
            if n in tops or not inside(q) or near_dist([q[0]], [q[1]])[0] > 1600: continue
            a = Q[min(k + 1, len(Q) - 1)] - Q[max(k - 1, 0)]; a /= np.linalg.norm(a) + 1e-9; pt = POI.get(n, {}).get('power'); h = road_profile_num(POI.get(n, {}).get('height'))
            if pt == 'tower':
                p = ground(*q); 
                if clear(*q, 2.0): tops[n] = street.pylon(g, p, a, h if h and 12 <= h <= 80 else 30.0); count('pylons')
            elif pt == 'pole' and clear(*q, 0.4):
                p = ground(*q); h = h if h and 5 <= h <= 20 else 9.5; rt = v3([-a[1], a[0]])
                g.tube(p - [0, 0.5, 0], p + [0, h, 0], 0.13, 0.09, 'wood'); g.box(p + [0, h - 0.35, 0], v3(a), (1.8, 0.1, 0.1), 'zinc')
                tops[n] = [p + rt * o + [0, h - 0.2, 0] for o in (-0.8, 0, 0.8)]; post(p, 0.13); count('power poles')
        for a, b in zip(ns[:-1], ns[1:]):
            if a not in tops or b not in tops or len(tops[a]) != len(tops[b]): continue
            A_, B_ = tops[a], tops[b]
            if len(A_) == 6 and np.linalg.norm(A_[0] - B_[0]) > np.linalg.norm(A_[0] - B_[1]) + 1: B_ = [B_[j] for j in (1, 0, 3, 2, 5, 4)]
            for p, q in zip(A_, B_): street.wire(wires, p, q, 0.025 if len(A_) == 6 else 0.015, 0.04 if len(A_) == 6 else 0.015)

    for nm, geo, m_, lod in (('STREET', g, 'street', 1800.0), ('SIGNAL_AMBER', amber, 'signal_amber', 900.0), ('POWER_LINES', wires, 'street', 1500.0)):
        if not geo.n: continue
        P, N_, U, I = geo.arrays()
        for k, (used, inv) in enumerate(chunk_by_xy(P, I, 250.0)): add_node('%s_%03d' % (nm, k), P[used], N_[used], U[used], inv, m_, lod_out=lod, cast_shadows=nm == 'STREET')
    if zeb.nv: put_mesh('ZEBRA', zeb, 'line', cast_shadows=False)
    if phys.nv: put_mesh('1WALL_STREET', phys, 'armco', cast_shadows=False, renderable=False)
    print('street furniture: ' + (', '.join('%d %s' % (v, k) for k, v in sorted(cnt.items(), key=lambda q: -q[1])) or 'none'))


# ============================================================== data / ui
def write_data():
    D = os.path.join(OUT, 'data'); os.makedirs(D, exist_ok=True)
    U = os.path.join(OUT, 'ui'); os.makedirs(U, exist_ok=True)
    W_ = lambda p, t: open(p, 'w', encoding='utf8').write(t)
    W_(os.path.join(D, 'surfaces.ini'), '''[SURFACE_0]
KEY=ROAD
FRICTION=1.0
DAMPING=0
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
BLACK_FLAG_TIME=0
IS_VALID_TRACK=1
SIN_HEIGHT=0
SIN_LENGTH=0
IS_PITLANE=0
VIBRATION_GAIN=0
VIBRATION_LENGTH=0
_EXT_SURFACE_TYPE=ASPHALT
_EXT_SURFACE_TYPE_MODIFIER=REGULAR

[SURFACE_1]
KEY=DIRT
FRICTION=0.80
DAMPING=0.02
WAV=
WAV_PITCH=0
FF_EFFECT=NULL
DIRT_ADDITIVE=0
BLACK_FLAG_TIME=0
IS_VALID_TRACK=1
SIN_HEIGHT=0.006
SIN_LENGTH=0.6
IS_PITLANE=0
VIBRATION_GAIN=0.3
VIBRATION_LENGTH=0.5
_EXT_SURFACE_TYPE=GRAVEL
''')
    W_(os.path.join(D, 'lighting.ini'), '[LIGHTING]\nSUN_PITCH_ANGLE=40\nSUN_HEADING_ANGLE=-30\n')
    write_ai_and_notes(W_)
    W_(os.path.join(OUT, 'ATTRIBUTION.txt'), '''Track generated with AC Stage Builder - (c) Andrea De Bortoli - https://github.com/andreadebortoli01

Data and sources
- Roads, buildings, land use: (c) OpenStreetMap contributors, ODbL - https://www.openstreetmap.org/copyright
- Elevation: TINITALY/01 DEM 10 m, INGV (CC BY 4.0) - https://tinitaly.pi.ingv.it
- Horizon relief: Copernicus DEM GLO-30, (c) DLR e.V. 2010-2014 and (c) Airbus Defence and Space GmbH 2014-2018,
  provided under COPERNICUS by the European Union and ESA; all rights reserved
- Satellite image: Sentinel-2 cloudless by EOX IT Services GmbH (contains modified Copernicus Sentinel data), CC BY-NC-SA 4.0 - non-commercial
  (the ground and mountain pictures of this track are adapted from it: share them under the same licence, never sell them)
  https://creativecommons.org/licenses/by-nc-sa/4.0/
- Tree heights: Canopy Height Maps v2, Meta and World Resources Institute, CC BY 4.0 - https://registry.opendata.aws/dataforgood-fb-forestsv2/
- AI line format: as written by OpenLaps (MIT License)
- Ground, asphalt, gravel and rock detail: ambientCG.com (CC0) - https://ambientcg.com
''' + ('- Tree textures: extracted locally from the installed Kunos tracks - personal use only, do not redistribute\n' if CFG.get('kunos_trees') else
     '- Trees: pictures of the 3D-scanned models of Poly Haven (CC0) - https://polyhaven.com\n') + '''''')
    W_(os.path.join(D, 'crew.ini'), '[HEADER]\nSIDE=-1\n')
    W_(os.path.join(D, 'audio_sources.ini'), '')
    # replay cameras every ~250 m
    cams = ['[HEADER]\nVERSION=3\nCAMERA_COUNT=%d\nSET_NAME=Replay\n']
    i_a, i_b = (0, NS - 1) if ZONE else (I_START, I_FINISH)          # (open world: the whole main road, the start is in the middle of it)
    ids = list(range(I_START - 30, I_FINISH + 40, 110)); ids = [max(0, min(NS - 1, i)) for i in ids]
    total = S[I_FINISH] - S[I_START]
    if ZONE: ids = list(range(10, NS - 10, 110)); total = S[-1]
    body = []
    for n, i in enumerate(ids):
        side = 1 if n % 2 == 0 else -1
        p, f, l = frame(min(i + 25, NS - 1), (HW[i] + 6) * side)
        p[1] = terrain_h([p[0]], [p[2]])[0] + 2.2
        tgt = np.array([CX[i], H[i] + 1, CZ[i]]); fw = tgt - p; fw /= np.linalg.norm(fw)
        upv = np.array([0, 1.0, 0]) - fw * fw[1]; upv /= np.linalg.norm(upv)
        a = np.clip((S[i] - S[i_a] - 55) / total, -1, 1); b = np.clip((S[min(i + 110, NS - 1)] - S[i_a] - 55) / total, 0, 1)
        body.append('''[CAMERA_%d]
NAME=%d
POSITION=%.3f,%.3f,%.3f
FORWARD=%.4f,%.4f,%.4f
UP=%.4f,%.4f,%.4f
MIN_FOV=10
MAX_FOV=45
IN_POINT=%.5f
OUT_POINT=%.5f
SHADOW_SPLIT0=10
SHADOW_SPLIT1=40
SHADOW_SPLIT2=180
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
''' % (n, n + 1, *p, *fw, *upv, a if n else -1, b))
    W_(os.path.join(D, 'cameras.ini'), cams[0] % len(body) + '\n' + '\n'.join(body))
    # map
    SC = 3.0; MG = 20
    xs = CX[i_a:i_b + 1]; zs = CZ[i_a:i_b + 1]
    minx, maxx, minz, maxz = xs.min(), xs.max(), zs.min(), zs.max()
    if not ZONE: minx, maxx, minz, maxz = minx - 150, maxx + 150, minz - 150, maxz + 150; SC = max(SC, math.ceil(max(maxx - minx, maxz - minz) / 150) / 10)
    if ZONE: minx, maxx, minz, maxz = ZONE; SC = max(SC, math.ceil((maxx - minx) / 150) / 10)          # the whole square, at most 1500 px
    Wm = (maxx - minx) / SC + 2 * MG; Hm = (maxz - minz) / SC + 2 * MG
    W_(os.path.join(D, 'map.ini'), '[PARAMETERS]\nWIDTH=%.2f\nHEIGHT=%.2f\nMARGIN=%d\nSCALE_FACTOR=%.1f\nMAX_SIZE=1600\nX_OFFSET=%.2f\nZ_OFFSET=%.2f\nDRAWING_SIZE=10\n'
       % (Wm, Hm, MG, SC, -minx, -minz))
    im = Image.new('RGBA', (int(Wm), int(Hm)), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    pts = [((x - minx) / SC + MG, (z - minz) / SC + MG) for x, z in zip(xs, zs)]
    def net(d, more):
        """all the other roads, thinner (around a stage only those that are built, faint: the way to go is the yellow one)"""
        if not ZONE:
            for st in SIDE_STRIPS: d.line([((x - minx) / SC + MG, (z - minz) / SC + MG) for x, z in st['q']], fill=(255, 255, 255, 120), width=3 + more, joint='curve')
        for w_, q in sorted(ZONE_LINES, key=lambda e: side_hw(WAYS[e[0]]['tags'])):
            c = WAYS[w_]['tags']['highway']; m_ = c.startswith(('motorway', 'trunk', 'primary', 'secondary', 'tertiary'))
            d.line([((x - minx) / SC + MG, (z - minz) / SC + MG) for x, z in q], fill=(255, 255, 255, 255) if c != 'track' else (205, 205, 205, 255), width=(6 if m_ else 2 if c in ('track', 'service') else 4) + more, joint='curve')
    net(d, 0); d.line(pts, fill=(255, 205, 30, 255) if TAPPE or not ZONE else (255, 255, 255, 255), width=8, joint='curve')
    im.save(os.path.join(OUT, 'map.png'))
    ol = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ol)
    if ZONE: net(d, 2)
    d.line(pts, fill=(255, 255, 255, 255), width=12, joint='curve')
    p0 = pts[I_START - i_a]; d.ellipse([p0[0] - 14, p0[1] - 14, p0[0] + 14, p0[1] + 14], fill=(60, 220, 60, 255))
    if not ZONE: d.ellipse([pts[-1][0] - 14, pts[-1][1] - 14, pts[-1][0] + 14, pts[-1][1] + 14], fill=(230, 50, 50, 255))
    ol.save(os.path.join(U, 'outline.png'))
    # preview: elevation profile + map
    pv = Image.new('RGB', (1022, 575), (28, 32, 40)); d = ImageDraw.Draw(pv)
    try: fb = ImageFont.truetype('arialbd.ttf', 44); fs = ImageFont.truetype('arial.ttf', 22)
    except Exception: fb = fs = ImageFont.load_default()
    d.text((30, 24), CFG['banner'], fill=(250, 200, 0), font=fb)
    d.text((32, 80), '%s  |  %.2f km' % (CFG.get('subtitle', ''), ZONE_KM if ZONE else STAGE_LEN / 1000), fill=(230, 230, 230), font=fs)
    th = ol.copy(); th.thumbnail((440, 440)); pv.paste(th, (560, 110), th)
    hs = H[i_a:i_b + 1]; sv = S[i_a:i_b + 1] - S[i_a]
    px = 40 + sv / sv[-1] * 480; py = 520 - (hs - 100) / 300 * 360
    d.line(list(zip(px, py)), fill=(120, 200, 255), width=4)
    d.text((40, 535), 'quota %.0f - %.0f m' % (hs.min(), hs.max()), fill=(200, 200, 200), font=fs)
    pv.save(os.path.join(U, 'preview.png'))
    la0 = LAT0 + (-CZ[I_START]) / MY; lo0 = LON0 + CX[I_START] / MX
    ui = {'name': CFG['name'], 'description': CFG.get('description', ''), 'tags': CFG.get('tags', ['A2B']),
          'geotags': ['%.5f' % la0, '%.5f' % lo0], 'country': CFG.get('country', 'Italy'), 'city': CFG.get('city', ''),
          'length': '%d' % round(ZONE_KM * 1000 if ZONE else S[I_FINISH] - S[I_START]), 'width': '%.1f' % float(np.median(W)), 'pitboxes': '4',
          'run': 'open world' if ZONE else 'A2B', 'author': 'Andrea De Bortoli', 'url': 'https://github.com/andreadebortoli01/ac-stage-builder', 'version': '1.0', 'year': CFG.get('year', 2025)}
    json.dump(ui, open(os.path.join(U, 'ui_track.json'), 'w', encoding='utf8'), indent=2, ensure_ascii=False)


# ============================================================== AI line, pace notes, CSP config
def _ai_bytes(idx):
    """fast_lane.ai v7 (format as written by OpenLaps, MIT): 20-byte points + 18-float extras, empty grid (AC rebuilds it)"""
    Pp = ai_points() if len(idx) == NS - 10 else np.c_[CX[idx], H[idx] + 0.05, CZ[idx]]
    for rb in ([] if len(idx) == NS - 10 else ROUNDABOUTS):      # inside a roundabout the AI line runs on the ring
        d_ = np.hypot(Pp[:, 0] - rb['c'][0], Pp[:, 2] - rb['c'][1]); m_ = d_ < rb['r'] + 3.5
        if m_.any():
            ux = (Pp[m_, 0] - rb['c'][0]) / np.maximum(d_[m_], 1e-6); uz = (Pp[m_, 2] - rb['c'][1]) / np.maximum(d_[m_], 1e-6)
            Pp[m_, 0] = rb['c'][0] + ux * rb['r']; Pp[m_, 2] = rb['c'][1] + uz * rb['r']
            hh = roundabout_h(Pp[m_, 0], Pp[m_, 2])[1]
            Pp[m_, 1] = np.where(hh == 0, Pp[m_, 1], hh + 0.05)
    seg = np.linalg.norm(np.diff(Pp, axis=0), axis=1); L = np.r_[0, np.cumsum(seg)]; seg_next = np.r_[seg, seg[-1]]
    R = 1.0 / np.maximum(np.abs(KAPPA[idx]), 1e-4); speed = np.minimum(np.sqrt(9.0 * R), 40.0)
    n = len(idx); b = io.BytesIO()
    b.write(struct.pack('<4i', 7, n, 0, 0))
    for i in range(n): b.write(struct.pack('<4fi', *Pp[i], L[i], i))
    b.write(struct.pack('<i', n))
    for i, j in enumerate(idx):
        b.write(struct.pack('<18f', speed[i], 1.0, 0.0, 0.0, min(R[i], 5000.0), HW[j], HW[j], 0.0, 1.0, 0.0, 1.0, 0.0,
                            seg_next[i], T[j, 0], 0.0, T[j, 1], 0.0, 0.0))
    b.write(struct.pack('<i', 0))
    return b.getvalue()


def write_ai_and_notes(W_):
    A = os.path.join(OUT, 'ai'); E = os.path.join(OUT, 'extension'); os.makedirs(A, exist_ok=True); os.makedirs(E, exist_ok=True)
    allidx = np.arange(5, NS - 5)        # stay off the end blocks: every AI point needs asphalt under it
    open(os.path.join(A, 'fast_lane.ai'), 'wb').write(_ai_bytes(allidx))
    open(os.path.join(A, 'pit_lane.ai'), 'wb').write(_ai_bytes(np.arange(max(5, I_START - 100) if ZONE else 5, max(8, I_START))))
    notes = []      # pace notes disabled on request (tools/pacenotes.py kept for later)
    la0 = LAT0 + (-CZ[I_START]) / MY; lo0 = LON0 + CX[I_START] / MX
    mats = list(MATS)
    grass = [m for m in mats if m.startswith('grass') or m in ('lawn', 'field', 'verge')]
    roads = [m for m in mats if m.startswith('road')]
    W_(os.path.join(E, 'ext_config.ini'), '''[BASIC]
LATITUDE=%.4f
LONGITUDE=%.4f

[GRASS_FX]
GRASS_MATERIALS=%s
OCCLUDING_MATERIALS=%s
MASK_BLUR=1
MASK_MAIN_THRESHOLD=-1
MASK_MIN_LUMINANCE=0
MASK_MAX_LUMINANCE=0.9
SHAPE_SIZE=1.0
SHAPE_TIDY=0.3

[RAIN_FX]
PUDDLES_MATERIALS=%s
PUDDLES_AMOUNT=0.5
SOAKING_MATERIALS=plinth, %s
ROUGH_MATERIALS=%s, rock, pad_gravel, road_dirt
LINES_MATERIALS=line
''' % (la0, lo0, ', '.join(grass), ', '.join(roads + ['plinth', 'armco'] + [m for m in mats if m.startswith(('facade', 'rustic'))]),
       ', '.join(roads), ', '.join(m for m in mats if m.startswith(('facade', 'rustic'))), ', '.join(grass)))
    print('AI line %d points' % NS)


# ============================================================== main
def main():
    if os.path.exists(OUT): shutil.rmtree(OUT)
    os.makedirs(OUT)
    TEX.update({
        'asphalt_plain.dds': tex_asphalt('none'), 'asphalt_centre.dds': tex_asphalt('centre'), 'asphalt_edge.dds': tex_asphalt('edge'),
        'asphalt_side.dds': tex_tileable((70, 70, 72), (98, 97, 95), 1.2, 41, 1024, gravel_extra, ('asphalt', (2, 4), 0.9)),
        'verge.dds': tex_tileable((88, 92, 60), (125, 118, 88), 1.1, 3, 1024, gravel_extra, ('ground', (2, 2), 0.9)),
        'grass.dds': tex_tileable((66, 84, 42), (112, 120, 68), 1.15, 5, 1024, grass_extra, ('grass', (5, 5), 0.9)),
        'lawn.dds': tex_tileable((72, 96, 46), (114, 128, 70), 1.1, 6, 1024, grass_extra, ('lawn', (5, 5), 0.8)),
        'field.dds': tex_tileable((92, 100, 56), (138, 126, 86), 1.0, 7, 1024, grass_extra, ('grass', (5, 5), 0.8)),
        'forest_floor.dds': tex_tileable((38, 54, 26), (74, 76, 42), 1.25, 8, 1024, forest_extra, ('ground', (5, 5), 0.9)),
        'trees.dds': tex_trees(),
        'vine.dds': tex_vine(),
        'pad_gravel.dds': tex_tileable((168, 160, 146), (214, 206, 190), 0.7, 81, 1024, gravel_extra, ('gravel', (2, 2), 1.0)),
        'plinth.dds': tex_tileable((150, 146, 138), (176, 170, 160), 0.9, 61, 256, None),
        'roof.dds': tex_roof(), 'armco.dds': tex_armco(),
        'sign_start_yellow.dds': tex_sign('start_yellow'), 'sign_start_red.dds': tex_sign('start_red'),
        'sign_finish_yellow.dds': tex_sign('finish_yellow'), 'sign_finish_red.dds': tex_sign('finish_red'), 'sign_stop.dds': tex_sign('stop'),
        'sign_back.dds': dds.solid((120, 122, 125)),
        'banner_start.dds': tex_banner(CFG['banner'], ('PARTENZA  -  %.2f km' % (STAGE_LEN / 1000)).replace('.', ',')), 'line.dds': tex_line(),
    })
    nm_road = tex_normal('asphalt', 1024, (2, 4), 0.6)
    mat('road_plain', 'asphalt_plain.dds', normal=nm_road, ksAmbient=0.42, ksDiffuse=0.42, ksSpecular=0.08, ksSpecularEXP=20.0)
    mat('road_centre', 'asphalt_centre.dds', normal=nm_road, ksAmbient=0.42, ksDiffuse=0.42, ksSpecular=0.08, ksSpecularEXP=20.0)
    mat('road_edge', 'asphalt_edge.dds', normal=nm_road, ksAmbient=0.42, ksDiffuse=0.42, ksSpecular=0.08, ksSpecularEXP=20.0)
    mat('road_side', 'asphalt_side.dds', normal=nm_road, ksAmbient=0.42, ksDiffuse=0.42, ksSpecular=0.05)
    TEX['dirt_road.dds'] = tex_tileable((118, 100, 78), (170, 152, 124), 1.0, 47, 1024, gravel_extra, ('gravel', (2, 4), 1.0))
    mat('road_dirt', 'dirt_road.dds', normal=tex_normal('gravel', 1024, (2, 4)), ksAmbient=0.42, ksDiffuse=0.42, ksSpecular=0.02)
    TEX['asphalt_apex.dds'] = tex_tileable((66, 66, 68), (88, 88, 89), 0.9, 43, 1024, gravel_extra, ('asphalt', (2, 2), 0.9))
    mat('road_apex', 'asphalt_apex.dds', normal=tex_normal('asphalt', 1024, (2, 2), 0.6), ksAmbient=0.42, ksDiffuse=0.42, ksSpecular=0.08, ksSpecularEXP=20.0)
    mat('verge', 'verge.dds', normal=tex_normal('ground', 1024, (2, 2)))
    nm_grass = tex_normal('grass', 1024, (5, 5)); nm_lawn = tex_normal('lawn', 1024, (5, 5)); nm_ground = tex_normal('ground', 1024, (5, 5))
    for m_, nm_ in (('grass', nm_grass), ('lawn', nm_lawn), ('field', nm_grass), ('forest_floor', nm_ground)):
        mat(m_, m_ + '.dds', normal=nm_, ksAmbient=0.42, ksDiffuse=0.42)
    for m_, tn_ in zip(GRASS_TONES, ((0.86, 0.93, 0.86), (0.93, 0.965, 0.93), None, (1.055, 1.02, 1.03), (1.11, 1.045, 1.06))):      # one meadow in five shades, same blades: the change does not show
        if tn_: TEX[m_ + '.dds'] = tex_tileable((66, 84, 42), (112, 120, 68), 1.15, 5, 1024, grass_extra, ('grass', (5, 5), 0.9), tint=tn_); mat(m_, m_ + '.dds', normal=nm_grass, ksAmbient=0.42, ksDiffuse=0.42)
    px_ = lambda b_: np.asarray(Image.open(io.BytesIO(b_)).convert('RGB')).astype(np.float32); fm_ = np.clip(fft_noise(1024, 0.8, 72) * 1.3 + 0.5, 0, 1)[..., None]
    TEX['forest_mix.dds'] = dds.encode(np.clip(px_(TEX['forest_floor.dds']) * fm_ + px_(TEX['grass.dds']) * (1 - fm_), 0, 255).astype(np.uint8)); mat('forest_mix', 'forest_mix.dds', normal=nm_ground, ksAmbient=0.42, ksDiffuse=0.42)
    for k_, im_ in enumerate(far_textures()):
        TEX['far%d.dds' % k_] = dds.encode(im_); mat('far%d' % k_, 'far%d.dds' % k_, ksAmbient=0.50, ksDiffuse=0.36)
    TEX['tree_shadow.dds'] = tex_shadow()
    mat('tree_shadow', 'tree_shadow.dds', blend=1, ksAmbient=0.3, ksDiffuse=0.3)
    mat('trees', 'trees.dds', shader='ksTree', at=True, ksAmbient=0.38, ksDiffuse=0.22, ksSpecularEXP=20.0, ksAlphaRef=0.2)
    mat('vines', 'vine.dds', shader='ksTree', at=True, ksAmbient=0.40, ksDiffuse=0.26, ksAlphaRef=0.3)
    ra_, ga_ = (np.asarray(Image.open(io.BytesIO(TEX_)).convert('RGB')).astype(np.float32) for TEX_ in (tex_rock(), TEX['grass.dds'])); mk_ = np.clip(fft_noise(1024, 0.9, 71) * 1.6 - 0.15, 0, 1)[..., None]
    TEX['rock_mix.dds'] = dds.encode(np.clip(ra_ * mk_ + ga_ * (1 - mk_), 0, 255).astype(np.uint8)); mat('rock_mix', 'rock_mix.dds', normal=nm_ground, ksAmbient=0.42, ksDiffuse=0.43)
    TEX['rock.dds'] = tex_rock(); mat('rock', 'rock.dds', normal=tex_normal('rock', 1024, (2, 2)), ksAmbient=0.42, ksDiffuse=0.45, ksSpecular=0.05)
    for k, (wc, sc_) in enumerate(FACADES):
        TEX['facade%d.dds' % k] = tex_facade(wc, sc_, 100 + k); mat('facade%d' % k, 'facade%d.dds' % k, ksAmbient=0.42, ksDiffuse=0.45)
        TEX['facadeg%d.dds' % k] = tex_facade(wc, sc_, 100 + k, garage=True); mat('facadeg%d' % k, 'facadeg%d.dds' % k, ksAmbient=0.42, ksDiffuse=0.45)
    for k, deg in enumerate(ARROWS): TEX['arrow%d.dds' % k] = tex_arrow(deg); mat('arrow%d' % k, 'arrow%d.dds' % k, ksAmbient=0.5, ksDiffuse=0.45)
    TEX['tunnel_dark.dds'] = dds.solid((9, 9, 10)); mat('tunnel_dark', 'tunnel_dark.dds', ksAmbient=0.25, ksDiffuse=0.05, ksSpecular=0.0)
    TEX['gutter.dds'] = dds.solid((118, 98, 78)); mat('gutter', 'gutter.dds', ksAmbient=0.4, ksDiffuse=0.45, ksSpecular=0.3, ksSpecularEXP=30.0)
    rl_ = np.zeros((128, 256, 4), np.uint8); rl_[..., :3] = (40, 42, 44)
    rl_[:10, :, 3] = 255; rl_[-8:, :, 3] = 255
    for xb in range(0, 256, 16): rl_[:, xb:xb + 6, 3] = 255
    TEX['railing.dds'] = dds.encode(rl_, alpha_coverage=0.55)
    mat('railing', 'railing.dds', shader='ksPerPixelAT', at=True, ksAmbient=0.4, ksDiffuse=0.4, ksAlphaRef=0.5)
    for k, wc in enumerate(RUSTIC):
        TEX['rustic%d.dds' % k] = tex_facade(wc, (0, 0, 0), 200 + k, rustic=True); mat('rustic%d' % k, 'rustic%d.dds' % k, ksAmbient=0.42, ksDiffuse=0.45)
    mat('plinth', 'plinth.dds', ksAmbient=0.42, ksDiffuse=0.45)
    mat('pad_gravel', 'pad_gravel.dds', normal=tex_normal('gravel', 1024, (2, 2)), ksAmbient=0.42, ksDiffuse=0.42)
    jj = np.zeros((64, 128, 3), np.uint8); jj[:, :64] = (200, 30, 30); jj[:, 64:] = (235, 235, 230)
    TEX['jersey.dds'] = dds.encode(jj); mat('jersey', 'jersey.dds', ksAmbient=0.45, ksDiffuse=0.45)
    mat('roof', 'roof.dds', ksAmbient=0.42, ksDiffuse=0.45)
    mat('armco', 'armco.dds', ksAmbient=0.4, ksDiffuse=0.45, ksSpecular=0.4, ksSpecularEXP=30.0)
    for s_ in ('sign_start_yellow', 'sign_start_red', 'sign_finish_yellow', 'sign_finish_red', 'sign_stop', 'sign_back', 'banner_start'):
        mat(s_, s_ + '.dds', ksAmbient=0.5, ksDiffuse=0.45)
    TEX['street.dds'] = dds.encode(street.texture(), alpha_coverage=0.4)
    mat('street', 'street.dds', shader='ksPerPixelAT', at=True, ksAmbient=0.42, ksDiffuse=0.42, ksSpecular=0.1, ksSpecularEXP=25.0, ksAlphaRef=0.4)
    TEX['signal_amber.dds'] = dds.solid((255, 170, 20)); mat('signal_amber', 'signal_amber.dds', ksAmbient=0.6, ksDiffuse=0.5, ksEmissive=(3.0, 1.7, 0.2))
    mat('line', 'line.dds', shader='ksPerPixelAT', at=True, ksAmbient=0.45, ksDiffuse=0.45, ksAlphaRef=0.5)

    plan_roundabouts()
    VE = build_road()
    plan_side_roads(); lower_verges(VE)
    LU, _, _ = build_terrain(VE)
    build_far()
    build_side_roads()
    build_road_lines()
    build_guardrails()
    build_buildings()
    build_trees(LU)
    build_vines(LU)
    build_rocks()
    build_pads()
    build_roundabout_islands()
    build_bridges(); build_side_parapets()
    build_osm_barriers()
    build_zone_blocks() if ZONE else build_end_blocks()
    build_boundary()
    build_furniture()
    build_street()
    used_mats = []
    def collect(n):
        if n.mesh is not None and n.mesh.mat not in used_mats: used_mats.append(n.mesh.mat)
        for c in n.children: collect(c)
    if ZONE: build_spine_ends(); fill_ground()
    fit_ai_to_road()
    split_large_meshes()
    root = kn5.Node(TRACK_ID, NODES_OUT)
    collect(root)
    mats = [MATS[m] for m in used_mats]
    used_tex = sorted(set(t for m in mats for t in m.tex.values()))
    kn5.write(os.path.join(OUT, TRACK_ID + '.kn5'), [(t, TEX[t]) for t in used_tex], mats, root)
    write_data()
    np.savez(os.path.join(ROOT, 'build', 'centerline.npz'), CX=CX, CZ=CZ, H=H, HW=HW, S=S, I_START=I_START, I_FINISH=I_FINISH)
    np.savez(os.path.join(ROOT, 'build', 'tracks', TRACK_ID + '_centerline.npz'), CX=CX, CZ=CZ, H=H, H_dtm=H_src, HW=HW, S=S,
             I_START=I_START, I_FINISH=I_FINISH, KAPPA=KAPPA, BRIDGE=BRIDGE, LINES=LINES, name=CFG['name'], **({'zone': np.array(ZONE)} if ZONE else {}))
    json.dump({'buildings': BUILDING_QA, 'course_edges': COURSE_EDGES, 'side_roads': [dict(wdt=st['wdt'], bridge=st['bridge'], q=st['q'].round(2).tolist())
                                                      for st in SIDE_STRIPS], **({'zone': ZONE} if ZONE else {})},
              open(OUT.rstrip('/\\') + '_qa.json', 'w'))       # for tools/check_terrain.py
    print('track built ->', OUT, 'nodes', len(NODES_OUT))


if __name__ == '__main__':
    main()
