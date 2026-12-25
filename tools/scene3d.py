"""3D preview of a stage or of a zone before it is built: scene() gives the page the ground, the course, the side roads and the houses in local metres
(x = east, z = -north, like in the game). Heights: the data already downloaded for a track here (TINITALY 10 m), else a tile of the horizon already on the
disk (Copernicus GLO-30), else a small grid asked to Open Topo Data (EU-DEM 25 m). Nothing is written to the disk. PAGE is the part shown by stage_gui.py."""
import os, json, math, re, threading, time, base64
from functools import lru_cache
import numpy as np, requests
from paths import WORK as ROOT, metres_per_degree
from stage_data import UA

WIDTH = dict(motorway=11, trunk=9, primary=8, secondary=7, tertiary=6, unclassified=5, residential=5, living_street=5, service=3.6, track=2.8)
SPEED = dict(motorway=110, trunk=90, primary=70, secondary=60, tertiary=50, unclassified=40, residential=35, living_street=15, service=12, track=8)
MAX_SIDE = 40000.0           # m, longest side of what can be shown
GRID = 1100000               # most points of the ground sent to the page
_EU, _LOCK = {}, threading.Lock()


class Bad(ValueError):
    """message for the user, in Italian"""


# ---- heights
def eudem(pts):
    """heights of [(lat, lon)] from Open Topo Data: 100 points a request, one request a second, nothing asked twice"""
    key = [(round(float(p[0]), 5), round(float(p[1]), 5)) for p in pts]
    with _LOCK:
        want = [k for k in dict.fromkeys(key) if k not in _EU]
        for k in range(0, len(want), 100):
            r = requests.get('https://api.opentopodata.org/v1/eudem25m', params={'locations': '|'.join('%.5f,%.5f' % p for p in want[k:k + 100])}, headers=UA, timeout=30); time.sleep(1.05)
            r.raise_for_status(); _EU.update((p, x['elevation'] or 0) for p, x in zip(want[k:k + 100], r.json()['results']))
        out = [_EU[k] for k in key]
        if len(_EU) > 50000: _EU.clear()
        return out


def filled(Z):
    """grid without holes: every missing height takes the one of the nearest point"""
    Z = np.where(np.isfinite(Z) & (Z > -500), Z, np.nan); bad = np.isnan(Z)
    if bad.all(): raise Bad('Per questa zona non ci sono quote.')
    if bad.any():
        from scipy.ndimage import distance_transform_edt
        Z = Z[tuple(distance_transform_edt(bad, return_distances=False, return_indices=True))]
    return Z


def tinitaly(D):
    """height(lat, lon) from the detailed ground of a track already downloaded"""
    from pyproj import Transformer
    from scipy.ndimage import map_coordinates
    with np.load(os.path.join(D, 'tinitaly.npz')) as f: Z, e0, n1, res = filled(f['Z']), float(f['E0']), float(f['N1']), float(f['res'])
    tr = Transformer.from_crs(4326, 32632, always_xy=True)

    def at(la, lo):
        e, n = tr.transform(lo, la); return map_coordinates(Z, [(n1 - n) / res - .5, (e - e0) / res - .5], order=1, mode='nearest')
    return at


def glo30(bb):
    """height(lat, lon) from the horizon tiles already on the disk; None = not all of them are here"""
    from scipy.ndimage import map_coordinates
    q = 3600; a0, a1, o0, o1 = math.floor(bb[0]), math.floor(bb[1]), math.floor(bb[2]), math.floor(bb[3]); T = {}
    for a in range(a0, a1 + 1):
        for o in range(o0, o1 + 1):
            T[a, o] = os.path.join(ROOT, 'data', 'glo30', 'Copernicus_DSM_COG_10_%s%02d_00_%s%03d_00_DEM.tif' % ('N' if a >= 0 else 'S', abs(a), 'E' if o >= 0 else 'W', abs(o)))
    if not all(map(os.path.exists, T.values())): return None
    import tifffile
    m = 8; r0, r1 = int((a1 + 1 - bb[1]) * q) - m, int((a1 + 1 - bb[0]) * q) + m; c0, c1 = int((bb[2] - o0) * q) - m, int((bb[3] - o0) * q) + m; W = np.full((r1 - r0, c1 - c0), np.nan, np.float32)
    for (a, o), p in T.items():
        t = tifffile.imread(p); y, x = (a1 - a) * q, (o - o0) * q; ya, yb, xa, xb = max(y, r0), min(y + q, r1), max(x, c0), min(x + q, c1)
        if yb > ya and xb > xa: W[ya - r0:yb - r0, xa - c0:xb - c0] = t[ya - y:yb - y, xa - x:xb - x]
    W = filled(W); return lambda la, lo: map_coordinates(W, [(a1 + 1 - la) * q - r0, (lo - o0) * q - c0], order=1, mode='nearest')


# ---- what is already on the disk
def cached(sid, need, want, name):
    """folder of a downloaded track with that file whose data hold the box `need`: the track being edited, else the one that covers most of `want`"""
    top, best = os.path.join(ROOT, 'data', 'stages'), (0, None)
    for d in os.listdir(top) if os.path.isdir(top) else []:
        try:
            with open(os.path.join(top, d, 'meta.json')) as f: b = [float(v) for v in json.load(f)['dem_bbox']]
        except (OSError, ValueError, KeyError, TypeError): continue
        if not (b[0] <= need[0] and b[1] >= need[1] and b[2] <= need[2] and b[3] >= need[3]) or not os.path.exists(os.path.join(top, d, name)): continue
        a = max(0, min(b[1], want[1]) - max(b[0], want[0])) * max(0, min(b[3], want[3]) - max(b[2], want[2])) + (1e3 if d == sid else 0)
        if a > best[0]: best = (a, (os.path.join(top, d), b))
    return best[1]


def metres(v):
    m = re.match(r'\s*(\d+(?:[.,]\d+)?)\s*m?\s*$', str(v)); return float(m.group(1).replace(',', '.')) if m else None


@lru_cache(2)
def osm(fp, stamp):
    """roads [(class, line, node ids, one way, on a bridge or in a tunnel)] and houses [(height, outline)] of the map data of a track, in lat, lon"""
    with open(fp) as f: o = json.load(f)
    xy, roads, houses = o['nodes'], [], []
    for w in o['ways'].values():
        t = w['tags']; ids = [str(n) for n in w['nodes'] if str(n) in xy]; h = re.sub('_link$', '', t.get('highway', ''))
        if h in WIDTH and len(ids) > 1:
            off = 'tunnel' if t.get('tunnel', 'no') != 'no' else 'bridge' if t.get('bridge', 'no') != 'no' else ''
            roads.append((h, np.array([xy[n] for n in ids], float), ids, {'yes': 1, '1': 1, 'true': 1, '-1': -1}.get(t.get('oneway'), int(t.get('junction') == 'roundabout')), off))
        elif t.get('building', 'no') != 'no' and len(ids) > 3 and ids[0] == ids[-1]:
            lv = metres(t.get('building:levels')); low = t['building'] in ('garage', 'garages', 'shed', 'roof', 'hut', 'carport', 'greenhouse', 'cabin')
            houses.append((min(200., max(2.5, metres(t.get('height')) or (lv * 3 + 1.5 if lv else 3. if low else 7.5))), np.array([xy[n] for n in ids[:-1]], float)))
    return roads, houses


def way_on(roads, pts):
    """quickest way through the points on the roads already downloaded, for when the route service does not answer"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    at, P, A, B, W = {}, [], [], [], []; k = np.array(metres_per_degree(pts[0][0]))[::-1]
    for h, q, ids, one, _ in roads:
        n = [at.setdefault(i, len(at)) for i in ids]
        for i, p in zip(n, q):
            if i == len(P): P.append(p)
        s = np.linalg.norm(np.diff(q, axis=0) * k, axis=1) / SPEED[h] + 1e-6
        for a, b, v in ((n[:-1], n[1:], one >= 0), (n[1:], n[:-1], one <= 0)):
            if v: A += a; B += b; W.extend(s)
    if not P: return None
    P = np.array(P); G = coo_matrix((W, (A, B)), (len(P), len(P))); order = np.lexsort((W, B, A)); a, b, w = np.array(A)[order], np.array(B)[order], np.array(W)[order]
    first = np.r_[True, (np.diff(a) != 0) | (np.diff(b) != 0)]; G = coo_matrix((w[first], (a[first], b[first])), (len(P), len(P))).tocsr()          # two ways between the same nodes: the quicker, not the sum
    stop = [int(np.linalg.norm((P - p) * k, axis=1).argmin()) for p in pts]; out = [stop[0]]
    if max(np.linalg.norm((P[i] - p) * k) for i, p in zip(stop, pts)) > 300: return None
    for u, v in zip(stop, stop[1:]):
        _, prev = dijkstra(G, indices=u, return_predecessors=True); leg = [v]
        while leg[-1] != u:
            if prev[leg[-1]] < 0: return None
            leg.append(int(prev[leg[-1]]))
        out += leg[-2::-1]
    return P[out]


# ---- the scene
def point(p):
    return isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and -180 <= v <= 180 for v in p) and abs(p[0]) <= 85


def every(q, s, step):
    """line q (metres along it: s) with a point every `step` m"""
    t = np.linspace(0, s[-1], max(2, int(math.ceil(s[-1] / step)) + 1)); return t, np.c_[np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])]


def along(q): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]


def scene(d):
    """what the page draws, from the points of the stage (or the centre and the side of the zone). Bad = the request makes no sense, or no heights"""
    from scipy.ndimage import gaussian_filter1d, gaussian_filter
    from scipy.spatial import cKDTree
    if not isinstance(d, dict): raise Bad('Richiesta non valida.')
    zone, pts, line, h = d.get('zone') is True, d.get('pts'), d.get('line') or [], d.get('h') or []; size, length, sid = d.get('size'), d.get('length') or 0, re.sub(r'[^\w\-]', '', str(d.get('id') or ''))
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and -1e6 < v < 1e6
    if not isinstance(pts, list) or not 1 <= len(pts) <= 200 or not all(map(point, pts)) or not isinstance(line, list) or len(line) > 60000 or not all(map(point, line)) or not isinstance(h, list) or len(h) > 500 or not all(map(num, h)) or not num(length): raise Bad('Punti non validi.')
    if zone and not (num(size) and 500 <= size <= 10000): raise Bad('Lato della zona non valido.')
    tour = pts[1:] if zone else pts
    if not zone and len(pts) < 2: raise Bad('Metti sulla mappa almeno la partenza e l\u2019arrivo.')
    P = np.array(pts[:1] if zone else pts + line, float); mid = (P.min(0) + P.max(0)) / 2; MX, MY = metres_per_degree(mid[0]); k = np.array([MX, -MY])
    def xz(q): return (np.asarray(q, float).reshape(-1, 2)[:, ::-1] - mid[::-1]) * k
    def box(m): a = P.min(0) - np.array([m / MY, m / MX]); b = P.max(0) + np.array([m / MY, m / MX]); return [a[0], b[0], a[1], b[1]]
    need, want = (box(size / 2), box(size / 2 + 300)) if zone else (box(60), box(1200)); notes = []
    if max((want[1] - want[0]) * MY, (want[3] - want[2]) * MX) > MAX_SIDE: raise Bad('Il percorso \u00e8 troppo lungo per l\u2019anteprima: al massimo %d km da un capo all\u2019altro.' % (MAX_SIDE / 1000 - 2))

    c = cached(sid, need, want, 'osm_all.json'); roads, houses = osm(os.path.join(c[0], 'osm_all.json'), os.path.getmtime(os.path.join(c[0], 'osm_all.json'))) if c else ([], [])
    if len(line) < 2 and len(tour) > 1:
        w = way_on([r for r in roads if r[0] != 'track'], tour) if roads else None
        if w is not None: line = w; h = []; notes.append('Il servizio dei percorsi non ha risposto: ho seguito le strade gi\u00e0 scaricate.')
        elif not zone: raise Bad('Manca il percorso sulle strade: aspetta che compaia in giallo sulla mappa, oppure sposta i punti.')
    # heights
    c = cached(sid, need, want, 'tinitaly.npz'); at = None
    if c: at, src, soft = tinitaly(c[0]), 'TINITALY/01, INGV, CC BY 4.0', 25.; b = c[1]; want = [max(want[0], b[0]), min(want[1], b[1]), max(want[2], b[2]), min(want[3], b[3])]
    if at is None:
        at, src, soft = glo30(want), 'Copernicus DEM GLO-30 \u00a9 DLR e.V. 2010-2014 and \u00a9 Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved', 60.
        if at is not None: notes.append('Quote a 30 m: contano anche gli alberi e i tetti. La pista user\u00e0 quelle a 10 m.')
    (x0, z1), (x1, z0) = xz([want[0], want[2]])[0], xz([want[1], want[3]])[0]; step = max(10., math.sqrt((x1 - x0) * (z1 - z0) / GRID))
    nx, nz = (max(1, int(v // step // 16)) * 16 + 1 for v in (x1 - x0, z1 - z0)); x0 += ((x1 - x0) - (nx - 1) * step) / 2; z0 += ((z1 - z0) - (nz - 1) * step) / 2          # whole blocks of 16 cells: the page draws the far ones with less detail
    X, Z = x0 + np.arange(nx) * step, z0 + np.arange(nz) * step; geo = lambda x, z: (mid[0] - z / MY, mid[1] + x / MX)
    L = xz(line) if len(line) > 1 else None
    if L is not None:
        L = L[np.r_[True, np.linalg.norm(np.diff(L, axis=0), axis=1) > .05]]; s = along(L); full = s[-1]
        if len(L) < 2 or full < 20: L = None
    if at is None:            # a coarse grid from the network, and the profile that the page already has
        soft = 60.; src = 'EU-DEM \u00a9 European Union, Copernicus Land Monitoring Service, EEA'; q, v = np.zeros((0, 2)), np.zeros(0)
        if L is not None and len(h) > 1: q = np.c_[[np.interp(np.linspace(0, full, len(h)), s, L[:, i]) for i in (0, 1)]].T; v = np.array(h, float)
        w = math.sqrt((X[-1] - X[0]) * (Z[-1] - Z[0]) / 400); gx, gz = (np.linspace(a[0], a[-1], max(4, int((a[-1] - a[0]) / w) + 1)) for a in (X, Z)); GX, GZ = np.meshgrid(gx, gz); G = np.c_[GX.ravel(), GZ.ravel()]
        try: q, v = np.r_[q, G], np.r_[v, eudem(np.c_[geo(G[:, 0], G[:, 1])])]; notes.append('Quote approssimate, una ogni %d m: la pista user\u00e0 quelle a 10 m.' % (round(w / 10) * 10))
        except (requests.RequestException, KeyError, ValueError, TypeError):
            if not len(v): raise Bad('Le quote del terreno non arrivano: controlla la connessione e riprova tra poco.')
            notes.append('Il servizio delle quote non risponde: il terreno \u00e8 ricavato solo dal profilo del percorso, lontano dalla strada non \u00e8 vero.')
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        _, i = np.unique(np.round(q), axis=0, return_index=True); q, v = q[i], v[i]; sub = max(1, int(60 // step)); GX, GZ = np.meshgrid(X[::sub], Z[::sub]); f = NearestNDInterpolator(q, v)(GX, GZ)
        if len(q) > 3 and len(v) > len(h):
            t = LinearNDInterpolator(q, v)(GX, GZ); f = np.where(np.isnan(t), f, t)
        f = gaussian_filter(np.asarray(f, float), 2 if len(v) > len(h) else 5, mode='nearest')
        from scipy.ndimage import map_coordinates
        height = lambda x, z: map_coordinates(f, [(z - z0) / step / sub, (x - x0) / step / sub], order=1, mode='nearest')
    else: height = lambda x, z: at(*geo(x, z))
    GX, GZ = np.meshgrid(X, Z); H = height(GX.ravel(), GZ.ravel()).reshape(nz, nx); out = {}
    # the course: smooth, straight over the bridges, and the ground follows it
    if L is not None:
        a = full - length if 20 < length < full else 0.; t, Q = every(L, s, max(5., full / 5000)); ds = t[1]
        Q = np.c_[gaussian_filter1d(Q[:, 0], 1.2, mode='nearest'), gaussian_filter1d(Q[:, 1], 1.2, mode='nearest')]; Y = height(Q[:, 0], Q[:, 1]) if at is not None or len(h) < 2 else np.interp(t / full, np.linspace(0, 1, len(h)), np.array(h, float))
        T = np.gradient(Q, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1), 1e-9)[:, None]; off = np.zeros(len(Q), bool); br = [xz(r[1]) for r in roads if r[4]]
        if br:
            M = [every(b, along(b), 4.) for b in br if along(b)[-1] > 1]; V = np.concatenate([np.gradient(m, axis=0) for _, m in M]); V /= np.maximum(np.linalg.norm(V, axis=1), 1e-9)[:, None]
            r, i = cKDTree(np.concatenate([m for _, m in M])).query(Q, distance_upper_bound=6); ok = np.isfinite(r); off[ok] = abs((T[ok] * V[i[ok]]).sum(1)) > .85
        if off.any() and not off.all(): Y = np.interp(t, t[~off], Y[~off])
        n = max(1, int(round(25 / ds))); Y = gaussian_filter1d(Y, max(soft / ds, 1), mode='nearest'); j = np.arange(len(Y)); g = (Y[np.minimum(j + n, len(Y) - 1)] - Y[np.maximum(j - n, 0)]) / (t[np.minimum(j + n, len(Y) - 1)] - t[np.maximum(j - n, 0)]) * 100
        r, i = cKDTree(Q).query(np.c_[GX.ravel(), GZ.ravel()], distance_upper_bound=step * 5); ok = np.isfinite(r); w = np.clip((r[ok] - 1.6 * step) / (3.2 * step), 0, 1); w = w * w * (3 - 2 * w); F = H.ravel()
        under = np.where(off[i[ok]], np.minimum(F[ok], Y[i[ok]] - .5), Y[i[ok]] - .5); F[ok] = F[ok] * w + under * (1 - w); H = F.reshape(nz, nx); k0 = int(np.searchsorted(t, a))
        out['course'] = np.round(np.c_[Q[:, 0], Y, Q[:, 1], g][k0:], 2).tolist(); tree = cKDTree(Q[::4])
    else: tree = cKDTree(np.zeros((1, 2)))
    # side roads and houses, the nearest first
    inside = lambda q: ((q[:, 0] > X[0] + 1) & (q[:, 0] < X[-1] - 1) & (q[:, 1] > Z[0] + 1) & (q[:, 1] < Z[-1] - 1))
    R, tot = [], 0.
    for r in roads:
        if r[4] == 'tunnel': continue
        q = xz(r[1]); ok = inside(q); a = 0
        for b in list(np.flatnonzero(~ok)) + [len(q)]:              # pieces inside the ground shown
            if b - a > 1: R.append((float(tree.query(q[a:b])[0].min()), WIDTH[r[0]], q[a:b]))
            a = b + 1
    R.sort(key=lambda r: r[0]); keep = []
    for _, w, q in R:
        tot += along(q)[-1]
        if tot > 500000: notes.append('Le strade pi\u00f9 lontane non sono disegnate.'); break
        keep.append([w] + np.round(q, 1).ravel().tolist())
    B = [(hh, q) for hh, q in ((hh, xz(q)) for hh, q in houses) if inside(q).all()]
    if B: dist = tree.query(np.array([q.mean(0) for _, q in B]))[0]; B = [B[i] for i in np.argsort(dist)]
    lo = float(H.min()); mark = xz(tour if len(tour) > 1 or not zone else pts[:1])
    out.update(centre=np.round(xz(pts[:1])[0], 1).tolist(), x0=round(float(x0), 2), z0=round(float(z0), 2), step=step, nx=nx, nz=nz, low=lo, ground=base64.b64encode(np.round((H - lo) * 10).clip(0, 65535).astype('<u2').tobytes()).decode(), roads=keep, houses=[[round(hh, 1)] + np.round(q, 1).ravel().tolist() for hh, q in B[:6000]],
               houses_all=len(B), marks=np.round(mark, 1).tolist(), osm=bool(roads), source=src, notes=notes)
    return out


PAGE = r'''<style>
 #pv{width:100vw;height:100vh;height:100dvh;max-width:none;max-height:none;border:0;border-radius:0;overflow:hidden} #pv[open]{display:grid;grid-template-rows:auto minmax(0,1fr)}
 #pv .ch{position:static;padding:10px 20px;border-bottom:4px solid var(--yel);flex-wrap:wrap} #pv .ch .seg{border-color:#fff;width:230px;margin-left:auto} #pv .ch .seg label+label{border-color:#fff} #pv .ch .seg span{padding:7px 6px} #pv .ch .seg label:hover span{color:var(--ink)} #pv .ch .seg input:checked+span{background:var(--yel);color:var(--ink)} #pv .ch .seg input:disabled+span{opacity:.45;background:none;color:#fff;cursor:default}
 #pvb{position:relative;overflow:hidden;background:linear-gradient(#b4c8d4,#e9eef0 62%)} #pvc{position:absolute;inset:0;width:100%;height:100%;display:block;touch-action:none;cursor:grab} #pvc:active{cursor:grabbing} #pvc:focus-visible{outline:3px solid var(--yel);outline-offset:-3px}
 #pvw{position:absolute;inset:0;display:grid;place-content:center;justify-items:center;gap:12px;padding:20px;background:#fffc;font-weight:650;text-align:center} #pvw .spin{width:26px;height:26px;border-width:3px} #pvw p{margin:0;max-width:52ch}
 .pvp{position:absolute;padding:11px 14px;background:#fff;border:2px solid var(--ink);border-radius:4px;font-size:13.5px} #pvl{left:16px;bottom:16px;width:216px} #pvl h3{margin:0 0 6px;font-size:14px} #pvl ul{list-style:none;margin:0;padding:0} #pvl li{display:flex;align-items:center;gap:9px;padding:2px 0;font-variant-numeric:tabular-nums} #pvl i{width:24px;height:9px;border:1.5px solid var(--ink)} #pvl b{margin-left:auto;font-weight:400;color:var(--mut)}
 #pvg{left:50%;bottom:16px;transform:translateX(-50%);width:min(520px,calc(100% - 520px));min-width:330px} #pvg .stats{margin:0 0 9px;border:0} #pvg .stat{padding:0;border:0} #pvg .stat b{font-size:19px} #pvg input{width:100%;margin:0;accent-color:var(--ink)} #pvg .row{margin-top:7px;align-items:center} #pvg .seg{border-width:1px} #pvg .seg span{padding:7px 4px;font-size:13px}
 #pvn{right:16px;top:16px;display:grid;justify-items:center;padding:5px 9px;font-weight:750;line-height:1} #pvn svg{display:block;margin-bottom:3px} #pvi{right:16px;bottom:16px;max-width:236px;font-size:12px;line-height:1.35;color:var(--mut)} #pvi p{margin:0 0 5px;color:var(--ink)}
 .pvm{position:absolute;left:0;top:0;pointer-events:none;will-change:transform} .pvm .pn{position:absolute;left:-12px;top:-48px} .pvm:after{content:'';position:absolute;left:-1px;top:-25px;width:2px;height:25px;background:var(--ink)}
 @media(max-width:1000px){#pvi{left:16px;right:auto;top:16px;bottom:auto;max-width:min(430px,60%);font-size:11.5px} #pvg{left:auto;right:16px;transform:none;width:calc(100% - 264px);min-width:0}}
</style>
<dialog id="pv" aria-labelledby="pvt"><div class="ch"><h2 id="pvt">Anteprima 3D</h2><div class="seg" role="radiogroup" aria-label="Come guardare"><label><input type="radio" name="pvm" value="orbit" checked onchange="pv.guide(false)"><span>Dall&#39;alto</span></label><label><input type="radio" name="pvm" value="guide" id="pvgo" onchange="pv.guide(true)"><span>Guida</span></label></div><button type="button" onclick="$('pv').close()">Chiudi (Esc)</button></div>
<div id="pvb"><canvas id="pvc" tabindex="0" aria-label="Terreno e percorso in tre dimensioni. Frecce: gira. Pi&ugrave; e meno: avvicina e allontana. Spazio: ferma o riprende la guida."></canvas><div id="pvk"></div>
 <div class="pvp" id="pvl" hidden><h3 id="pvlt">Pendenza della strada</h3><ul id="pvs"></ul></div>
 <div class="pvp" id="pvn" hidden title="Nord"><svg width="18" height="26" viewBox="0 0 18 26" aria-hidden="true"><path d="M9 0L14 13H4Z" fill="#d8262b"/><path d="M9 26L14 13H4Z" fill="#aab2b7"/></svg>N</div>
 <div class="pvp" id="pvi" hidden></div>
 <div class="pvp" id="pvg" hidden><div class="stats"><div class="stat"><b id="pgK"></b><span>strada fatta</span></div><div class="stat"><b id="pgH"></b><span>quota</span></div><div class="stat"><b id="pgS"></b><span>pendenza</span></div></div><input type="range" id="pgR" min="0" max="1000" value="0" aria-label="Posizione lungo il percorso" oninput="pv.jump(this.value/1000)"><div class="row"><button type="button" id="pgP" onclick="pv.play()">Ferma</button><div class="seg" role="radiogroup" aria-label="Velocit&agrave;"><label><input type="radio" name="pvv" value="40" onchange="pv.speed(40)"><span>40</span></label><label><input type="radio" name="pvv" value="80" checked onchange="pv.speed(80)"><span>80</span></label><label><input type="radio" name="pvv" value="140" onchange="pv.speed(140)"><span>140 km/h</span></label></div></div></div>
 <div id="pvw" role="status"></div></div></dialog>
<script>
// ---- 3D preview: plain WebGL 2, metres as in the game (x east, y up, z south), heights never exaggerated
const pv=(()=>{
const SL=[[0,'#ffe14d'],[4,'#ffb01f'],[8,'#ee6c1a'],[12,'#cf1f2a'],[16,'#6b0f3a']], rgb=h=>[1,3,5].map(i=>parseInt(h.substr(i,2),16)), COL=SL.map(s=>rgb(s[1])), cls=g=>{ g=Math.abs(g); let k=0; while(k<4&&g>=SL[k+1][0]) k++; return k; };
const FOV=.9, MAXT=150000, MAXR=30000, MAXB=75000;      // triangles of the ground, pieces of side road, triangles of the houses
const VM=`#version 300 es
in vec3 p; in vec3 n; uniform mat4 M; out vec3 w; out vec3 v; void main(){ w=p; v=n; gl_Position=M*vec4(p,1.); }`;
const FM=`#version 300 es
precision highp float; in vec3 w; in vec3 v; uniform vec3 E; uniform float K,iv,lo,hi,fog; out vec4 o;
void main(){ vec3 n=normalize(v); float q0=dot(n,normalize(vec3(-.55,.7,-.45))), l=K<.5?.6+.5*max(q0,0.):.84+.2*q0; vec3 c;
 if(K<.5){ c=mix(vec3(.70,.77,.66),vec3(.93,.93,.89),clamp((w.y-lo)/max(hi-lo,60.),0.,1.)); c=mix(vec3(.72,.69,.64),c,smoothstep(.55,.85,n.y)); c*=l;
  float a=w.y/iv, f=max(fwidth(a),1e-5), t=abs(fract(a+.5)-.5)/f, b=a/5., f5=max(fwidth(b),1e-5), t5=abs(fract(b+.5)-.5)/f5;
  float q=(1.-smoothstep(.3,1.1,t))*.22*(1.-smoothstep(.12,.35,f))+(1.-smoothstep(.6,1.5,t5))*.3*(1.-smoothstep(.12,.35,f5)); c=mix(c,vec3(.16,.2,.18),q); }
 else if(K<1.5) c=(n.y>.5?vec3(.80,.62,.53):vec3(.97,.95,.91))*l; else c=vec3(.36,.39,.41);
 float d=distance(E,w); c=mix(c,vec3(.89,.92,.93),fog>0.?1.-exp(-d*d*fog):0.); o=vec4(c,1.); }`;
const VR=`#version 300 es
in vec3 p; in vec2 s; in vec4 c; uniform mat4 M; uniform vec3 E; uniform float k,g,b; out vec3 f; out float d;
void main(){ float h=length(s); d=distance(E,p); float l=max(h,d*k), w=l+g*max(.5,d*k*.45); vec3 q=p; q.xz+=s/h*w; f=c.rgb; gl_Position=M*vec4(q,1.);
 vec4 e=M*vec4(q+normalize(E-q)*min(d*.5,b+(l-h)*1.2+d*(.002+b*.002)),1.); if(gl_Position.w>1.&&e.w>1.) gl_Position.z=e.z/e.w*gl_Position.w; }`;
const FR=`#version 300 es
precision highp float; in vec3 f; in float d; uniform vec4 T; uniform float fog; out vec4 o; void main(){ o=vec4(mix(mix(f,T.rgb,T.a),vec3(.89,.92,.93),fog>0.?1.-exp(-d*d*fog):0.),1.); }`;
let gl=null, pm, pr, G=null, seq=0, raf=0, last=0, cam={t:[0,0,0],d:1,y:0,p:.8}, run=null, tris=0; const cv=$('pvc');
function prog(v,f,names){ const p=gl.createProgram(); [[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]].forEach(([t,s])=>{ const h=gl.createShader(t); gl.shaderSource(h,s); gl.compileShader(h); if(!gl.getShaderParameter(h,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(h)); gl.attachShader(p,h); });
  names.forEach((n,i)=>gl.bindAttribLocation(p,i,n)); gl.linkProgram(p); if(!gl.getProgramParameter(p,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p)); const u={p}; for(let i=gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i--;){ const n=gl.getActiveUniform(p,i).name; u[n]=gl.getUniformLocation(p,n); } return u; }
function start(){ if(gl&&!gl.isContextLost()) return true; gl=cv.getContext('webgl2',{antialias:true,alpha:true,powerPreference:'high-performance'}); if(!gl||gl.isContextLost()) return false; pm=prog(VM,FM,['p','n']); pr=prog(VR,FR,['p','s','c']); return true; }
function mesh(parts,idx){ const va=gl.createVertexArray(), bufs=[]; gl.bindVertexArray(va); parts.forEach(([a,n,type,norm],i)=>{ const b=gl.createBuffer(); bufs.push(b); gl.bindBuffer(gl.ARRAY_BUFFER,b); gl.bufferData(gl.ARRAY_BUFFER,a,gl.STATIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i,n,type,norm,0,0); });
  const e=gl.createBuffer(); bufs.push(e); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,e); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,idx,gl.STATIC_DRAW); gl.bindVertexArray(null); tris+=idx.length/3; return {va,bufs,n:idx.length}; }
function free(){ if(raf) cancelAnimationFrame(raf); raf=0; if(G&&gl) G.all.forEach(m=>{ m.bufs.forEach(b=>gl.deleteBuffer(b)); gl.deleteVertexArray(m.va); }); G=null; run=null; $('pvk').innerHTML=''; }

// ---- ground: blocks of 16 x 16 cells, all of them near the course and one every 2, 4, 8 far from it; a skirt under each block hides the seams
function ground(r){
  const b=atob(r.ground), {nx,nz,x0,z0,step}=r, H=new Float32Array(nx*nz); for(let i=0;i<H.length;i++) H[i]=r.low+(b.charCodeAt(2*i)|b.charCodeAt(2*i+1)<<8)/10;
  const bx=(nx-1)/16, bz=(nz-1)/16, far=new Float32Array(bx*bz), C=r.course||[[0,0,0]], every=Math.max(1,Math.floor(C.length/600)); let hi=-1e9; for(const h of H) if(h>hi) hi=h;
  for(let j=0;j<bz;j++) for(let i=0;i<bx;i++){ const x=x0+(i*16+8)*step, z=z0+(j*16+8)*step; let d=1e18; for(let k=0;k<C.length;k+=every) d=Math.min(d,(C[k][0]-x)**2+(C[k][2]-z)**2); far[j*bx+i]=Math.sqrt(d); }
  let R=1e5, lv; for(;;R*=.85){ let n=0; lv=Uint8Array.from(far,d=>{ const s=d<R?1:d<2.5*R?2:d<6*R?4:8, m=16/s; n+=2*m*m+8*m; return s; }); if(n<(r.houses.length?MAXT:MAXT*1.5)||R<1) break; }
  const P=[], N=[], I=[], at=(i,j)=>H[j*nx+i];
  const put=(i,j,y)=>{ const a=Math.max(0,i-1), c=Math.min(nx-1,i+1), e=Math.max(0,j-1), f=Math.min(nz-1,j+1), gx=-(at(c,j)-at(a,j))/((c-a)*step), gz=-(at(i,f)-at(i,e))/((f-e)*step), l=Math.hypot(gx,1,gz); P.push(x0+i*step,y,z0+j*step); N.push(gx/l*127,127/l,gz/l*127); return P.length/3-1; };
  for(let q=0;q<bz;q++) for(let p=0;p<bx;p++){ const s=lv[q*bx+p], m=16/s, o=P.length/3, w=m+1, k=(i,j)=>o+j*w+i;
    for(let j=0;j<=m;j++) for(let i=0;i<=m;i++) put(p*16+i*s,q*16+j*s,at(p*16+i*s,q*16+j*s));
    for(let j=0;j<m;j++) for(let i=0;i<m;i++) I.push(k(i,j),k(i+1,j+1),k(i+1,j),k(i,j),k(i,j+1),k(i+1,j+1));
    const edge=(f,out)=>{ if(out) return; let a=-1; for(let t=0;t<=m;t++){ const [i,j]=f(t), g=[p*16+i*s,q*16+j*s], c=put(g[0],g[1],at(g[0],g[1])-s*step*1.5-3); if(t){ const u=f(t-1); I.push(k(u[0],u[1]),k(i,j),c,k(u[0],u[1]),c,a); } a=c; } };
    edge(t=>[t,0],!q); edge(t=>[t,m],q==bz-1); edge(t=>[0,t],!p); edge(t=>[m,t],p==bx-1); }
  const base=r.low-Math.max(25,(hi-r.low)*.08), W=[], V=[], J=[], wall=(n,f)=>{ for(let t=0;t<=n;t++){ const [i,j]=f(t); W.push(x0+i*step,at(i,j),z0+j*step,x0+i*step,base,z0+j*step); V.push(0,127,0,0,127,0); if(t){ const e=W.length/3; J.push(e-4,e-3,e-2,e-3,e-1,e-2); } } };      // the cut sides, as in a model
  { const S=(n,fix)=>{ const l=[]; for(let i=0;i<n;i+=1) l.push(i); return l; }; const side=(n,f,L)=>{ const T_=[]; for(let i=0;i<n;i+=L(i)) T_.push(i); if(T_[T_.length-1]!=n-1) T_.push(n-1); wall(T_.length-1,t=>f(T_[t])); };
    const l=(p,q)=>lv[Math.min(q,bz-1)*bx+Math.min(p,bx-1)]; side(nx,i=>[i,0],i=>l(i>>4,0)); side(nx,i=>[i,nz-1],i=>l(i>>4,bz-1)); side(nz,j=>[0,j],j=>l(0,j>>4)); side(nz,j=>[nx-1,j],j=>l(bx-1,j>>4)); }
  const g={H,hi,bx,bz,lv,nx,nz,x0,z0,step,ms:mesh([[new Float32Array(P),3,gl.FLOAT],[new Int8Array(N),3,gl.BYTE,true]],new Uint32Array(I)),wall:mesh([[new Float32Array(W),3,gl.FLOAT],[new Int8Array(V),3,gl.BYTE,true]],new Uint32Array(J))};
  g.at=(x,z)=>{      // height of the triangle drawn there, whatever the detail of its block
    const u=Math.max(0,Math.min(nx-1.001,(x-x0)/step)), v=Math.max(0,Math.min(nz-1.001,(z-z0)/step)), s=lv[(v>>4)*bx+(u>>4)], i=Math.floor(u/s)*s, j=Math.floor(v/s)*s, a=(u-i)/s, c=(v-j)/s, h=at(i,j), k=at(i+s,j+s); return a>c?h+(at(i+s,j)-h)*a+(k-at(i+s,j))*c:h+(at(i,j+s)-h)*c+(k-at(i,j+s))*a; };
  return g; }

// ---- roads: ribbons whose half width is stretched by the shader when they would be thinner than a line on the screen
function ribbons(){ return {p:[],s:[],c:[],i:[]}; }
function ribbon(B,L_,half,y,col){ const n=L_.length, D=L_.map((q,i)=>{ const a=L_[Math.max(0,i-1)], b=L_[Math.min(n-1,i+1)], l=Math.hypot(b[0]-a[0],b[1]-a[1])||1; return [-(b[1]-a[1])/l*half,(b[0]-a[0])/l*half]; });
  for(let i=1;i<n;i++){ const o=B.p.length/3, c=col(i); [i-1,i].forEach(k=>[-1,1].forEach(e=>{ const [x,z]=L_[k], sx=D[k][0]*e, sz=D[k][1]*e; B.p.push(x,y(k,x+sx,z+sz),z); B.s.push(sx||1e-3,sz); B.c.push(...c,255); })); B.i.push(o,o+1,o+2,o+1,o+3,o+2); } }
const roadMesh=B=>B.i.length?mesh([[new Float32Array(B.p),3,gl.FLOAT],[new Float32Array(B.s),2,gl.FLOAT],[new Uint8Array(B.c),4,gl.UNSIGNED_BYTE,true]],new Uint32Array(B.i)):null;
function sides(r,g,km_){ const B=ribbons(); let tot=0; const Q=r.roads.map(q=>{ const l=[]; for(let i=1;i<q.length;i+=2) l.push([q[i],q[i+1]]); for(let i=1;i<l.length;i++) tot+=Math.hypot(l[i][0]-l[i-1][0],l[i][1]-l[i-1][1]); return [q[0]/2,l]; }), sub=Math.max(12,tot/MAXR*1.6);
  for(const [half,l] of Q){ if(B.i.length/6>MAXR) break; const m=[l[0]]; for(let i=1;i<l.length;i++){ const n=Math.max(1,Math.round(Math.hypot(l[i][0]-l[i-1][0],l[i][1]-l[i-1][1])/sub)); for(let k=1;k<=n;k++) m.push([l[i-1][0]+(l[i][0]-l[i-1][0])*k/n,l[i-1][1]+(l[i][1]-l[i-1][1])*k/n]); }
    let col=()=>[104,112,118]; if(km_){ const h=m.map(p=>g.at(p[0],p[1])), s=[0]; for(let i=1;i<m.length;i++) s.push(s[i-1]+Math.hypot(m[i][0]-m[i-1][0],m[i][1]-m[i-1][1])); col=i=>{ let a=i-1, b=i; while(a>0&&s[i]-s[a]<30) a--; while(b<m.length-1&&s[b]-s[i-1]<30) b++; const k=cls((h[b]-h[a])/Math.max(s[b]-s[a],10)*100); km_[k]+=s[i]-s[i-1]; return COL[k]; }; }
    ribbon(B,m,half,(k,x,z)=>g.at(x,z)+.25,col); }
  return roadMesh(B); }

// ---- houses: the outline pulled up, the roof cut into triangles by its ears
function ears(q){ const n=q.length, area=q.reduce((a,p,i)=>{ const b=q[(i+1)%n]; return a+p[0]*b[1]-b[0]*p[1]; },0), o=[...q.keys()], T=[]; if(area<0) o.reverse(); const cr=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); let stop=n*n;
  while(o.length>3&&stop-->0){ let cut=false; for(let i=0;i<o.length;i++){ const A=o[(i+o.length-1)%o.length], B=o[i], C=o[(i+1)%o.length]; if(cr(q[A],q[B],q[C])<0) continue; if(o.some(k=>k!=A&&k!=B&&k!=C&&cr(q[A],q[B],q[k])>0&&cr(q[B],q[C],q[k])>0&&cr(q[C],q[A],q[k])>0)) continue; T.push(A,B,C); o.splice(i,1); cut=true; break; } if(!cut) break; }
  if(o.length==3) T.push(...o); return T; }
function houses(r,g){ const P=[], N=[], I=[]; let done=0; for(const h of r.houses){ const q=[]; for(let i=1;i<h.length;i+=2) q.push([h[i],h[i+1]]); if(q.length>250) continue; if(I.length/3+q.length*3>MAXB) break; done++;
    const y=q.map(p=>g.at(p[0],p[1])), lo=Math.min(...y)-.5, up=y.reduce((a,b)=>a+b)/q.length+h[0], n=q.length; if(q.reduce((a,p,i)=>{ const b=q[(i+1)%n]; return a+p[0]*b[1]-b[0]*p[1]; },0)<0) q.reverse();
    for(let i=0;i<n;i++){ const a=q[i], b=q[(i+1)%n], l=Math.hypot(b[0]-a[0],b[1]-a[1])||1, x=(b[1]-a[1])/l*127, z=-(b[0]-a[0])/l*127, o=P.length/3; P.push(a[0],lo,a[1],b[0],lo,b[1],a[0],up,a[1],b[0],up,b[1]); for(let k=0;k<4;k++) N.push(x,0,z); I.push(o,o+1,o+2,o+1,o+3,o+2); }
    const o=P.length/3; q.forEach(p=>{ P.push(p[0],up,p[1]); N.push(0,127,0); }); ears(q).forEach(k=>I.push(o+k)); }
  return [I.length?mesh([[new Float32Array(P),3,gl.FLOAT],[new Int8Array(N),3,gl.BYTE,true]],new Uint32Array(I)):null,done]; }

function build3(r){ tris=0; const g=ground(r), C=r.course, km_=[0,0,0,0,0]; G={g,C,all:[g.ms,g.wall]}; const loose=!C&&r.roads.length;
  G.sides=sides(r,g,loose?km_:null); let shown; [G.houses,shown]=houses(r,g);
  if(C){ const B=ribbons(), s=[0]; for(let i=1;i<C.length;i++){ s.push(s[i-1]+Math.hypot(C[i][0]-C[i-1][0],C[i][2]-C[i-1][2])); km_[cls(C[i][3])]+=s[i]-s[i-1]; } G.s=s; ribbon(B,C.map(c=>[c[0],c[2]]),3.5,k=>C[k][1],i=>COL[cls(C[i][3])]); G.course=roadMesh(B); }
  if(mode=='zone'){ const B=ribbons(), h=S.size/2, l=[]; [[-h,-h,1,0],[h,-h,0,1],[h,h,-1,0],[-h,h,0,-1]].forEach(([x,z,u,v])=>{ for(let k=0;k<S.size;k+=10) l.push([r.centre[0]+x+u*k,r.centre[1]+z+v*k]); }); l.push(l[0]); ribbon(B,l,2,(k,x,z)=>g.at(x,z)+.25,()=>[21,24,27]); G.frame=roadMesh(B); }      // the square of the zone
  [G.sides,G.houses,G.course,G.frame].forEach(m=>{ if(m) G.all.push(m); }); G.loose=loose; G.size=Math.hypot(g.nx,g.nz)*g.step; const rel=g.hi-r.low; G.iv=rel>1200?25:rel>150?10:5;
  $('pvl').hidden=!C&&!loose; $('pvlt').textContent=C?'Pendenza del percorso':'Pendenza delle strade'; $('pvs').innerHTML=SL.map(([a,c],i)=>`<li><i style="background:${c}"></i>${i<4?a+'\u2013'+SL[i+1][0]+' %':'oltre '+a+' %'}<b>${num(km_[i]/1000,1)} km</b></li>`).join('');
  const N_=[...r.notes]; if(!r.osm) N_.push('Strade attorno e case compaiono dopo il primo download della pista.'); if(shown<Math.min(r.houses_all,r.houses.length)||r.houses.length<r.houses_all) N_.push(`Disegnate ${num(shown)} case su ${num(r.houses_all)}, le pi\u00f9 vicine.`);
  $('pvi').innerHTML=N_.map(t=>`<p>${esc(t)}</p>`).join('')+`Quote: ${esc(r.source)}. Strade${r.osm?' e case':''}: \u00a9 OpenStreetMap contributors`; $('pvi').hidden=$('pvn').hidden=false;
  const n=r.marks.length; G.marks=r.marks.map((m,i)=>{ const z=mode=='zone', [c,t]=z&&n<2?[GREEN,'P']:stopLook(i,n), e=document.createElement('div'); e.className='pvm'; e.innerHTML=`<div class="pn" style="background:${c}">${t}</div>`; $('pvk').append(e); return {e,p:[m[0],g.at(m[0],m[1]),m[1]]}; });
  if(C&&r.marks.length>1&&mode=='stage') G.marks[0].p=C[0].slice(0,3);      // the official length moves the start
  home(); $('pvgo').disabled=!C; $('pvgo').parentNode.title=C?'':'Serve un percorso: in una zona aggiungi almeno due tappe'; }
function home(){ const C=G.C, g=G.g; let a=[1e9,1e9], b=[-1e9,-1e9]; (C||[[g.x0+g.nx*g.step*.15,0,g.z0+g.nz*g.step*.15],[g.x0+g.nx*g.step*.85,0,g.z0+g.nz*g.step*.85]]).forEach(c=>{ a=[Math.min(a[0],c[0]),Math.min(a[1],c[2])]; b=[Math.max(b[0],c[0]),Math.max(b[1],c[2])]; });
  const x=(a[0]+b[0])/2, z=(a[1]+b[1])/2, asp=cv.clientWidth/Math.max(cv.clientHeight,1); cam={t:[x,g.at(x,z),z],y:.45,p:.72,d:Math.max(300,Math.max((b[0]-a[0])/Math.min(asp,1.6),(b[1]-a[1])*.95)*1.55)}; if(!C) cam.t[2]+=cam.d*.17; else cam.t[2]+=cam.d*.04; }

// ---- drawing: a new picture only when something moves
function look(e,t,near,far){ const s=1/Math.tan(FOV/2), as=cv.width/cv.height, f=t.map((v,i)=>v-e[i]), l=Math.hypot(...f), F=f.map(v=>v/l), r=Math.hypot(F[2],F[0])||1e-6, X=[-F[2]/r,0,F[0]/r], U=[X[1]*F[2]-X[2]*F[1],X[2]*F[0]-X[0]*F[2],X[0]*F[1]-X[1]*F[0]], dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2], q=(far+near)/(near-far), w=2*far*near/(near-far), a=s/as;
  return new Float32Array([X[0]*a,U[0]*s,-F[0]*q,F[0],X[1]*a,U[1]*s,-F[1]*q,F[1],X[2]*a,U[2]*s,-F[2]*q,F[2],-dot(X,e)*a,-dot(U,e)*s,dot(F,e)*q+w,-dot(F,e)]); }
function onCourse(d){ const s=G.s, C=G.C; let a=0, b=s.length-1; d=Math.max(0,Math.min(s[b],d)); while(b-a>1){ const m=(a+b)>>1; if(s[m]<=d) a=m; else b=m; } const t=(d-s[a])/((s[b]-s[a])||1); return C[a].map((v,i)=>v+(C[b][i]-v)*t); }
const ask=()=>{ if(!raf&&G) raf=requestAnimationFrame(draw); };
function draw(now){
  raf=0; if(!G||!$('pv').open||gl.isContextLost()) return; const q=Math.min(devicePixelRatio||1,1.5), w=Math.round(cv.clientWidth*q), h=Math.round(cv.clientHeight*q); if(!w||!h) return; if(cv.width!=w||cv.height!=h){ cv.width=w; cv.height=h; }
  const g=G.g; let e,t,near,far,fog=0;
  if(run){ const end=G.s[G.s.length-1]; if(run.on){ run.d+=Math.min(.1,(now-(last||now))/1000)*run.v/3.6; if(run.d>=end){ run.d=end; run.on=false; hud(); } } last=now; if(!run.hold){ run.y*=.9; run.p*=.9; if(Math.abs(run.y)+Math.abs(run.p)<.002) run.y=run.p=0; }
    const c=onCourse(run.d), a=onCourse(Math.min(run.d+16,end)), b=run.d+16>end?onCourse(Math.max(0,end-16)):null, f=b?[c[0]-b[0],c[1]-b[1],c[2]-b[2]]:[a[0]-c[0],a[1]-c[1],a[2]-c[2]], y=Math.atan2(f[0],-f[2])+run.y, p=Math.max(-1.2,Math.min(1.2,Math.atan2(f[1],Math.hypot(f[0],f[2]))-.02+run.p));
    e=[c[0],c[1]+1.2,c[2]]; t=[e[0]+Math.sin(y)*Math.cos(p),e[1]+Math.sin(p),e[2]-Math.cos(y)*Math.cos(p)]; near=.3; far=Math.min(G.size*1.2,14000); fog=1/(5200*5200); $('pvn').firstElementChild.style.transform=`rotate(${-y}rad)`; hud(c);
  }else{ const {t:T_,d,y,p}=cam; e=[T_[0]-Math.sin(y)*Math.cos(p)*d,T_[1]+Math.sin(p)*d,T_[2]+Math.cos(y)*Math.cos(p)*d]; const over=e[0]>g.x0&&e[2]>g.z0&&e[0]<g.x0+g.nx*g.step&&e[2]<g.z0+g.nz*g.step, gr=over?g.at(e[0],e[2]):-1e9; e[1]=Math.max(e[1],gr+3); t=T_; near=Math.max(.5,Math.min(d*.05,over?(e[1]-gr)*.4:d*.05)); far=d+G.size*1.6; $('pvn').firstElementChild.style.transform=`rotate(${-y}rad)`; }
  const M=look(e,t,near,far), px=2*Math.tan(FOV/2)/cv.clientHeight;
  gl.viewport(0,0,w,h); gl.clearColor(0,0,0,0); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
  gl.useProgram(pm.p); gl.uniformMatrix4fv(pm.M,false,M); gl.uniform3fv(pm.E,e); gl.uniform1f(pm.iv,G.iv); gl.uniform1f(pm.lo,G.low); gl.uniform1f(pm.hi,g.hi); gl.uniform1f(pm.fog,fog);
  [[g.ms,0],[G.houses,1],[g.wall,2]].forEach(([m,k])=>{ if(!m) return; gl.uniform1f(pm.K,k); gl.bindVertexArray(m.va); gl.drawElements(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,0); });
  gl.useProgram(pr.p); gl.uniformMatrix4fv(pr.M,false,M); gl.uniform3fv(pr.E,e); gl.uniform1f(pr.fog,fog);
  const rib=(m,k,o,b,ink)=>{ if(!m) return; gl.uniform1f(pr.k,run?0:k*px); gl.uniform1f(pr.g,o); gl.uniform1f(pr.b,b); gl.uniform4fv(pr.T,ink?[.08,.09,.11,1]:[0,0,0,0]); gl.bindVertexArray(m.va); gl.drawElements(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,0); };
  if(G.loose) rib(G.sides,1.4,.8,.05,true); rib(G.frame,1.2,0,.2,true); rib(G.sides,G.loose?1.4:.7,0,.2); rib(G.course,3,1,.3,true); rib(G.course,3,0,.5);
  gl.bindVertexArray(null);
  G.marks.forEach(({e:el,p})=>{ const c=[0,1,2,3].map(i=>M[i]*p[0]+M[4+i]*p[1]+M[8+i]*p[2]+M[12+i]), on=c[3]>1&&Math.abs(c[0])<c[3]*1.1&&Math.abs(c[1])<c[3]*1.2; el.style.display=on?'':'none'; if(!on) return; let hid=false; for(let i=1;i<30&&!hid;i++){ const u=i/30, x=p[0]+(e[0]-p[0])*u, z=p[2]+(e[2]-p[2])*u; if(x>g.x0&&z>g.z0&&x<g.x0+g.nx*g.step&&z<g.z0+g.nz*g.step&&g.at(x,z)>p[1]+(e[1]-p[1])*u+4) hid=true; }
    el.style.opacity=hid?.35:1; el.style.transform=`translate(${(c[0]/c[3]*.5+.5)*cv.clientWidth}px,${(.5-c[1]/c[3]*.5)*cv.clientHeight}px)`; });
  if(run&&(run.on||!run.hold&&(run.y||run.p))) ask(); }
function hud(c){ if(!run) return; $('pgP').textContent=run.on?'Ferma':run.d>=G.s[G.s.length-1]?'Da capo':'Riprendi'; if(!c) return; $('pgK').textContent=num(run.d/1000,2)+' km'; $('pgH').textContent=num(c[1])+' m'; $('pgS').textContent=(c[3]>.5?'+':'')+num(Math.round(c[3])||0)+' %'; if(document.activeElement!=$('pgR')||run.on) $('pgR').value=run.d/G.s[G.s.length-1]*1000; }

// ---- commands
const guide=on=>{ if(!G||on&&!G.C) return; last=0; run=on?{d:0,v:+document.querySelector('input[name=pvv]:checked').value,on:true,y:0,p:0,hold:false}:null; $('pvg').hidden=!on; cv.focus(); ask(); };
const play=()=>{ if(!run) return; if(!run.on&&run.d>=G.s[G.s.length-1]) run.d=0; run.on=!run.on; last=0; hud(); ask(); }, jump=t=>{ if(run){ run.d=t*G.s[G.s.length-1]; run.on=false; hud(); ask(); } }, speed=v=>{ if(run) run.v=v; };
const turn=(dx,dy)=>{ if(run){ run.y+=dx*.004; run.p-=dy*.004; } else { cam.y+=dx*.006; cam.p=Math.max(.04,Math.min(1.54,cam.p+dy*.006)); } ask(); };
const zoom=f=>{ if(!G||run) return; cam.d=Math.max(25,Math.min(G.size*2,cam.d*f)); ask(); };
const pan=(dx,dy)=>{ if(run) return turn(dx,dy); const g=G.g, k=cam.d*2*Math.tan(FOV/2)/cv.clientHeight, c=Math.cos(cam.y), s=Math.sin(cam.y), v=dy/Math.max(.35,Math.sin(cam.p)); const x=Math.max(g.x0,Math.min(g.x0+(g.nx-1)*g.step,cam.t[0]-(dx*c-v*s)*k)), z=Math.max(g.z0,Math.min(g.z0+(g.nz-1)*g.step,cam.t[2]-(dx*s+v*c)*k)); cam.t=[x,g.at(x,z),z]; ask(); };
const ptr=new Map(); let gap=0;
cv.addEventListener('pointerdown',e=>{ if(!G) return; cv.setPointerCapture(e.pointerId); ptr.set(e.pointerId,[e.clientX,e.clientY]); gap=0; if(run) run.hold=true; });
cv.addEventListener('pointermove',e=>{ const o=ptr.get(e.pointerId); if(!o||!G) return; const dx=e.clientX-o[0], dy=e.clientY-o[1]; ptr.set(e.pointerId,[e.clientX,e.clientY]); if(ptr.size>1){ const [a,b]=[...ptr.values()], d=Math.hypot(a[0]-b[0],a[1]-b[1]); if(gap) zoom(gap/d); gap=d; pan(dx/2,dy/2); } else if(e.buttons&2||e.shiftKey) pan(dx,dy); else turn(dx,dy); });
['pointerup','pointercancel'].forEach(n=>cv.addEventListener(n,e=>{ ptr.delete(e.pointerId); gap=0; if(run&&!ptr.size){ run.hold=false; ask(); } }));
cv.addEventListener('contextmenu',e=>e.preventDefault()); cv.addEventListener('wheel',e=>{ e.preventDefault(); zoom(Math.exp(Math.max(-200,Math.min(200,e.deltaY*(e.deltaMode?30:1)))*.0012)); },{passive:false});
cv.addEventListener('keydown',e=>{ const a={ArrowLeft:[-14,0],ArrowRight:[14,0],ArrowUp:[0,-14],ArrowDown:[0,14]}[e.key]; if(!G) return; if(a) turn(...a); else if(e.key=='+') zoom(.85); else if(e.key=='-') zoom(1.18); else if(e.key==' ') play(); else return; e.preventDefault(); });
cv.addEventListener('webglcontextlost',e=>{ e.preventDefault(); if(G){ G=null; run=null; wait('La scheda video ha interrotto l\u2019anteprima. Chiudi e riaprila.'); } });
new ResizeObserver(ask).observe(cv);
$('pv').addEventListener('close',()=>{ seq++; ptr.clear(); free(); ['pvl','pvn','pvi','pvg'].forEach(i=>{$(i).hidden=true;}); $('pv3').focus(); });
function wait(t,busy){ $('pvw').hidden=!t; $('pvw').innerHTML=t?(busy?'<span class="spin"></span>':'')+`<p>${esc(t)}</p>`:''; }
async function open(){
  say(''); if(mode=='stage'&&S.pts.length<2) return say('Metti sulla mappa almeno la partenza e l\'arrivo.'); if(!S.pts.length) return say('Fai clic sulla mappa per scegliere il centro della zona.');
  const my=++seq, st=S, z=mode=='zone'; document.querySelector('input[name=pvm]').checked=true; $('pvgo').disabled=true; $('pv').showModal(); wait('Preparo il terreno...',true);
  for(let i=0;i<75&&st.wait&&my==seq;i++) await new Promise(r=>setTimeout(r,200)); if(my!=seq) return;
  let r; try{ if(!start()) throw Error('Questo computer non riesce a mostrare il 3D: WebGL 2 non \u00e8 disponibile.');
    try{ r=await api('/api/preview',{zone:z,pts:z?[st.pts[0],...(st.tappe.length>1?st.tappe:[])]:st.pts,size:st.size,line:st.line?st.line.geom:null,h:!z&&st.prof||null,length:z?0:+$('len').value||0,id:st.edit?st.edit.id:''}); }catch(e){ throw Error('Il programma non risponde: controlla che la sua finestra sia aperta.'); }
    if(my!=seq) return; if(r.error) throw Error(r.error); build3(r); G.low=r.low; wait(''); cv.focus(); ask();
  }catch(e){ if(my==seq){ free(); wait(e.message); } } }
return {open,guide,play,jump,speed,info:()=>({tris,run,cam,ready:!!G})};
})();
</script>'''
