"""Small roads that OpenStreetMap does not have (farm tracks, lanes, drives to the houses), from the regional map of Veneto at 1:5000
(Regione del Veneto, L.R. n. 28/76, Formazione della Carta Tecnica Regionale, IODL 2.0). The map draws the two edges of a road: the axis is found between them.
Written to osm_access.json in the same form as the OSM data, joined to the roads that are already there; what does not reach any road is left out."""
import os, io, json, math, struct, zipfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

BASE = 'https://idt2.regione.veneto.it/idt/'
WFS = 'https://idt2-geoserver.regione.veneto.it/geoserver/ows'
KIND = {'0206': 'service', '0207': 'service', '0208': 'service', '0208A': 'service', '0210': 'track', '0212': 'drive'}          # code in the map -> what it becomes
OURS = {'primary', 'secondary', 'tertiary', 'unclassified', 'residential', 'service', 'living_street', 'track', 'motorway', 'trunk', 'motorway_link', 'trunk_link', 'primary_link', 'secondary_link', 'tertiary_link'}


def dbf(b):
    n, h, r = struct.unpack('<IHH', b[4:12]); F = []; p = 32
    while b[p] != 13: F.append((b[p:p + 11].split(b'\0')[0].decode('latin1'), b[p + 16])); p += 32
    out = []
    for i in range(n):
        q = h + i * r + 1; d = {}
        for k, l in F: d[k] = b[q:q + l].decode('latin1').strip(); q += l
        out.append(d)
    return out


def shp(b):
    """lines of a shape file: [[points of a part, ...], ...]"""
    p = 100; out = []
    while p + 8 <= len(b):
        l = struct.unpack('>i', b[p + 4:p + 8])[0] * 2; q = p + 8; t = struct.unpack('<i', b[q:q + 4])[0]; parts = []
        if t in (3, 5, 13, 15, 23, 25):
            k, nv = struct.unpack('<2i', b[q + 36:q + 44]); I = list(struct.unpack('<%di' % k, b[q + 44:q + 44 + 4 * k])) + [nv]
            V = np.frombuffer(b, '<f8', nv * 2, q + 44 + 4 * k).reshape(-1, 2); parts = [V[a:c] for a, c in zip(I[:-1], I[1:]) if c - a > 1]
        out.append(parts); p += 8 + l
    return out


def dens(p, s=2.0):
    p = np.asarray(p, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; t = np.linspace(0, L[-1], max(2, int(L[-1] / s) + 1)); return np.c_[np.interp(t, L, p[:, 0]), np.interp(t, L, p[:, 1])]


def length(p): return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def sheets(bb, cache, get, ua):
    """the sheets of the map over the box, downloaded once: [zip file]. The later editions hold only what changed: the last complete one is taken"""
    os.makedirs(cache, exist_ok=True); r = get(WFS, params=dict(service='WFS', version='2.0.0', request='GetFeature', outputFormat='application/json', srsName='EPSG:4326', typeNames='rv:c0101011_ctr5000', count=500, bbox='%.5f,%.5f,%.5f,%.5f,urn:ogc:def:crs:EPSG::4326' % (bb[0], bb[2], bb[1], bb[3])), headers=ua, timeout=90)
    codes = {str(f['properties']['a_codice']).zfill(6) for f in r.json()['features']}; ok = lambda c: os.path.join(cache, c + '.zip'); todo = {c for c in codes if not os.path.exists(ok(c))}; found = {}
    for prov in ('026', '025', '024', '023', '028', '027', '029') if todo else ():
        p = os.path.join(cache, 'list_%s.json' % prov)
        if not os.path.exists(p):
            L = get(BASE + 'download/layerDownload/getCartaTecnicaByProvincia', params=dict(codIstatProvincia=prov, formatoFile='SHAPE'), headers=ua, timeout=240).json().get('result') or []; L = L if isinstance(L, list) else L.get('data') or []
            if not L: raise ValueError('no list of the sheets of province ' + prov)
            with open(p, 'w', encoding='utf8') as f: json.dump([(x['a_codice'], x['agg'], x['dataCtrDtmId']) for x in L if x.get('tipo') == 'CTRN5000' and 'Ovest' in str(x.get('fuso')) and x.get('dataCtrDtmId')], f)
        for c, y, i in json.load(open(p, encoding='utf8')):
            if c in todo: found.setdefault(c, set()).add((str(y), str(i)))
        if todo <= set(found): break
    for c in sorted(todo & set(found)):
        for y, i in sorted(found[c], reverse=True):
            b = get(BASE + 'download/layerDownload/downloadCtrn5000_10000_Ctrr10000', params=dict(dataCtrDtmId=i), headers=ua, timeout=400).content
            try: n = zipfile.ZipFile(io.BytesIO(b)).namelist()
            except zipfile.BadZipFile: raise OSError('sheet %s cut short' % c)          # (nothing is written: the next time it is asked again)
            if not any('o_p/' in q for q in n):
                with open(ok(c), 'wb') as f: f.write(b)
                break
    return [ok(c) for c in sorted(codes) if os.path.exists(ok(c))]


def axes(E):
    """axes of the roads drawn as two edges, E = [(kind, points every 2 m)]: from every point of an edge to the other edge straight across, 2.2 to 7 m away; half way is the axis. [(kind, points, width)]"""
    P = np.concatenate([p for _, p in E]); own = np.concatenate([np.full(len(p), i) for i, (_, p) in enumerate(E)]); pos = np.concatenate([np.arange(len(p)) for _, p in E]); D = np.concatenate([np.gradient(p, axis=0) for _, p in E]); D /= np.linalg.norm(D, axis=1, keepdims=True) + 1e-9
    T = cKDTree(P); d, J = T.query(P, k=24, distance_upper_bound=7.0); J = np.where(np.isfinite(d), J, 0); V = P[J] - P[:, None]; along = np.abs((V * D[:, None]).sum(2))
    good = np.isfinite(d) & (d > 2.2) & (along < 0.35 * d) & (np.abs((D[J] * D[:, None]).sum(2)) > 0.9) & ((own[J] != own[:, None]) | (np.abs(pos[J] - pos[:, None]) > 12)); d = np.where(good, d, np.inf); j = d.argmin(1); w = d[np.arange(len(P)), j]; M = (P + P[J[np.arange(len(P)), j]]) / 2; out = []
    side = np.sign(D[:, 0] * (M - P)[:, 1] - D[:, 1] * (M - P)[:, 0])
    for i, (k, p) in enumerate(E):
        s = np.where(own == i)[0]; g = s[np.isfinite(w[s])]
        if len(g) < 5: continue
        for r in np.split(g, np.where((np.diff(g) > 4) | (np.diff(side[g]) != 0) | (np.linalg.norm(np.diff(M[g], axis=0), axis=1) > 10))[0] + 1):
            if len(r) >= 5: out.append((k, M[r], float(np.median(w[r]))))
    return out


def smooth(p, s=3.0):
    if len(p) < 5: return p
    q = np.stack([gaussian_filter1d(p[:, i], s, mode='nearest') for i in (0, 1)], 1); q[0], q[-1] = p[0], p[-1]; return q


def pieces(p, keep, least):
    """the stretches of a line where keep is true, not shorter than least metres"""
    i = np.where(keep)[0]
    return [p[r] for r in np.split(i, np.where(np.diff(i) > 1)[0] + 1) if len(r) > 2 and length(p[r]) >= least] if len(i) else []


def find(osm, lines, origin, box=None):
    """osm = {'nodes', 'ways'}, lines = [(code, axis?, [lat lon points])] -> {'nodes', 'ways', 'split'}: the new roads; split = nodes to put in the existing roads, {way: [(after which node, new node)]}"""
    from matplotlib.path import Path
    LA, LO = origin; my, mx = 111150.0, 111320.0 * math.cos(math.radians(LA)); xy = lambda q: np.c_[(q[:, 1] - LO) * mx, (q[:, 0] - LA) * my]
    N = {str(k): v for k, v in osm['nodes'].items()}; road, homes, water = [], [], []
    for k, w in osm['ways'].items():
        t = w['tags']; n = [str(i) for i in w['nodes'] if str(i) in N]
        if len(n) < 2: continue
        if t.get('highway') in OURS and t.get('area') != 'yes': road.append((k, n, xy(np.array([N[i] for i in n]))))
        elif 'building' in t and len(n) > 3: homes.append(xy(np.array([N[i] for i in n])))
        elif t.get('railway') in ('rail', 'light_rail', 'narrow_gauge') or t.get('waterway') in ('river', 'canal') or t.get('natural') == 'water': water.append(dens(xy(np.array([N[i] for i in n])), 3.0))
    if not road: return {'nodes': {}, 'ways': {}, 'split': {}}
    A, B, who = [], [], []
    for r, (_, _, p) in enumerate(road): A.append(p[:-1]); B.append(p[1:]); who += [(r, i) for i in range(len(p) - 1)]
    RD = np.concatenate([dens(p) for _, _, p in road]); near = cKDTree(RD); HB = cKDTree([h.mean(0) for h in homes]) if homes else None; HR = [np.hypot(*(h - h.mean(0)).T).max() for h in homes]; big = max(HR, default=0); W = cKDTree(np.concatenate(water)) if water else None
    def free(p):          # not in a house, not over the rails or a river (no bridge is known there)
        ok = np.ones(len(p), bool)
        if HB is not None:
            for j in {j for q in HB.query_ball_point(p[::4], min(big, 80) + 8) for j in q}:
                if np.hypot(*(p - HB.data[j]).T).min() < HR[j] + 1: ok &= ~Path(homes[j]).contains_points(p, radius=0.0)
        if W is not None: ok &= W.query(p)[0] > 4
        return ok
    ready = [(KIND[c.lstrip('A').zfill(4)], dens(xy(q)), None) for c, ax, q in lines if ax and c.lstrip('A').zfill(4) in KIND]; E = [(KIND[c], dens(xy(q))) for c, ax, q in lines if not ax and c in KIND]; E = [e for e in E if len(e[1]) > 4]
    C = [(k, smooth(p), w or 3.0) for k, p, w in ready + (axes(E) if E else [])]; new = []; done = None
    for k, p, w in sorted(C, key=lambda q: (q[0] == 'drive', -length(q[1]))):          # the longest first: the same road seen from its other edge falls on it and goes
        keep = (near.query(p)[0] > 6.0) & free(p)
        if box is not None: keep &= (p[:, 0] > box[0]) & (p[:, 0] < box[1]) & (p[:, 1] > box[2]) & (p[:, 1] < box[3])
        if done is not None: keep &= done.query(p)[0] > 4.0
        for q in pieces(p, keep, 14.0 if k == 'drive' else 20.0):
            if np.percentile(near.query(q)[0], 85) < 15.0: continue          # beside a road all the way: the same road, a few metres off in the other map
            new.append([k, q, w])
        if new: done = cKDTree(np.concatenate([q for _, q, _ in new]))
    if not new: return {'nodes': {}, 'ways': {}, 'split': {}}
    # both ends look for a road to join: an old one (a node is put in it) or another new one
    S0, S1 = np.concatenate(A), np.concatenate(B); nodes, ways, split = {}, {}, {}; uid = 0; NP = np.concatenate([q for _, q, _ in new]); NO = np.concatenate([np.full(len(q), i) for i, (_, q, _) in enumerate(new)]); NI = np.concatenate([np.arange(len(q)) for _, q, _ in new]); NT = cKDTree(NP); MID = cKDTree((S0 + S1) / 2); half = np.linalg.norm(S1 - S0, axis=1) / 2; link = []
    def onto(p, reach):
        c = [j for j in MID.query_ball_point(p, reach + min(half.max(), 200)) if np.hypot(*(MID.data[j] - p)) < reach + half[j] + 1]
        if not c: return None
        c = np.array(c); d = S1[c] - S0[c]; t = np.clip(((p - S0[c]) * d).sum(1) / ((d * d).sum(1) + 1e-9), 0, 1); q = S0[c] + d * t[:, None]; e = np.hypot(*(q - p).T); i = e.argmin(); return (e[i], q[i], c[i], t[i]) if e[i] < reach else None
    for i, (k, q, w) in enumerate(new):
        for end in (0, -1):
            p = q[end]; back = q[min(4, len(q) - 1)] if end == 0 else q[-min(5, len(q))]; di = (p - back) / (np.linalg.norm(p - back) + 1e-9); best = None; o = onto(p, 16.0)
            if o is not None and (o[0] < 9 or (o[1] - p) @ di > 0.3 * o[0]) and free(dens(np.stack([p, o[1]]), 1.0)).all(): best = (o[0], 'old', o)
            for j in NT.query_ball_point(p, 14.0):
                if NO[j] != i:
                    e = np.hypot(*(NP[j] - p))
                    if (best is None or e < best[0] - 2) and (e < 6 or (NP[j] - p) @ di > 0.3 * e) and free(dens(np.stack([p, NP[j]]), 1.0)).all(): best = (e, 'new', (int(NO[j]), int(NI[j])))
            if best: link.append((i, end, best[1], best[2]))
    joined = {i for i, _, kind, _ in link if kind == 'old'}; more = True          # only what can be reached
    while more:
        n0 = len(joined)
        for i, _, kind, t in link:
            if kind == 'new' and (i in joined) != (t[0] in joined): joined |= {i, t[0]}
        more = len(joined) > n0
    pts = {i: {} for i in joined}          # index in the line -> node that must be there
    def node(p):
        nonlocal uid
        uid += 1; k = 'c%d' % uid; nodes[k] = [round(p[1] / my + LA, 8), round(p[0] / mx + LO, 8)]; return k
    ends = {}
    for i, end, kind, t in link:
        if i not in joined: continue
        if kind == 'old':
            r, s = who[t[2]]; wid, ids, p = road[r]
            if np.hypot(*(p[s] - t[1])) < 1.5: ends[i, end] = ids[s]
            elif np.hypot(*(p[s + 1] - t[1])) < 1.5: ends[i, end] = ids[s + 1]
            else: ends[i, end] = n = node(t[1]); split.setdefault(wid, []).append([s, float(t[3]), n])
        elif t[0] in joined: j, h = t; ends[i, end] = pts[j].setdefault(h, None) or pts[j].__setitem__(h, node(new[j][1][h])) or pts[j][h]
    for i in sorted(joined):
        k, q, w = new[i]; idx = sorted(set(range(0, len(q), 3)) | {len(q) - 1} | set(pts[i])); ids = [pts[i].get(h) or node(q[h]) for h in idx]
        if (i, 0) in ends: ids.insert(0, ends[i, 0])
        if (i, -1) in ends: ids.append(ends[i, -1])
        ids = [a for a, b in zip(ids, [None] + ids[:-1]) if a != b]
        tags = {'highway': 'track', 'surface': 'gravel'} if k == 'track' else {'highway': 'service', 'service': 'driveway'} if k == 'drive' else {'highway': 'service'}; tags.update(width='%.1f' % min(max(w - 0.2, 2.4), 4.5), source='CTR Veneto'); ways['c%d' % i] = {'nodes': ids, 'tags': tags}
    return {'nodes': nodes, 'ways': ways, 'split': split}


def merge(NODES, WAYS, x):
    """puts the new roads in the tables of build_track (whole numbers as names, like OSM)"""
    num = lambda k: 9 * 10 ** 15 + int(k[1:]) if isinstance(k, str) and k[0] == 'c' else int(k)
    NODES.update({num(k): v for k, v in x['nodes'].items()})
    for wid, L in x['split'].items():
        if wid not in WAYS: continue
        n = list(WAYS[wid]['nodes']); good = [i for i in n if i in NODES]
        if len(good) != len(n): n = good
        for s, t, k in sorted(L, reverse=True): n.insert(s + 1, num(k))
        WAYS[wid]['nodes'] = n
    for k, w in x['ways'].items(): WAYS[str(num(k))] = {'nodes': [num(i) for i in w['nodes']], 'tags': w['tags']}


def fetch(D, bb, cache, get, ua):
    """osm_access.json of a stage folder"""
    from pyproj import Transformer
    out = os.path.join(D, 'osm_access.json')
    if os.path.exists(out): print('small roads: cached'); return
    tr = Transformer.from_crs(3003, 4326, always_xy=True); lines = []; F = sheets(bb, cache, get, ua)
    for f in F:
        z = zipfile.ZipFile(f); M = {n.lower().split('/')[-1]: n for n in z.namelist()}; hasaxis = 'astevia.dbf' in M
        for l in ('astevia', 'viabilit'):
            if l + '.dbf' not in M or l + '.shp' not in M: continue
            for r, parts in zip(dbf(z.read(M[l + '.dbf'])), shp(z.read(M[l + '.shp']))):
                c = r.get('LIVCOD', ''); c = '0' + c[1:] if c[:1] == 'A' else c
                if c not in KIND or l == 'viabilit' and hasaxis and c != '0212': continue
                for p in parts:
                    lo, la = tr.transform(p[:, 0], p[:, 1])
                    if la.max() > bb[0] and la.min() < bb[1] and lo.max() > bb[2] and lo.min() < bb[3]: lines.append((c, l == 'astevia', np.c_[la, lo]))
    with open(os.path.join(D, 'osm_all.json'), encoding='utf8') as f: osm = json.load(f)
    p = os.path.join(D, 'osm_extra.json')
    if os.path.exists(p):
        with open(p, encoding='utf8') as f: e = json.load(f)
        osm['nodes'].update(e['nodes']); osm['ways'].update({k: w for k, w in e['ways'].items() if k not in osm['ways']})
    x = find(osm, lines, ((bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2))
    with open(out, 'w', encoding='utf8') as f: json.dump(x, f)
    km = {}
    LA = math.radians(bb[0]); ll = {**{str(k): v for k, v in osm['nodes'].items()}, **x['nodes']}
    for w in x['ways'].values(): q = np.array([ll[str(i)] for i in w['nodes']]) * [111150, 111320 * math.cos(LA)]; t = w['tags'].get('service') or w['tags']['highway']; km[t] = km.get(t, 0) + length(q) / 1000
    print('small roads from the regional map: %d sheets, %d roads (%s)' % (len(F), len(x['ways']), ', '.join('%s %.1f km' % q for q in km.items())))
