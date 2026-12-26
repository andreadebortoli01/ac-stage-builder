"""Cultivated fields and paved yards. Where they are: in Veneto the regional map at 1:5000 (Carta Tecnica Regionale, limits of the crops) and the land
cover of 2021 (Banca Dati della Copertura del Suolo), both Regione del Veneto, IODL 2.0; elsewhere the land use of OpenStreetMap.
fetch() writes land.json of a stage; Land is used by build_track.py: it cuts the ground along the parcels, paints it and puts the crops on it."""
import os, io, json, math, struct, zipfile, hashlib
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

WFS = 'https://idt2-geoserver.regione.veneto.it/geoserver/ows'
LINES = {'limite di coltura': 'edge', 'filare di vite': 'vines', 'filare di vite con alberi': 'vines', 'filare di alberi': 'trees'}
AREAS = {'serre stabili': 'greenhouse', 'area di parcheggio': 'parking', 'edificio industriale (pertinenza)': 'yard', 'delimitazione di vivaio': 'nursery'}
CELL = 0.0005          # degrees: the squares of the map where the land cover is known


# ---------------------------------------------------------------- data
def fetch(D, bb, cache, get, ua):
    """land.json: {'cover': [[code, [ring, ...]]], 'known': rows of 0 / 1 from the south-west corner of bb, 'areas': [[kind, ring]], 'lines': [[kind, points]]}, points as [lon, lat, lon, lat ...]"""
    import access
    from pyproj import Transformer
    from concurrent.futures import ThreadPoolExecutor
    out = os.path.join(D, 'land.json')
    if os.path.exists(out): print('fields and yards: cached'); return
    n, m = (max(1, math.ceil((bb[i + 1] - bb[i]) / 0.03)) for i in (0, 2)); seen = {}
    def piece(q):
        la = [bb[0] + (bb[1] - bb[0]) * (q[0] + k) / n for k in (0, 1)]; lo = [bb[2] + (bb[3] - bb[2]) * (q[1] + k) / m for k in (0, 1)]
        r = get(WFS, params=dict(service='WFS', version='2.0.0', request='GetFeature', outputFormat='application/json', srsName='EPSG:4326', typeNames='rv:c0506171_ccs2021', count=20000,
                propertyName='classid,clc_lv_all,geom', bbox='%.5f,%.5f,%.5f,%.5f,urn:ogc:def:crs:EPSG::4326' % (la[0], lo[0], la[1], lo[1])), headers=ua, timeout=240); r.raise_for_status(); return r.json()['features']
    with ThreadPoolExecutor(2) as ex:
        for F in ex.map(piece, [(i, j) for i in range(n) for j in range(m)]):
            for f in F: seen[f.get('id') or f['properties']['classid']] = f
    flat = lambda p: [round(float(v), 6) for c in p for v in c[:2]]; cover = []; H, W = math.ceil((bb[1] - bb[0]) / CELL), math.ceil((bb[3] - bb[2]) / CELL); im = Image.new('1', (W, H), 0); d = ImageDraw.Draw(im)
    for f in seen.values():
        c = str(f['properties']['clc_lv_all'])
        for rings in f['geometry']['coordinates'] if f.get('geometry') else ():
            d.polygon([((p[0] - bb[2]) / CELL, (p[1] - bb[0]) / CELL) for p in rings[0]], fill=1, outline=1)
            if c[0] == '2' or c.startswith(('121', '12260')): cover.append([c, [flat(r) for r in rings]])
    tr = Transformer.from_crs(3003, 4326, always_xy=True); areas, lines = [], []; F = access.sheets(bb, cache, get, ua)
    for f in F:
        z = zipfile.ZipFile(f); M = {n_.lower().split('/')[-1]: n_ for n_ in z.namelist()}
        for l in ('veget_a', 'vegetaz', 'viab_a', 'viabilit', 'fabbric'):
            if l + '.dbf' not in M or l + '.shp' not in M: continue
            for r, parts in zip(access.dbf(z.read(M[l + '.dbf'])), access.shp(z.read(M[l + '.shp']))):
                k = r.get('DESCRZ', ''); L = areas if k in AREAS else lines if k in LINES else None
                for p in parts if L is not None else ():
                    lo, la = tr.transform(p[:, 0], p[:, 1])
                    if len(p) > (2 if L is areas else 1) and la.max() > bb[0] and la.min() < bb[1] and lo.max() > bb[2] and lo.min() < bb[3]: L.append([AREAS.get(k) or LINES[k], flat(np.c_[lo, la])])
    x = json.dumps({'bb': list(bb), 'cover': cover, 'known': [''.join('01'[int(v)] for v in r) for r in np.asarray(im)], 'areas': areas, 'lines': lines})
    with open(out + '.tmp', 'w', encoding='utf8') as f: f.write(x)
    os.replace(out + '.tmp', out)
    print('fields and yards: %d pieces of the land cover, %d areas and %d lines of the regional map (%d sheets)' % (len(cover), len(areas), len(lines), len(F)))


# ---------------------------------------------------------------- what is there
VERGE_GAP = 1.8          # grass between a road and a crop
CROPS = ('maize', 'wheat', 'soy', 'stubble', 'plough', 'hay')          # painted on the ground: name of the crop -> material below
MAT = {'maize': 'crop_plough', 'wheat': 'crop_stubble', 'soy': 'crop_rows', 'stubble': 'crop_stubble', 'plough': 'crop_plough', 'hay': 'crop_hay', 'concrete': 'yard_concrete', 'asphalt': 'yard_asphalt'}
TILE = {'crop_plough': 6.0, 'crop_stubble': 6.0, 'crop_rows': 6.0, 'crop_hay': 15.0, 'yard_concrete': 16.0, 'yard_asphalt': 16.0, 'maize_top': 6.0, 'wheat_top': 6.0}
HIGH = {'maize': (2.6, 2.02), 'wheat': (0.95, 0.70), 'soy': (0.72, 0.0)}          # height of the picture of a row, and of the surface that closes the crop above


def chance(la, lo, salt=''):
    """0..1, always the same for the same place"""
    return int(hashlib.md5(('%.4f %.4f %s' % (la, lo, salt)).encode()).hexdigest()[:8], 16) / 2 ** 32


def simplify(p, tol):
    """Douglas-Peucker on a closed line (first point = last)"""
    keep = np.zeros(len(p), bool); far = int(np.argmax(np.linalg.norm(p - p[0], axis=1))); keep[[0, far, -1]] = True; todo = [(0, far), (far, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2: continue
        d = p[b] - p[a]; q = p[a + 1:b] - p[a]; L = np.hypot(*d); e = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / L if L > 1e-6 else np.hypot(*q.T); i = int(e.argmax())
        if e[i] > tol: i += a + 1; keep[i] = True; todo += [(a, i), (i, b)]
    return p[keep]


def outlines(mask, geo, tol, soft=0.8):
    """closed outlines (x, z) of a mask, holes too; geo = x0, z0, cell"""
    import contourpy
    from scipy.ndimage import gaussian_filter
    f = gaussian_filter(np.pad(mask, 2).astype(np.float32), soft); h, w = f.shape; x0, z0, c = geo; g = contourpy.contour_generator(x0 + (np.arange(w) - 1.5) * c, z0 + (np.arange(h) - 1.5) * c, f); out = []
    for l in g.lines(0.5):
        l = np.asarray(l)
        if len(l) > 5 and np.allclose(l[0], l[-1]):
            l = simplify(l, tol)
            if len(l) > 3: out.append(l)
    return out


def even(rings, Q):
    """inside the outlines, holes left out"""
    from matplotlib.path import Path
    m = np.zeros(len(Q), bool)
    for r in rings: m ^= Path(r).contains_points(Q)
    return m


class Land:
    def __init__(self, M):
        self.M = M; self.fields = []; self.yards = []; self.parcels = []; self.glass = []; self.edges = []; self.rowlines = []; self.lid = {}; self.vines = []; self.x = None; p = os.path.join(M.DATA, 'land.json')
        self.res = 1.5 if M.LIGHT else 1.0; self.reach = 260.0 if M.LIGHT else 400.0; xz = lambda a: np.c_[M.to_xz(np.array(a[1::2]), np.array(a[::2]))]; ways = []
        if os.path.exists(p) and M.CFG.get('fields', True):
            with open(p, encoding='utf8') as f: self.x = json.load(f)
            self.grid = np.array([[c == '1' for c in r] for r in self.x['known']])
            for c, R in self.x['cover']:
                k = 'yard' if c.startswith('1211') else 'parking' if c == '12260' else {'22100': 'vines', '22200': 'orchard', '22300': 'olives', '24200': 'mixed'}.get(c) or {'21': 'arable', '23': 'meadow'}.get(c[:2])
                if k: self.fields.append((k, [xz(r) for r in R]))
            for k, a in self.x['areas']: self.fields.append((k, [xz(a)]))
            for k, a in self.x['lines']: (self.edges if k == 'edge' else self.rowlines if k == 'vines' else []).append(xz(a))
        OSM = {'farmland': 'arable', 'meadow': 'meadow', 'orchard': 'orchard', 'allotments': 'mixed', 'vineyard': 'vines', 'industrial': 'yard', 'farmyard': 'yard'}
        for w in M.WAYS.values():
            t = w['tags']; k = OSM.get(t.get('landuse')) or ('yard' if t.get('amenity') == 'fuel' else None); n = [i for i in w['nodes'] if i in M.NODES]
            if k is None or len(n) < 4 or n[0] != n[-1] or k != 'vines' and not M.CFG.get('fields', True): continue
            q = np.array([M.node_xz(i) for i in n]); c = q[:-1].mean(0)
            if k == 'yard' or not self.known(c[None])[0]: self.fields.append(('olives' if k == 'orchard' and 'oliv' in t.get('trees', '') + t.get('crop', '') else k, [q]))

    def known(self, Q):
        """is the land cover of the region known there? (it is newer than the fields of OpenStreetMap)"""
        if self.x is None: return np.zeros(len(Q), bool)
        la, lo = self.M.xz_to_latlon(Q[:, 0], Q[:, 1]); b = self.x['bb']; i, j = np.floor((la - b[0]) / CELL).astype(int), np.floor((lo - b[2]) / CELL).astype(int); ok = (i >= 0) & (j >= 0) & (i < self.grid.shape[0]) & (j < self.grid.shape[1]); r = np.zeros(len(Q), bool); r[ok] = self.grid[i[ok], j[ok]]; return r

    def off(self, Q, reach=14.0):
        """metres from the edge of the nearest road (the course: from its verge), not worked out beyond `reach`"""
        M = self.M; Q = np.asarray(Q, float).reshape(-1, 2); out = np.full(len(Q), reach); c, kd = M.side_rows_tree()
        for a in range(0, len(Q), 200000):
            q = Q[a:a + 200000]; d, i = M.road_dist(q[:, 0], q[:, 1]); o = np.where(M.COVERED[i], reach, d - M.HW[i] - M.VERGE)
            if kd is not None:
                j = np.where(np.isfinite(kd.query(q, distance_upper_bound=reach + 6)[0]))[0]
                if len(j): o[j] = np.minimum(o[j], M.side_out(q[j]))
            for rb in M.ROUNDABOUTS: o = np.minimum(o, np.hypot(q[:, 0] - rb['c'][0], q[:, 1] - rb['c'][1]) - rb['r'] - 10)
            if M.RAILS: o = np.minimum(o, M.rail_out(q) - 2.5)
            out[a:a + 200000] = np.minimum(o, reach)
        return out

    def near(self, Q):
        return self.M.near_dist(Q[:, 0], Q[:, 1])

    def window(self, R, res, pad=0):
        """raster of an area (outer ring, holes) inside the part of the map that is built: mask, (x0, z0, cell)"""
        P = np.concatenate(R[:1]); b = self.box; lo = np.maximum(P.min(0) - pad, b[:2]); hi = np.minimum(P.max(0) + pad, b[2:])
        if (hi - lo < 3).any(): return None
        x0, z0 = np.floor(lo); w, h = (np.ceil((hi - [x0, z0]) / res).astype(int) + 1); im = Image.new('L', (int(w), int(h)), 0); d = ImageDraw.Draw(im); at = lambda q: [((x - x0) / res - 0.5, (z - z0) / res - 0.5) for x, z in q]
        for k, r in enumerate(R): d.polygon(at(r), fill=int(k == 0))
        return im, d, at, (x0, z0, res)

    @staticmethod
    def cells(m, geo): j, i = np.where(m); return j, i, np.c_[geo[0] + (i + .5) * geo[2], geo[1] + (j + .5) * geo[2]]

    # ------------------------------------------------------------ yards (planned before the ground: they give it its level)
    def plan_yards(self):
        """concrete and asphalt: land of the factories near their buildings, aprons of the sheds beside a road, forecourts of the garages, car parks; each with its way in"""
        from scipy.ndimage import label, distance_transform_edt, binary_opening, find_objects
        M = self.M; a, b, c, d = M.scene_bbox(620); ex0, ex1, ez0, ez1 = M.tin_extent(); self.box = np.array([max(a, ex0 + 30), max(c, ez0 + 30), min(b, ex1 - 30), min(d, ez1 - 30)])
        self.bm = M.building_mask(); x0, z0 = self.box[:2]; W, H = (np.ceil(self.box[2:] - self.box[:2]).astype(int) + 1); im = Image.new('L', (int(W), int(H)), 0); dr = ImageDraw.Draw(im); at = lambda q: [(x - x0 - .5, z - z0 - .5) for x, z in q]
        if not M.CFG.get('yards', True): self.ymap = np.zeros((H, W), np.uint8); return
        B, U = M.building_uses(); bi = Image.new('L', im.size, 0); bd = ImageDraw.Draw(bi); aprons = []; site = np.zeros((H, W), bool)
        for k, (t, p) in B.items(): bd.polygon(at(p), fill=1)
        houses = np.asarray(bi) > 0; built = distance_transform_edt(~houses).astype(np.float32); area = lambda p: abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(np.roll(p[:, 0], -1), p[:, 1])) / 2
        for k, R in self.fields:
            if k in ('yard', 'parking') and len(R[0]) > 3: dr.polygon(at(R[0]), fill=2 if k == 'parking' else 1)
        S = np.asarray(im).copy(); lot = distance_transform_edt(S > 0); S[(S == 1) & ((built > 28) | (lot < 1.3) & (built > 3.5))] = 0; j, i, Q = self.cells(S > 0, (x0, z0, 1.0))          # not the far corners of the land, and a strip of grass along its limit
        if M.CANOPY is not None and len(Q): m = (M.canopy_at(Q[:, 0], Q[:, 1]) > 4) & (built[j, i] > 2); S[j[m], i[m]] = 0
        S[~binary_opening(S > 0, iterations=2) & ~houses] = 0; im = Image.fromarray(S); dr = ImageDraw.Draw(im); near = lambda q: M.near_dist(q[:, 0], q[:, 1]); n = [0, 0]
        for k, (t, p) in B.items():
            f = U[k][0]; g = np.concatenate([u + (v - u) * np.linspace(0, 1, max(2, int(np.linalg.norm(v - u) / 1.0)), endpoint=False)[:, None] for u, v in zip(p, np.roll(p, -1, 0))])
            if f not in ('ware', 'farm', 'box') or near(p.mean(0)[None])[0] > 60 or not ((p > self.box[:2] + 20) & (p < self.box[2:] - 20)).all(): continue
            o = self.off(g, 30.0); i = int(o.argmin()); A = area(p)
            if f == 'box':          # garage: a strip as wide as its door, from its wall to the road
                if not 1.0 < o[i] < 13 or A < 9: continue
                c, e, nv, ha, hb, _ = M.min_rect(p); s = max(((c + v * h, v, w) for v, h, w in ((e, ha, hb), (-e, ha, hb), (nv, hb, ha), (-nv, hb, ha))), key=lambda q: -self.off((q[0] + q[1])[None], 30.0)[0]); L = self.off(s[0][None], 30.0)[0]
                if L > 14 or self.off((s[0] + s[1] * (L + 0.8))[None])[0] > 1.5: continue
                w = min(s[2], 3.2); v = np.array([-s[1][1], s[1][0]]); aprons.append((p, 3)); dr.polygon(at([s[0] - s[1] - v * w, s[0] - s[1] + v * w, s[0] + s[1] * (L + 1) + v * (w + .5), s[0] + s[1] * (L + 1) - v * (w + .5)]), fill=3); n[1] += 1
            elif A > 60 and 0.5 < o[i] < 24 and S[tuple(np.clip((p.mean(0) - [x0, z0]).astype(int), 0, [W - 1, H - 1])[::-1])] == 0:
                c, e, nv, ha, hb, _ = M.min_rect(p); w = 5.0 if A > 250 else 3.0; dr.polygon(at([c + e * (ha + w) * a_ + nv * (hb + w) * b_ for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))]), fill=1); n[0] += 1
        S = np.asarray(im).copy(); L, m = label(S > 0); obj = find_objects(L); im = Image.fromarray(S); dr = ImageDraw.Draw(im); sides = M._side_rows(); ax = [np.c_[M.CX, M.CZ]] + ([sides['q']] if sides is not None else []); axis = cKDTree(np.concatenate(ax)); alone = []
        for k, o in enumerate(obj):          # ways in: where the yard comes nearest to a road, and again every 35 m along it
            j, i = np.where(L[o] == k + 1); j, i = j + o[0].start, i + o[1].start; Q = np.c_[x0 + i + .5, z0 + j + .5]; v = S[j[0], i[0]]
            if v == 3: continue
            z = np.where(axis.query(Q, distance_upper_bound=26)[0] < 26)[0]; g = self.off(Q[z], 24.0) if len(z) else np.zeros(0); had = []
            for q in np.argsort(g):
                if g[q] > (18 if not had else 7) or len(had) > 5: break
                p = Q[z[q]]
                if any(np.hypot(*(p - h)) < 35 for h in had): continue
                had.append(p)
                if g[q] > 0.4: r = axis.data[axis.query(p)[1]]; u = (r - p) / (np.linalg.norm(r - p) + 1e-9); t_ = np.array([-u[1], u[0]]) * 4.0; e = p + u * (g[q] + 1.0); dr.polygon(at([p - u * 2 - t_, p - u * 2 + t_, e + t_ * 1.25, e - t_ * 1.25]), fill=int(v))
            if not had and len(j) < 1500: alone.append(k + 1)
        S = np.asarray(im).copy(); S[np.isin(L, alone)] = 0; j, i, Q = self.cells(S > 0, (x0, z0, 1.0)); o = self.off(Q, 3.0); m = o < -1.4; S[j[m], i[m]] = 0
        if len(M.PADS): m = M.in_pads(Q[:, 0], Q[:, 1], buf=1.0); S[j[m], i[m]] = 0
        L, m = label(S > 0); self.ymap = np.zeros((H, W), np.uint8); tot = 0
        for k, o in enumerate(find_objects(L)):
            cell = L[o] == k + 1
            if cell.sum() < 12: continue
            j, i, Q = self.cells(cell, (x0 + o[1].start, z0 + o[0].start, 1.0)); h = M.dem_h(Q[:, 0], Q[:, 1]); v = int(np.bincount(S[o][cell]).argmax()); A = np.c_[Q - Q.mean(0), np.ones(len(Q))]; f = np.linalg.lstsq(A, h, rcond=None)[0]
            if math.hypot(f[0], f[1]) > (0.16 if v == 3 else 0.11) or near(Q[::7]).min() > 60: continue          # a slope: nobody paves it
            R = outlines(cell, (x0 + o[1].start, z0 + o[0].start, 1.0), 0.5, 0.9)
            if not R: continue
            la, lo = M.xz_to_latlon(*Q.mean(0)); u = chance(la, lo, 'yard'); kind = 'asphalt' if v == 2 or v == 1 and u < (0.55 if len(j) > 1500 else 0.25) else 'concrete'; self.ymap[o][cell] = 1; tot += len(j)
            _, e, nv, *_ = M.min_rect(max(R, key=len)); self.yards.append(dict(kind=kind, rings=R, e=e, n=nv, c=Q.mean(0).round(1), plane=f, m=Q.mean(0)))
        print('yards: %d (%d m2), %d aprons of sheds and farms, %d forecourts of garages' % (len(self.yards), tot, *n))

    def in_yard(self, Q, grow=0):
        i, j = np.floor(Q[:, 0] - self.box[0]).astype(int), np.floor(Q[:, 1] - self.box[1]).astype(int); H, W = self.ymap.shape; ok = (i >= 0) & (j >= 0) & (i < W) & (j < H); r = np.zeros(len(Q), bool)
        for a in range(-grow, grow + 1):
            for b in range(-grow, grow + 1): r[ok] |= self.ymap[np.clip(j[ok] + a, 0, H - 1), np.clip(i[ok] + b, 0, W - 1)] > 0
        return r

    def points(self):
        """points of the ground along the yards, so that it follows them"""
        for y in self.yards:
            for r in y['rings']:
                q = np.concatenate([a + (b - a) * np.linspace(0, 1, max(1, round(np.linalg.norm(b - a) / 4.0)), endpoint=False)[:, None] for a, b in zip(r[:-1], r[1:])]); q = q[self.off(q) > 0.6]
                if len(q): yield q

    def flat(self, P, Hh, K):
        """level of the yards: at a road the height of its edge, over eight metres the plane that fits the ground best"""
        M = self.M; m = np.where((P > self.box[:2]).all(1) & (P < self.box[2:]).all(1))[0]; m = m[self.in_yard(P[m], 1)]; m = m[(K[m] != 1) & (K[m] != 6)]
        if not len(m): return Hh
        Q = P[m]; own = cKDTree(np.concatenate([np.concatenate(y['rings']) for y in self.yards])); who = np.concatenate([np.full(sum(len(r) for r in y['rings']), k) for k, y in enumerate(self.yards)])[own.query(Q)[1]]; F = np.array([y['plane'] for y in self.yards])[who]; C = np.array([y['m'] for y in self.yards])[who]
        plane = F[:, 0] * (Q[:, 0] - C[:, 0]) + F[:, 1] * (Q[:, 1] - C[:, 1]) + F[:, 2]; h = Hh[m].copy(); plane = np.clip(plane, h - 1.5, h + 1.5); d, i = M.road_dist(Q[:, 0], Q[:, 1]); e = np.where(M.COVERED[i], 99.0, d - M.HW[i] - M.VERGE); y = M.H[i] + M.road_y(M.HW[i], M.HW[i]) - 0.10; c, kd = M.side_rows_tree()
        if c is not None:
            fin, j, al, es, ys = M._side_eval(c, kd, Q); b = np.argmin(es + 0.05 * np.abs(al), 1); r = np.arange(len(Q)); s = es[r, b] < e; y = np.where(s, ys[r, b] - 0.05, y); e = np.where(s, es[r, b], e)
        if any(r.get('pkg') is not None for r in M.ROUNDABOUTS): sp = M.pkg_sdf(Q[:, 0], Q[:, 1]); q = sp < e; y[q] = M.pkg_h(Q[q, 0], Q[q, 1]) - 0.08; e[q] = np.maximum(sp[q], 0)
        t = np.clip((e - 0.5) / 8.0, 0, 1); t = t * t * (3 - 2 * t); Hh = Hh.copy(); Hh[m] = np.where(e < 8.5, y, plane) * (1 - t) + plane * t; return Hh

    # ------------------------------------------------------------ parcels
    def plan(self, LU):
        """one crop for every real parcel: the areas of the map cut by the limits of the crops, the roads, the houses and the woods"""
        from scipy.ndimage import label, binary_opening, find_objects
        M = self.M; arr, (lx, lz, lr) = LU; bm, bx, bz = self.bm; ek = cKDTree(np.array([e.mean(0) for e in self.edges])) if self.edges else None; er = max((np.linalg.norm(e - e.mean(0), axis=1).max() for e in self.edges), default=0); J = [M.node_xz(k) for k, v in M.G.items() if len(v) > 2]; J = cKDTree(np.array(J)) if J else None; stat = {}
        def ground(Q, v): arr[np.clip(((Q[:, 1] - lz) / lr).astype(int), 0, arr.shape[0] - 1), np.clip(((Q[:, 0] - lx) / lr).astype(int), 0, arr.shape[1] - 1)] = v
        if self.x is not None: j, i = np.where((arr == 2) | (arr == 5)); m = self.known(np.c_[lx + (i + .5) * lr, lz + (j + .5) * lr]); arr[j[m], i[m]] = 3
        if self.ymap.any(): ground(self.cells(self.ymap > 0, (*self.box[:2], 1.0))[2], 6)
        for kind, R in self.fields:
            if kind in ('yard', 'parking', 'nursery'): continue
            if kind == 'greenhouse': self.glass.append(R[0]); continue
            w = self.window(R, self.res)
            if w is None: continue
            im, d, at, geo = w; lo, hi = R[0].min(0), R[0].max(0); c = (lo + hi) / 2
            for k in ek.query_ball_point(c, np.linalg.norm(hi - lo) / 2 + min(er, 400)) if ek is not None else (): d.line(at(self.edges[k]), fill=0, width=1)
            A = np.array(im) > 0; j, i, Q = self.cells(A, geo)
            if not len(Q): continue
            ok = self.near(Q) < (600 if kind == 'vines' else self.reach); ok &= M.lu_at(LU, Q[:, 0], Q[:, 1]) != 1; ok &= ~self.in_yard(Q, 1)
            u, v = (Q[:, 0] - bx).astype(int), (Q[:, 1] - bz).astype(int)
            for a in (-3, 0, 3):
                for b in (-3, 0, 3): ok &= bm[np.clip(v + a, 0, bm.shape[0] - 1), np.clip(u + b, 0, bm.shape[1] - 1)] == 0
            q = np.where(ok)[0]; o = self.off(Q[q], 4.0); ok[q[o < VERGE_GAP]] = False; A[j[~ok], i[~ok]] = False; A = binary_opening(A, iterations=2); L, n = label(A)
            for k, s in enumerate(find_objects(L)):
                cell = L[s] == k + 1; ar = cell.sum() * self.res ** 2
                if ar < (180 if kind in ('vines', 'orchard', 'olives', 'mixed') else 320): continue
                g = (geo[0] + s[1].start * self.res, geo[1] + s[0].start * self.res, self.res); _, _, Q = self.cells(cell, g); c = Q.mean(0); la, lo = M.xz_to_latlon(*c); u = chance(la, lo); h = M.dem_h(Q[::5, 0], Q[::5, 1]); f = np.linalg.lstsq(np.c_[Q[::5] - c, np.ones(len(h))], h, rcond=None)[0]; steep = math.hypot(f[0], f[1])
                crop = kind if kind in ('vines', 'orchard', 'olives') else 'hay' if kind == 'meadow' else self.crop(u, ar, steep, f[2], kind)
                if crop == 'maize' and J is not None:          # who comes out of a side road must see
                    near = J.query(Q, distance_upper_bound=17.0)[0] < 17
                    if near.any(): jj, ii = np.where(cell); cell = cell.copy(); cell[jj[near], ii[near]] = False; l_, n_ = label(cell); cell = l_ == 1 + np.argmax(np.bincount(l_.ravel())[1:]) if n_ else cell
                if cell.sum() < 60: continue
                ring = outlines(cell, g, 0.45 if self.res < 1.2 else 0.7)
                if not ring: continue
                out = max(ring, key=lambda r: np.ptp(r[:, 0]) * np.ptp(r[:, 1])); _, e, nv, a_, b_, _ = M.min_rect(out)
                if crop in ('vines', 'orchard') and steep > 0.07: e = np.array([-f[1], f[0]]) / steep; nv = np.array([-e[1], e[0]])          # on a slope the rows follow its level
                self.parcels.append(dict(crop=crop, rings=ring, cell=cell, geo=g, e=e, n=nv, c=c, area=ar, u=u, dist=float(self.near(Q[::9]).min()), kind=kind)); ground(Q, {'vines': 2, 'orchard': 5, 'olives': 5}.get(crop, 3)); z = stat.setdefault(crop, [0, 0]); z[0] += 1; z[1] += ar / 1e4
        print('fields: ' + (', '.join('%d %s (%.1f ha)' % (v[0], k, v[1]) for k, v in sorted(stat.items())) or 'none'))

    @staticmethod
    def crop(u, area, steep, alt, kind):
        if steep > 0.16 or alt > 1300: return 'hay'
        if area < 900 or kind == 'mixed' and area < 2500: return 'soy' if u < 0.55 else 'plough' if u < 0.70 else 'hay'
        T = (('maize', .34), ('soy', .56), ('stubble', .72), ('wheat', .82), ('plough', .91), ('hay', 1.01)) if alt < 750 else (('hay', .70), ('soy', .85), ('plough', 1.01)); return next(k for k, v in T if u < v)

    @staticmethod
    def inside(p, Q):
        x0, z0, r = p['geo']; i, j = np.floor((Q[:, 0] - x0) / r).astype(int), np.floor((Q[:, 1] - z0) / r).astype(int); h, w = p['cell'].shape; ok = (i >= 0) & (j >= 0) & (i < w) & (j < h); o = np.zeros(len(Q), bool); o[ok] = p['cell'][j[ok], i[ok]]; return o

    def vineyards(self):
        """outline and test of what is inside of every vineyard for build_vines: the parcels, that already leave out roads and houses"""
        for p in self.parcels:
            if p['crop'] == 'vines': yield max(p['rings'], key=len), (lambda Q, p=p: self.inside(p, Q))

    # ------------------------------------------------------------ the ground cut along the outlines and painted
    def cut(self, A, tri):
        """triangles of the ground cut exactly along the outlines (A: vertex data, x and z in the columns 0 and 2). Returns A, triangles, owner of each (-1 = nobody, else index in self.owners)"""
        from rays import Rays
        self.owners = O = [p for p in self.parcels if p['crop'] in CROPS] + self.yards; own = np.full(len(tri), -1)
        if not O: return A, tri, own
        a = np.concatenate([r[:-1] for p in O for r in p['rings']]); b = np.concatenate([r[1:] for p in O for r in p['rings']]); T = A[:, [0, 1, 2]][tri]; mid = T[:, :, [0, 2]].mean(1); size = np.linalg.norm(T[:, :, [0, 2]] - mid[:, None], axis=2).max(1); n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / 0.35).astype(int), 1); s = np.repeat(np.arange(len(a)), n)
        f = (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[s]; Q = a[s] + (b - a)[s] * f[:, None]; key = np.floor(Q / 700).astype(int); key = key[:, 0] * 10007 + key[:, 1]; pairs = []
        for k in np.unique(key):          # which outline crosses which triangle
            m = np.where(key == k)[0]; lo, hi = Q[m].min(0), Q[m].max(0); t = np.where((mid[:, 0] + size > lo[0]) & (mid[:, 0] - size < hi[0]) & (mid[:, 1] + size > lo[1]) & (mid[:, 1] - size < hi[1]))[0]
            if len(t): r, h, _ = Rays(T[t].astype(float), np.zeros(len(t), int)).hits(Q[m, 0], Q[m, 1]); pairs.append(np.unique(np.c_[t[h], s[m[r]]], axis=0))
        X = np.unique(np.concatenate(pairs), axis=0) if pairs else np.zeros((0, 2), int); par = None

        def crosses(t, s):          # does the segment pass inside the triangle?
            p = A[tri[t]][:, :, [0, 2]]; u, d = a[s], b[s] - a[s]; lo, hi = np.zeros(len(t)), np.ones(len(t)); g = p.mean(1)
            for k in range(3):
                q, e = p[:, k], p[:, (k + 1) % 3] - p[:, k]; nn = np.c_[-e[:, 1], e[:, 0]]; nn *= np.sign(((g - q) * nn).sum(1))[:, None]; v0, v1 = ((u - q) * nn).sum(1), (d * nn).sum(1); par_ = np.abs(v1) < 1e-12; z = -v0 / np.where(par_, 1, v1); lo = np.where(~par_ & (v1 > 0), np.maximum(lo, z), lo); hi = np.where(~par_ & (v1 < 0), np.minimum(hi, z), hi); hi = np.where(par_ & (v0 < 0), -1, hi)
            return (hi - lo) * np.linalg.norm(d, axis=1) > 0.02
        while len(X):
            t, k = np.unique(X[:, 0], return_index=True); sg = X[k, 1]; rest = np.delete(X, k, 0); p = A[tri[t]][:, :, [0, 2]]; dr = b[sg] - a[sg]; dr = dr / (np.linalg.norm(dr, axis=1, keepdims=True) + 1e-12); D = (p[:, :, 0] - a[sg, 0:1]) * -dr[:, 1:] + (p[:, :, 1] - a[sg, 1:]) * dr[:, :1]; D = np.where(np.abs(D) < 0.02, 0, D); pos, neg = (D > 0).sum(1), (D < 0).sum(1); m = (pos > 0) & (neg > 0); t, sg, D, pos, neg = t[m], sg[m], D[m], pos[m], neg[m]
            if len(t):
                r = np.arange(len(t)); two = (pos == 1) & (neg == 1); apex = np.where(two, np.argmax(D == 0, 1), np.where(pos == 1, np.argmax(D > 0, 1), np.argmax(D < 0, 1))); v = np.stack([tri[t][r, (apex + q) % 3] for q in range(3)], 1); w = np.stack([D[r, (apex + q) % 3] for q in range(3)], 1)          # corner alone on its side (or on the line), then the other two
                E = np.concatenate([np.c_[v[two, 1], v[two, 2]], np.c_[v[~two, 0], v[~two, 1]], np.c_[v[~two, 0], v[~two, 2]]]); W = np.concatenate([w[two][:, [1, 2]], w[~two][:, [0, 1]], w[~two][:, [0, 2]]]); f = E[:, 0] > E[:, 1]; E[f], W[f] = E[f][:, ::-1], W[f][:, ::-1]; uq, first, inv = np.unique(np.c_[E, np.concatenate([sg[two], sg[~two], sg[~two]])], axis=0, return_index=True, return_inverse=True); inv = inv.reshape(-1)
                f = (W[first, 0] / (W[first, 0] - W[first, 1]))[:, None]; new = A[uq[:, 0]] * (1 - f) + A[uq[:, 1]] * f; ix = len(A) + inv; A = np.r_[A, new]; n2, n1 = int(two.sum()), int((~two).sum()); m2, ab, ac = ix[:n2], ix[n2:n2 + n1], ix[n2 + n1:]; v2, v1 = v[two], v[~two]
                kids = np.concatenate([np.c_[v2[:, 0], m2, v2[:, 2]], np.c_[v1[:, 0], ab, ac], np.c_[ab, v1[:, 1], v1[:, 2]], np.c_[ab, v1[:, 2], ac]]); dad = np.concatenate([t[two], t[~two], t[~two], t[~two]]); num = np.arange(len(tri), len(tri) + len(kids)); tri = np.r_[tri, kids]; tri[t[two]] = np.c_[v2[:, 0], v2[:, 1], m2]; gone = t[~two]
                o = np.r_[dad, t[two]]; c_ = np.r_[num, t[two]]; od = np.argsort(o, kind='stable'); o, c_ = o[od], c_[od]; lo, hi = np.searchsorted(o, rest[:, 0], 'left'), np.searchsorted(o, rest[:, 0], 'right'); un = lo == hi; rep = np.repeat(np.arange(len(rest)), hi - lo); at = np.repeat(lo, hi - lo) + np.arange((hi - lo).sum()) - np.repeat(np.cumsum(hi - lo) - (hi - lo), hi - lo); nx = np.c_[c_[at], rest[rep, 1]]
                nx = nx[crosses(nx[:, 0], nx[:, 1])] if len(nx) else nx; rest = np.r_[rest[un], nx]; tri[gone] = 0
            X = rest
        tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]; g = A[tri][:, :, [0, 2]].mean(1); own = np.full(len(tri), -1); od = np.argsort(g[:, 0]); gx = g[od, 0]
        for k, p in enumerate(O):
            lo = np.min([r.min(0) for r in p['rings']], 0); hi = np.max([r.max(0) for r in p['rings']], 0); m = od[np.searchsorted(gx, lo[0]):np.searchsorted(gx, hi[0])]; m = m[(g[m, 1] > lo[1]) & (g[m, 1] < hi[1])]; own[m[even(p['rings'], g[m])]] = k
        return A, tri, own

    def paint(self, A, tri, own):
        """meshes of the parcels and of the yards; the surface that closes maize and wheat above is the same ground, higher"""
        M = self.M; S = {}
        for k in np.unique(own[own >= 0]):
            p = self.owners[k]; t = tri[own == k]; used, inv = np.unique(t.reshape(-1), return_inverse=True); P = A[used, :3]; N = A[used, 3:6] / np.maximum(np.linalg.norm(A[used, 3:6], axis=1, keepdims=True), 1e-9); q = P[:, [0, 2]] - p['c']; uv = np.c_[q @ p['n'], q @ p['e']]; kind = p.get('crop') or p['kind']; I = M.orient_up(P, inv.reshape(-1)); c = tuple(np.floor(p['c'] / 700).astype(int)); put = lambda n, m, h: S.setdefault((n, m, c), M.MB()).add(P + [0, h, 0], N, uv / TILE[m], I)
            put('1GRASS_T_' + kind.upper() if 'crop' in p else '1PAVE_YARD', MAT[kind], 0.0)
            if kind in ('maize', 'wheat'): put('CROPTOP', kind + '_top', HIGH[kind][1])
        n = {}
        for k, ((name, m, _), mb) in enumerate(sorted(S.items(), key=lambda e: e[0][:2] + e[0][2])): M.put_mesh('%s_%03d' % (name, k), mb, m, cast_shadows=False, **({'lod_out': 1500.0} if name == 'CROPTOP' else {})); n[m] = n.get(m, 0) + sum(len(i) for i in mb.i) // 3
        print('fields and yards on the ground: %s triangles in %d meshes' % (', '.join('%s %d' % e for e in n.items()), len(S)))
        # the verge of the course in front of a yard is paved too
        if not self.yards: return
        Y = M.MB()
        for nd in M.NODES_OUT:
            if not nd.name.startswith('1GRASS_VERGE_'): continue
            P = nd.mesh.pos; T = nd.mesh.idx.reshape(-1, 3); g = P[T][:, :, [0, 2]].mean(1); d, i = M.road_dist(g[:, 0], g[:, 1]); out = np.c_[M.CX, M.CZ][i] + (g - np.c_[M.CX, M.CZ][i]) * ((M.HW[i] + M.VERGE + 0.7) / np.maximum(d, 0.3))[:, None]; m = self.in_yard(out)
            if m.any() and not m.all(): used, inv = np.unique(T[m], return_inverse=True); Y.add(P[used], nd.mesh.nrm[used], P[used][:, [0, 2]] / 16.0, inv.reshape(-1)); nd.mesh.idx = T[~m].reshape(-1).astype(nd.mesh.idx.dtype)
        if Y.nv: M.put_mesh('1PAVE_YARD_VERGE', Y, 'yard_asphalt', cast_shadows=False); print('verges paved in front of the yards: %d triangles' % (sum(len(i) for i in Y.i) // 3))

    # ------------------------------------------------------------ what grows
    def rows(self, p, step, along, reach, inset=0.0, near=0.0):
        """lines along the parcel, `step` metres apart, a point every `along` metres: the stretches inside it and between `near` and `reach` metres from a road. The rows stay where they are whatever the step (multiples of the same grid)"""
        q = np.concatenate(p['rings']) - p['c']; u, v = q @ p['e'], q @ p['n']; U = np.arange(u.min(), u.max() + along, along); V = np.arange(math.ceil((v.min() + inset) / step), math.floor((v.max() - inset) / step) + 1) * step
        if p['dist'] > reach or not len(V) or len(U) < 2: return
        G = p['c'] + U[None, :, None] * p['e'] + V[:, None, None] * p['n']; Q = G.reshape(-1, 2); ok = self.inside(p, Q); i = np.where(ok)[0]
        if len(i): d = self.near(Q[i]); ok[i] = (d < reach) & (d >= near)
        ok = ok.reshape(G.shape[:2])
        for g, o in zip(G, ok):
            e = np.where(np.diff(np.r_[0, o, 0]) != 0)[0]
            for a, b in zip(e[::2], e[1::2]):
                if b - a > 1: yield g[a:b]

    def strip(self, name, kind, q, h0, h1, lod, v0=0.0, v1=1.0, flip=0.0, lean=0.0, shift=None):
        """upright picture of a row along the points q, from h0 to h1 metres over the ground; v0, v1: part of the picture's height (0 = foot); seen from both sides"""
        a, b, W, H = self.TEX[kind]; n = len(q); y = self.M.terrain_h(q[:, 0], q[:, 1]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; u = s / W + (self.r.random() if shift is None else shift); t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; o = np.c_[t[:, 1], -t[:, 0]]
        at = lambda v: (b - 2 - v * (b - a - 4)) / 2048.0; P = np.r_[np.c_[q[:, 0], y + h0, q[:, 1]], np.c_[q[:, 0] + o[:, 0] * lean, y + h1, q[:, 1] + o[:, 1] * lean]]; nr = np.c_[o[:, 0] * flip, np.full(n, 0.75), o[:, 1] * flip]; nr /= np.linalg.norm(nr, axis=1, keepdims=True); k = np.arange(n - 1)[:, None]
        self.put(name, lod, P, np.r_[nr, nr + [0, 0.25, 0]], np.r_[np.c_[u, np.full(n, at(v0))], np.c_[u, np.full(n, at(v1))]], np.concatenate([k, k + 1, n + k + 1, k, n + k + 1, n + k, k, n + k + 1, k + 1, k, n + k, n + k + 1], 1).ravel())

    def put(self, name, lod, P, N, U, I): c = P.mean(0); self.S.setdefault((name, lod, int(c[0] // 300), int(c[2] // 300)), self.M.MB()).add(P, N / np.linalg.norm(N, axis=1, keepdims=True), U, I)

    def build(self):
        import land_tex
        M = self.M; self.S = {}; self.TEX = land_tex.ROWS; self.r = np.random.default_rng(61); light = 0.6 if M.LIGHT else 1.0; solid = M.MB(); bales = glass = trees = 0
        for p in self.parcels:
            k = p['crop']
            if k in ('maize', 'wheat'):
                top, lid = HIGH[k]
                for r in p['rings']:          # the side of the field, all round
                    s = np.linalg.norm(np.diff(r, axis=0), axis=1); near = self.near((r[:-1] + r[1:]) / 2); st = np.where(near < 130, 5.0, 14.0); q = np.concatenate([a + (b - a) * np.arange(m)[:, None] / m for a, b, m in zip(r[:-1], r[1:], np.maximum(np.round(s / st), 1).astype(int))] + [r[-1:]])
                    ar = np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1])
                    for a in range(0, len(q) - 1, 24): self.strip('CROPS', k, q[a:a + 25], -0.05, top, 750.0, flip=np.sign(ar) * 0.9)
                if k == 'maize':
                    for g in self.rows(p, 1.5, 3.0, 24 * light): self.strip('CROPROWS', k, g, -0.05, top * self.r.uniform(0.94, 1.03), 90.0, flip=self.r.choice((-.5, .5)))
                    for g in self.rows(p, 3.0, 6.0, 110 * light, near=24 * light): self.strip('CROPTIPS', k, g, lid - 0.25, top * 1.01, 260.0, v0=(lid - 0.25) / top)
                else:
                    for g in self.rows(p, 1.0, 3.0, 16 * light): self.strip('CROPROWS', k, g, 0.3, top * self.r.uniform(0.95, 1.05), 90.0, v0=0.3 / top)
                    for g in self.rows(p, 3.0, 6.0, 60 * light, near=16 * light): self.strip('CROPTIPS', k, g, lid - 0.1, top * 1.03, 160.0, v0=(lid - 0.1) / top)
            elif k == 'soy':
                hh = HIGH['soy'][0] * (0.75 + 0.35 * p['u'] / 0.6)
                for g in self.rows(p, 0.75, 2.5, 15 * light): self.strip('CROPROWS', k, g, -0.04, hh * self.r.uniform(0.9, 1.08), 90.0)
                for g in self.rows(p, 1.5, 5.0, 48 * light, near=15 * light): self.strip('CROPTIPS', k, g, -0.04, hh * self.r.uniform(0.95, 1.08), 160.0)
            elif k in ('orchard', 'olives'):
                step, W, h, gap = (4.0, self.TEX[k][2] / 9, 3.6, 0.8) if k == 'orchard' else (5.6, self.TEX[k][2] / 4, 4.2, 1.8)          # W: from one tree to the next
                for g in self.rows(p, step, W, 230 * light, inset=gap):
                    a, b, tw, _ = self.TEX[k]; z = int(self.r.integers(9 if k == 'orchard' else 4)); hh = h * self.r.uniform(0.92, 1.05); mid = (g[:-1] + g[1:]) / 2; trees += len(mid)
                    for a in range(0, len(g) - 1, 20): self.strip('CROPTREES', k, g[a:a + 21], -0.1, hh, 700.0, shift=(z + a) * W / tw, flip=0.35)
                    d = self.near(mid)          # the same trees seen from the end of the row
                    for i in np.where(d < 70 * light)[0]: t = p['n'] * W * 0.5; self.strip('CROPTREES', k, np.array([mid[i] - t, mid[i] + t]) + p['e'] * 0.05, -0.1, hh * 0.98, 700.0, shift=((z + i + 0.5) * W - np.linalg.norm(t)) / tw, flip=0.35)
            elif k in ('hay', 'stubble') and p['area'] > 2500 and (p['u'] * 97) % 1 < (0.30 if k == 'hay' else 0.45) and p['dist'] < 150:
                for g in self.rows(p, 15.0, 1.0, 170.0, inset=5):          # round bales left along the swaths
                    s = self.r.uniform(4, 22)
                    while s < len(g) - 4:
                        if self.near(g[int(s)][None])[0] > 9: self.bale(g[int(s)] + self.r.normal(0, 0.5, 2), p['e'], solid); bales += 1
                        s += self.r.uniform(19, 34)
        for q in self.glass: glass += self.greenhouse(q, solid)
        n = {}
        for i, ((name, lod, _, _), mb) in enumerate(sorted(self.S.items(), key=lambda e: e[0])): M.put_mesh('%s_%03d' % (name, i), mb, 'crops', cast_shadows=name in ('CROPTREES', 'CROPBALES'), lod_out=lod); n[name] = n.get(name, 0) + sum(len(a) for a in mb.i) // 3
        if solid.nv: M.put_mesh('1WALL_FIELDS', solid, 'plinth', cast_shadows=False, renderable=False)
        print('crops: %s triangles in %d meshes; %d fruit and olive trees, %d bales, %d greenhouses' % (', '.join('%s %d' % (a[4:].lower(), b) for a, b in n.items()), len(self.S), trees, bales, glass)); self.S = {}

    def bale(self, q, e, solid):
        """1.25 m high, 1.2 m long, lying across the swath"""
        import land_tex
        M = self.M; a = self.r.normal(0, 0.35); f = np.array([e[0] * math.cos(a) - e[1] * math.sin(a), e[0] * math.sin(a) + e[1] * math.cos(a)]); y = float(M.terrain_h(q[None, 0], q[None, 1])[0]) + 0.58; ax = np.array([-f[1], 0, f[0]]) * 0.6; fw = np.array([f[0], 0, f[1]]); c = np.array([q[0], y, q[1]]); t = np.linspace(0, 2 * np.pi, 13); ring = (fw[None] * np.cos(t)[:, None] + np.array([0, 1.0, 0]) * np.sin(t)[:, None]); uv = lambda k, u, v: np.c_[(land_tex.CELLS[k][0] + 3 + u * (land_tex.CELLS[k][2] - land_tex.CELLS[k][0] - 6)) / 2048, (land_tex.CELLS[k][1] + 3 + v * (land_tex.CELLS[k][3] - land_tex.CELLS[k][1] - 6)) / 2048]
        P = np.r_[c + ring * 0.62 - ax, c + ring * 0.62 + ax]; self.put('CROPBALES', 450.0, P, np.r_[ring, ring] + [0, 0.2, 0], np.r_[uv('straw', t / 6.3, np.full(13, 0.0)), uv('straw', t / 6.3, np.full(13, 1.0))], M.facing(P, M.strip_tris(2, 13), np.repeat((ring[:-1] + ring[1:]) / 2, 2, 0)))
        for s in (-1, 1): P = np.r_[c[None] + ax * s, c + ring * 0.62 + ax * s]; k = np.arange(1, 13); self.put('CROPBALES', 450.0, P, np.tile(ax * s + [0, 0.1, 0], (14, 1)), np.r_[uv('coil', .5, .5), uv('coil', .5 + .5 * np.cos(t), .5 + .5 * np.sin(t))], M.facing(P, np.c_[np.zeros(12, int), k, k + 1].ravel(), np.tile(ax * s, (12, 1))))
        g = c - [0, 0.6, 0]; M.wall_prism(solid, np.array([g - ax, g + ax]), 0.0, 1.1, 1.0)

    def greenhouse(self, poly, solid):
        """tunnels of film side by side along the longer side of the area"""
        import land_tex
        M = self.M; c, e, nv, a, b, ar = M.min_rect(np.asarray(poly)); C = np.array([c + e * a * i + nv * b * j for i in (-1, 0, 1) for j in (-1, 0, 1)])
        if a < 3 or b < 1.5 or not ((C > self.box[:2] + 5) & (C < self.box[2:] - 5)).all() or self.near(C).min() > 400 or self.off(C).min() < 0.8: return 0
        x0, z0 = self.bm[1:]; g = c + e * np.linspace(-a, a, 9)[:, None, None] + nv * np.linspace(-b, b, 5)[:, None]; g = g.reshape(-1, 2)
        if (self.bm[0][(g[:, 1] - z0).astype(int), (g[:, 0] - x0).astype(int)] > 0).any(): return 0          # OpenStreetMap has it as a building
        n = max(1, round(2 * b / 7.5)); w = b / n; t = np.linspace(0, np.pi, 9); hgt = min(0.62 * w + 1.0, 3.8); uv = lambda k, u, v: np.c_[(land_tex.CELLS[k][0] + 3 + u * (land_tex.CELLS[k][2] - land_tex.CELLS[k][0] - 6)) / 2048, (land_tex.CELLS[k][1] + 3 + v * (land_tex.CELLS[k][3] - land_tex.CELLS[k][1] - 6)) / 2048]
        for k in range(n):
            m = c + nv * (-b + w * (2 * k + 1)); y = float(M.terrain_h(*(m + e * np.linspace(-a, a, 5)[:, None]).T).min()) - 0.1; arc = np.c_[np.cos(t) * w * 0.97, np.sin(t) ** 0.75 * hgt]; L = max(1, round(2 * a / 10)); X = np.linspace(-a, a, L + 1)
            at = lambda x: np.c_[m[0] + e[0] * x + nv[0] * arc[:, 0], y + arc[:, 1], m[1] + e[1] * x + nv[1] * arc[:, 0]]; nr = np.c_[nv[0] * np.cos(t), np.sin(t) + 0.15, nv[1] * np.cos(t)]
            for i in range(L): P = np.r_[at(X[i]), at(X[i + 1])]; self.put('CROPGLASS', 700.0, P, np.r_[nr, nr], np.r_[uv('film', np.zeros(9), t / np.pi), uv('film', np.ones(9), t / np.pi)], M.facing(P, M.strip_tris(2, 9), np.repeat((nr[:-1] + nr[1:]) / 2, 2, 0)))
            for x, s in ((-a, -1), (a, 1)): P = at(x); f = np.array([e[0] * s, 0, e[1] * s]); k_ = np.arange(1, 8); self.put('CROPGLASS', 700.0, P, np.tile(f, (9, 1)), uv('filmend', arc[:, 0] / w / 2 + .5, 1 - arc[:, 1] / hgt), M.facing(P, np.c_[np.zeros(7, int), k_, k_ + 1].ravel(), np.tile(f, (7, 1))))
            E = [np.array([m[0] + e[0] * x, y, m[1] + e[1] * x]) for x in (-a, a)]; M.wall_prism(solid, np.array(E), 0.0, hgt * 0.8, 1.8 * w)
        return n

    def report(self):
        """where the parcels and the yards are: [what, x, z, m2 or 0]"""
        return [[p['crop'], *p['c'].round(1).tolist(), round(p['area'])] for p in self.parcels] + [['yard_' + y['kind'], *y['c'].tolist(), 0] for y in self.yards]


def materials(M):
    """textures and materials, only when there is something to paint"""
    import land_tex
    v = hashlib.md5(open(land_tex.__file__, 'rb').read()).hexdigest()[:8]

    def tex_land(what, kind, ver, photo): return M.dds.encode_bc1(getattr(land_tex, what)(kind, photo) if what != 'hay' else land_tex.hay(photo))

    def tex_crops(ver, atlas): return M.dds.encode(land_tex.crops(M.TREE_ATLAS), alpha_coverage=0.35, tiles=[(0, a / 2048, 1, b / 2048) for a, b, *_ in land_tex.ROWS.values()])
    for m, w, k in (('crop_plough', 'field', 'plough'), ('crop_stubble', 'field', 'stubble'), ('crop_rows', 'field', 'rows'), ('maize_top', 'field', 'maizetop'), ('wheat_top', 'field', 'wheattop'), ('crop_hay', 'hay', ''), ('yard_concrete', 'yard', 'concrete'), ('yard_asphalt', 'yard', 'asphalt')):
        M.TEX[m + '.dds'] = M.cached(tex_land)(w, k, v, M.PHOTO); nm = M.tex_normal('grass' if m == 'crop_hay' else 'gravel', 1024, (5, 5) if m == 'crop_hay' else (4, 4)) if m[:5] == 'crop_' else None; M.mat(m, m + '.dds', normal=nm, ksAmbient=0.42, ksDiffuse=0.42, ksSpecular=0.04 if m[:4] == 'yard' else 0.0)
    M.TEX['crops.dds'] = M.cached(tex_crops)(v, os.path.basename(M.TREE_ATLAS)); M.mat('crops', 'crops.dds', shader='ksTree', at=True, ksAmbient=0.40, ksDiffuse=0.26, ksAlphaRef=0.35)
