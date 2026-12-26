"""Fences, garden walls, hedges and the gates of the houses along the roads.
Where they stand: in Veneto the regional map at 1:5000 (Regione del Veneto, L.R. n. 28/76, Formazione della Carta Tecnica Regionale, IODL 2.0), everywhere
the barriers of OpenStreetMap; where nobody has mapped any, a plausible one in front of the houses close to a residential road. Stage file: "fences":
"auto" (default: that last kind only for stages, not in an open world), "all" (also there), "known" (only the mapped ones), "off".
fetch() writes fences.json, build() runs on the finished houses and roads of build_track.py (M)."""
import os, json, math, hashlib, zipfile
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
import access, dds
from facades import noise, photo, hash_

KIND = {'0301': 'wall', '0302': 'fence', '0303': 'hedge', '0304': 'dry', '0901': 'retain'}          # code in the regional map -> what it is here
OSM = {'fence': 'fence', 'wall': 'wall', 'hedge': 'hedge'}; GATES = ('gate', 'lift_gate', 'swing_gate', 'sliding_gate')
REACH = 45.0          # metres from the edge of a road: nothing is drawn further away


# ================================================================== data
def fetch(D, bb, cache, get, ua, overpass, veneto):
    """fences.json: {'lines': [[kind, [lat, lon, lat, lon ...]]], 'gates': [[lat, lon, kind]] or null when OpenStreetMap did not answer (asked again the next time)}"""
    out = os.path.join(D, 'fences.json'); x = None
    if os.path.exists(out):
        with open(out, encoding='utf8') as f: x = json.load(f)
        if x['gates'] is not None: print('fences: cached'); return
    if x is None:
        x = {'veneto': veneto, 'lines': [], 'gates': None}
        if veneto:
            from pyproj import Transformer
            tr = Transformer.from_crs(3003, 4326, always_xy=True)
            for s in access.sheets(bb, cache, get, ua):
                z = zipfile.ZipFile(s); M = {n.lower().split('/')[-1]: n for n in z.namelist()}
                for l in ('ele_div', 'opere'):
                    if l + '.dbf' not in M or l + '.shp' not in M: continue
                    for r, parts in zip(access.dbf(z.read(M[l + '.dbf'])), access.shp(z.read(M[l + '.shp']))):
                        k = KIND.get(r.get('LIVCOD', ''))
                        for p in parts if k else ():
                            lo, la = tr.transform(p[:, 0], p[:, 1])
                            if la.max() > bb[0] and la.min() < bb[1] and lo.max() > bb[2] and lo.min() < bb[3]: x['lines'].append([k, np.round(np.c_[la, lo], 7).ravel().tolist()])
    x['veneto'] = bool(x['lines'])          # (the box around Veneto holds other regions too)
    try: x['gates'] = [[e['lat'], e['lon'], e['tags']['barrier']] for e in overpass('node["barrier"~"^(%s)$"](%.6f,%.6f,%.6f,%.6f);out body qt;' % ('|'.join(GATES), bb[0], bb[2], bb[1], bb[3]), tries=2) if e['type'] == 'node']
    except SystemExit as e: print('gates: %s; asked again the next time' % e)
    with open(out + '.tmp', 'w', encoding='utf8') as f: json.dump(x, f)
    os.replace(out + '.tmp', out); print('fences: %d lines from the regional map, %d gates from OpenStreetMap' % (len(x['lines']), len(x['gates'] or ())))


# ================================================================== picture: bands 4 m long, one over the other, 256 pixels per metre
PX, TW = 256, 4.0
BANDS = [('rail', 1.0), ('spear', 1.0), ('grid', 1.2), ('mesh', 1.2), ('tubes', 1.0), ('wood', 1.0), ('wire', 1.2), ('hedge', 1.6), ('leaves', 0.4), ('white', 1.7), ('ochre', 1.7), ('conc', 0.8), ('stone', 1.0), ('dry', 1.0), ('cap', 0.3),
         ('gbars', 1.0), ('gpanel', 1.0), ('gwood', 1.0), ('bits', 0.5)]
AT = {}; _y = 0
for _n, _h in BANDS: AT[_n] = (_y + 8, int(_h * PX), _h); _y += int(_h * PX) + 16
HIGH = _y          # drawn as high as it needs to be, then brought to 4096 pixels
BITS = {'letter': (0.02, 0.44, 0.03, 0.33), 'phone': (0.50, 0.66, 0.03, 0.33), 'lamp': (0.72, 0.92, 0.03, 0.23), 'dark': (1.0, 1.3, 0.05, 0.35), 'red': (1.4, 2.4, 0.05, 0.25), 'zinc': (2.6, 2.9, 0.05, 0.35)}          # x0, x1, y0, y1 in metres inside their band


def texture(on=True):
    """RGBA atlas; v runs downwards inside a band, u repeats every 4 m"""
    W = int(TW * PX); A = np.zeros((HIGH, W, 4), np.uint8); rn = np.random.default_rng(71)

    def put(n, c, a=None):
        y, h, _ = AT[n]; c = np.clip(c, 0, 255); a = np.full(c.shape[:2], 255.0) if a is None else a; q = np.dstack([c, a]).astype(np.uint8); pad = 8 if n != 'leaves' else 0
        A[y:y + h] = q
        if pad: A[y - pad:y] = q[0]; A[y + h:y + h + pad] = q[-1]

    def metal(n, col, draw, rust=0.25):
        """bars drawn four times larger, then shaded: light from above, some rust and dust"""
        h = AT[n][1]; K = 4; I = Image.new('L', (W * K, h * K), 0); S = Image.new('L', (W * K, h * K), 128); m = lambda v: v * PX * K; dr, ds = ImageDraw.Draw(I), ImageDraw.Draw(S)
        def bar(x0, y0, x1, y1, tone=0):
            dr.rectangle([m(x0), m(y0), m(x1) - 1, m(y1) - 1], fill=255); ds.rectangle([m(x0), m(y0), m(x1) - 1, m(y1) - 1], fill=128 + tone)
            if x1 - x0 < y1 - y0: ds.rectangle([m(x0), m(y0), m(x0 + (x1 - x0) * 0.35), m(y1) - 1], fill=170 + tone); ds.rectangle([m(x1 - (x1 - x0) * 0.25), m(y0), m(x1) - 1, m(y1) - 1], fill=84 + tone)
            else: ds.rectangle([m(x0), m(y0), m(x1) - 1, m(y0 + (y1 - y0) * 0.35)], fill=176 + tone); ds.rectangle([m(x0), m(y1 - (y1 - y0) * 0.25), m(x1) - 1, m(y1) - 1], fill=78 + tone)
        draw(bar, dr, m, h / PX); a = np.asarray(I.resize((W, h), Image.BOX)).astype(float); s = np.asarray(S.resize((W, h), Image.BOX)).astype(float) / 128
        c = np.array(col, float) * s[..., None] * (1 + 0.07 * noise(W, h, 1.0, 72))[..., None]; r = np.clip(noise(W, h, 0.9, 73) - 1.35, 0, 1)[..., None] * rust * 2; put(n, c * (1 - r) + np.array((112, 72, 46)) * r, np.where(a > 0, np.clip(a * 1.15, 0, 255), 0))

    def rail(bar, dr, m, h):
        for x in np.arange(0.05, 4, 0.1): bar(x, 0.05, x + 0.018, h - 0.06)
        for y in (0.03, h - 0.10): bar(0, y, 4, y + 0.035)
        for x in (0.0, 2.0): bar(x, 0, x + 0.045, h)
    def spear(bar, dr, m, h):
        for i, x in enumerate(np.arange(0.06, 4, 0.125)):
            t = 0.07 if i % 2 else 0.02; bar(x, t + 0.06, x + 0.018, h - 0.05); dr.polygon([(m(x - 0.012), m(t + 0.07)), (m(x + 0.009), m(t)), (m(x + 0.03), m(t + 0.07))], fill=255)
        for y in (0.17, h - 0.13): bar(0, y, 4, y + 0.03)
        for x in np.arange(0.06, 4, 0.125): dr.ellipse([m(x + 0.026), m(h * .5), m(x + 0.117), m(h * .5 + 0.09)], outline=255, width=int(m(0.014)))
        for x in (0.0, 2.0): bar(x, 0.04, x + 0.05, h)
    def grid(bar, dr, m, h):
        for x in np.arange(0.0, 4, 1 / 16): bar(x, 0.01, x + 0.010, h)
        for y in np.arange(0.02, h, 0.132): bar(0, y, 4, y + 0.022)
        for x in (0.0, 2.0): bar(x, 0, x + 0.05, h, -20)
    def mesh(bar, dr, m, h):
        for x in np.arange(0.0, 4, 0.0625): bar(x, 0, x + 0.0068, h)
        for y in np.arange(0.01, h, 0.0625): bar(0, y, 4, y + 0.0068)
        for y in (0.01, h * 0.5, h - 0.03): bar(0, y, 4, y + 0.012)
        for x in (0.0, 2.0): bar(x, 0, x + 0.045, h, -10)
    def tubes(bar, dr, m, h):
        for y in np.arange(0.02, h - 0.05, 0.19): bar(0, y, 4, y + 0.045)
        for x in (0.0, 1.0, 2.0, 3.0): bar(x, 0, x + 0.05, h)
    def wire(bar, dr, m, h):
        for y in (0.10, 0.42, 0.76): bar(0, y, 4, y + 0.010, 20)
        for x in (0.0, 2.0): bar(x, 0, x + 0.09, h)
    def gbars(bar, dr, m, h):
        for x in np.arange(0.05, 4, 0.11): bar(x, 0.03, x + 0.022, h)
        for y in (0.0, 0.62, h - 0.05): bar(0, y, 4, y + 0.05)
        dr.rectangle([0, m(0.67), m(4), m(h - 0.04)], fill=255)
        for x in (0.0, 1.95, 3.95): bar(x, 0, x + 0.05, h)
    metal('rail', (52, 56, 54), rail); metal('spear', (44, 46, 47), spear); metal('grid', (138, 143, 144), grid, 0.15); metal('mesh', (62, 88, 66), mesh, 0.1); metal('tubes', (128, 124, 116), tubes); metal('wire', (118, 100, 78), wire, 0.0); metal('gbars', (60, 66, 62), gbars)
    h = AT['wood'][1]; y, x = np.mgrid[0:h, 0:W] / PX; g = 1 + 0.10 * noise(W, h, 0.9, 74, 0.08) + 0.04 * noise(W, h, 0.4, 75); rows = ((y - 0.06) % 0.30 < 0.13) & (y > 0.06) & (y < 0.80); post = (x % 2.0 < 0.10); c = np.array((126, 100, 74.)) * (g * (0.72 + 0.45 * np.clip((0.13 - (y - 0.06) % 0.30) / 0.13, 0, 1)))[..., None]; c = np.where(post[..., None], np.array((112, 88, 64.)) * g[..., None], c); put('wood', c, np.where(rows | post, 255.0, 0))
    # hedge: many small leaves, darker in the depth; an alpha edge for its top
    h = AT['hedge'][1]; K = Image.new('RGB', (W, h), (22, 30, 16)); d = ImageDraw.Draw(K); n = 15000
    for i, (px, py, s, t, a) in enumerate(zip(rn.uniform(0, W, n), rn.uniform(-8, h + 8, n), rn.uniform(4, 9, n), rn.uniform(0, 1, n), rn.uniform(0, 6.3, n))):
        k = (0.45 + 0.55 * i / n) * (0.75 + 0.45 * t); col = tuple(int(v * k) for v in ((82, 112, 50) if i % 9 else (112, 134, 66))); u, v = math.cos(a) * s, math.sin(a) * s
        for o in (-W, 0, W):
            if -10 < px + o < W + 10: d.polygon([(px + o + u, py + v), (px + o - v * 0.45, py + u * 0.45), (px + o - u, py - v), (px + o + v * 0.45, py - u * 0.45)], fill=col)
    c = np.asarray(K).astype(float) * (1 + 0.10 * noise(W, h, 1.0, 76))[..., None]; c *= (0.70 + 0.36 * np.clip(1.3 - np.arange(h) / h, 0, 1))[:, None, None]; put('hedge', c)
    h2 = AT['leaves'][1]; e = 0.45 + 0.30 * noise(W, 8, 0.8, 77)[0] + 0.12 * np.convolve(np.pad(noise(W, 8, 0.0, 78)[0], 4, 'wrap'), np.ones(9) / 3, 'valid'); y = np.arange(h2)[:, None] / h2; put('leaves', c[40:40 + h2] * 1.12, np.where((y > np.clip(e, 0, 0.97)[None]) & (noise(W, h2, 0.7, 79) > -1.3 + (1 - y) * 1.5), 255.0, 0))
    # walls
    def wall(n, col, slot, k, seed, joints=False):
        h = AT[n][1]; y = np.arange(h)[:, None] / PX; c = np.ones((h, W, 3)) * np.array(col, float) * (1 + 0.05 * noise(W, h, 1.1, seed) + 0.03 * noise(W, h, 0.9, seed + 1, 5.0))[..., None]; p = photo(slot, W, W, (2, 2), k, on); c = c * (p if np.isscalar(p) else p[:h])
        run = np.clip(noise(W, 8, 0.6, seed + 2)[0], 0, 2)[None] * np.clip(1 - y / 0.7, 0, 1) * 0.09; c *= (1 - run - 0.20 * np.clip(1 - y / 0.05, 0, 1))[..., None]; hb = AT[n][2]; e = 0.16 * noise(W, 8, 0.9, seed + 3)[0][None]; m = np.clip((0.28 + e - (hb - y)) / 0.45, 0, 1)[..., None]
        c = c * (1 - 0.30 * m) + np.array((78, 80, 54)) * m * 0.12
        if joints: x = np.arange(W)[None] / PX; c *= np.where(x % 2 < 0.012, 0.6, 1)[..., None]
        put(n, c)
    wall('white', (206, 200, 186), 'plaster', 0.6, 81); wall('ochre', (200, 172, 126), 'plaster', 0.6, 85); wall('conc', (158, 154, 145), 'concrete', 0.8, 89, True)
    for n, col, seed, gap in (('stone', (140, 134, 122), 93, 0.7), ('dry', (124, 120, 110), 97, 0.35)):          # rounded stones in uneven courses
        h = AT[n][1]; y, x = np.mgrid[0:h, 0:W] / PX; P = np.array([(i * 0.25 + 0.125 * (j % 2) + rn.uniform(-.06, .06), (j + 0.5) * 0.125 + rn.uniform(-.025, .025)) for j in range(int(AT[n][2] / 0.125)) for i in range(16)]); Q = np.concatenate([P + [o, 0] for o in (-4, 0, 4)]) * [1, 1.8]; d2, j2 = cKDTree(Q).query(np.c_[x.ravel(), y.ravel() * 1.8], k=2)
        e = (d2[:, 1] - d2[:, 0]).reshape(h, W); t = rn.uniform(0.78, 1.18, len(P)); w = rn.uniform(-6, 8, (len(P), 1)) * np.array([1, .4, -.8]); i = j2[:, 0].reshape(h, W) % len(P); f = np.clip(e / 0.05, 0, 1); p = photo('rock', W, W, (3, 3), 0.7, on); c = (np.array(col) + w[i]) * (t[i] * (1 + 0.08 * noise(W, h, 0.7, seed)))[..., None] * (p if np.isscalar(p) else p[:h]); m = np.clip(noise(W, h, 0.9, seed + 1) - 0.9, 0, 1)[..., None] * 0.5
        put(n, (c * (1 - m) + np.array((84, 94, 56)) * m) * (gap * 0.75 + (1 - gap * 0.75) * f)[..., None] + (np.array((150, 144, 130)) * 0.22 * (1 - f)[..., None] if n == 'stone' else 0))
    h = AT['cap'][1]; c = np.ones((h, W, 3)) * np.array((172, 167, 156.)) * (1 + 0.07 * noise(W, h, 0.8, 101))[..., None]; c *= np.where(np.arange(W)[None] / PX % 1 < 0.012, 0.6, 1)[..., None]; put('cap', c)
    h = AT['gpanel'][1]; y, x = np.mgrid[0:h, 0:W] / PX; s = 0.86 + 0.16 * np.clip((x % 0.12) / 0.02, 0, 1); fr = (y < 0.05) | (y > 0.95) | (x < 0.05) | (x > 3.95) | (np.abs(x - 2.0) < 0.05); put('gpanel', np.array((64, 80, 68.)) * (np.where(fr, 1.12, s) * (1 + 0.05 * noise(W, h, 1.0, 102)))[..., None])
    s = 0.72 + 0.34 * np.clip((y % 0.14) / 0.025, 0, 1); put('gwood', np.array((122, 84, 54.)) * (np.where(fr, 0.85, s) * (1 + 0.09 * noise(W, h, 0.9, 103, 0.1)))[..., None])
    h = AT['bits'][1]; I = Image.new('RGB', (W, h), (60, 64, 66)); d = ImageDraw.Draw(I); m = lambda n: [int(BITS[n][k] * PX) + (-1 if k in (1, 3) else 0) for k in (0, 2, 1, 3)]
    a, b, c_, e = m('letter'); d.rectangle([a - 4, b - 6, c_ + 4, e + 4], fill=(150, 152, 150)); d.rectangle([a + 8, b + 12, c_ - 8, b + 22], fill=(28, 30, 32)); d.rectangle([a + 10, b + 34, c_ - 10, e - 8], fill=(166, 168, 164)); d.rectangle([a + 14, b + 40, a + 44, b + 52], fill=(232, 230, 220))
    a, b, c_, e = m('phone'); d.rectangle([a - 4, b - 6, c_ + 4, e + 4], fill=(128, 130, 130)); d.rectangle([a + 6, b + 8, c_ - 6, b + 30], fill=(34, 36, 38)); [d.rectangle([a + 8, b + 38 + 10 * i, c_ - 8, b + 44 + 10 * i], fill=(222, 218, 200)) for i in range(3)]
    for n, col in (('lamp', (232, 226, 204)), ('dark', (38, 41, 42)), ('red', (184, 32, 30)), ('zinc', (152, 156, 156))): a, b, c_, e = m(n); d.rectangle([a - 6, b - 6, c_ + 6, e + 6], fill=col)
    a, b, c_, e = m('red'); [d.rectangle([a + k * 64, b - 6, a + k * 64 + 31, e + 6], fill=(236, 234, 228)) for k in range(4)]
    put('bits', np.asarray(I).astype(float)); return np.asarray(Image.fromarray(A[..., 3]).resize((W, 4096), Image.BOX))[..., None] * [0, 0, 0, 1] + np.asarray(Image.fromarray(A[..., :3]).resize((W, 4096), Image.BOX))[..., [0, 1, 2, 0]] * [1, 1, 1, 0]


def atlas(M):
    def tex_fences(ver, on): return dds.encode(texture(on).astype(np.uint8), alpha_coverage=0.4)
    with open(__file__, 'rb') as f: return M.cached(tex_fences)(hashlib.md5(f.read()).hexdigest(), M.PHOTO)


def V(n, t): y, h, _ = AT[n]; return (y + np.asarray(t, float) * h) / HIGH          # t: 0 at the top of the band, 1 at its foot


# ================================================================== looks: base (band, height, thickness), what stands on it (band, height), gate, colour of the pillars
LOOK = {'wall': [(('white', .55, .22), ('rail', 1.0), 'gbars'), (('conc', .45, .20), ('grid', 1.15), 'gbars'), (('ochre', .60, .22), ('spear', 1.0), 'gbars'), (('stone', .70, .32), ('rail', .90), 'gbars'), (('conc', .50, .20), ('tubes', .85), 'gpanel'), (('white', 1.65, .24), None, 'gpanel'), (('ochre', 1.5, .24), None, 'gwood'), (('stone', 1.1, .38), None, 'gwood'), (('conc', .50, .20), ('rail', .95), 'gpanel')],
        'fence': [(('conc', .22, .16), ('mesh', 1.25), 'gbars'), (('conc', .30, .16), ('grid', 1.20), 'gbars'), (('conc', .45, .18), ('rail', 1.0), 'gbars'), (('conc', .15, .14), ('mesh', 1.35), 'gpanel'), (None, ('wood', 1.05), 'gwood'), (('white', .45, .20), ('rail', 1.0), 'gbars')],
        'hedge': [(('hedge', 1.5, .75), None, 'gbars'), (('hedge', 1.25, .65), None, 'gwood'), (('hedge', 1.8, .85), None, 'gpanel')], 'dry': [(('dry', .85, .50), None, 'gwood')], 'retain': [(('stone', .55, .36), None, 'gbars'), (('conc', .50, .26), None, 'gbars')],
        'field': [(None, ('wire', 1.1), None)], 'old': [(('stone', 1.0, .40), None, None)]}


def look(kind, h, far):
    if far: kind = {'fence': 'field', 'wall': 'old'}.get(kind, kind)          # no house near by
    L = LOOK[kind]; return L[int(h * 2654435761 % 2 ** 32 / 2 ** 32 * len(L))]


def _runs(ok):
    e = np.where(np.diff(np.r_[0, np.asarray(ok, int), 0]) != 0)[0]; return list(zip(e[::2], e[1::2]))


def _dense(p, s=0.5):
    """a point every half metre and all the corners"""
    p = p[np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.02]]
    if len(p) < 2: return None
    return np.concatenate([a + (b - a) * np.arange(0, 1, 1 / max(1, round(np.linalg.norm(b - a) / s)))[:, None] for a, b in zip(p, p[1:])] + [p[-1:]])


def _arc(p): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]


class Plan:
    def __init__(self, M, W):
        self.M, self.W = M, W; self.runs = []; self.gates = []; self.stat = {}
        c, _ = M.side_rows_tree(); self.c = c; self.st = [s for s in M.SIDE_STRIPS if not s['bridge']]; Q = [np.c_[M.CX, M.CZ]]; E = [M.HW]
        if c is not None: Q.append(c['q']); E.append(np.maximum(c['wl'], c['wr']))
        self.kr, self.rw = cKDTree(np.concatenate(Q)), np.concatenate(E)
        P = []; I = []
        for k, h in enumerate(M.HOUSES):          # outline of every house, by the metre
            p = _dense(np.r_[h['poly'], h['poly'][:1]], 1.0)
            if p is not None: P.append(p); I.append(np.full(len(p), k))
        self.kh, self.hi = (cKDTree(np.concatenate(P)), np.concatenate(I)) if P else (None, None)

    def count(self, k, n=1): self.stat[k] = self.stat.get(k, 0) + n

    def near(self, p):
        """metres from the edge of the nearest road, more or less"""
        d, j = self.kr.query(p); return d - self.rw[j]

    def clear(self, p):
        """metres from the asphalt or the pavement; on the course 20 cm more are wanted"""
        M = self.M; d = np.minimum(self.W.off_road(p), M.pave_out(p)); e, i = M.road_dist(p[:, 0], p[:, 1]); d = np.minimum(d, np.where(M.COVERED[i], 99, e - M.HW[i] - 0.25)); return np.minimum(d, M.deck_out(p) - 0.6)

    # ---- lines
    def lines(self, x):
        M = self.M; L = []; self.points = []
        for w in M.WAYS.values():
            b = w['tags'].get('barrier'); n = [k for k in w['nodes'] if k in M.NODES] if b in OSM or b in GATES else ()
            if len(n) < 2: continue
            p = np.array([M.node_xz(k) for k in n])
            if b in GATES:
                if np.linalg.norm(p[-1] - p[0]) > 0.7: self.points.append((p.mean(0), p[-1] - p[0], b))
            else: L.append((0, OSM[b], p))
        for k, q in x.get('lines', ()): q = np.array(q).reshape(-1, 2); L.append((1, k, np.stack(M.to_xz(q[:, 0], q[:, 1]), 1)))
        for la, lo, b in x.get('gates') or (): self.points.append((np.array(M.to_xz(la, lo), float), None, b))
        return L

    def fit(self, L, need=0.42):
        """what can be built of the lines [(rank, kind, points)]: near a road, once, off the asphalt (moved a little when it runs along it), out of the houses"""
        M = self.M; D = []
        for i, (rank, k, p) in enumerate(L):
            (a, b) = p.min(0), p.max(0); m = (a + b) / 2
            if self.near(m[None])[0] > REACH + np.linalg.norm(b - a) / 2: continue
            q = _dense(p)
            if q is not None: D.append((rank, k, q))
        if not D: return
        D.sort(key=lambda d: (d[0], d[1] == 'retain', -len(d[2]))); P = np.concatenate([d[2] for d in D]); own = np.concatenate([np.full(len(d[2]), i) for i, d in enumerate(D)]); rk = np.array([d[0] for d in D])[own]; re = np.array([d[1] == 'retain' for d in D])[own]; T = np.concatenate([np.gradient(d[2], axis=0) for d in D]); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
        ok = self.near(P) < REACH; dn = M.zone_out(*P.T) < 5 if M.ZONE else M.near_dist(*P.T) < 170; ok &= dn; i = np.where(ok)[0]
        if not len(i): return
        kd = cKDTree(P[i]); d, j = kd.query(P[i], k=min(40, len(i)), distance_upper_bound=5.0); f = np.isfinite(d); j = i[np.minimum(j, len(i) - 1)]; o = own[i][:, None]; twin = f & (own[j] < o) & (np.abs((T[j] * T[i][:, None]).sum(2)) > 0.85) & (d < np.where(rk[j] < rk[i][:, None], 3.2, np.where(re[i], 5.0, 1.1)[:, None])); ok[i[twin.any(1)]] = False          # drawn twice
        i = np.where(ok)[0]; c = self.clear(P[i]); Q = P.copy(); b = i[(c < need) & (c > -2.6)]; tail = i[c <= -2.6]; ok[tail] = False
        if len(b):          # along a road, a little over its edge: pushed out; across it: cut
            h = 0.3; g = np.stack([self.clear(P[b] + [h, 0]) - self.clear(P[b] - [h, 0]), self.clear(P[b] + [0, h]) - self.clear(P[b] - [0, h])], 1); n = np.linalg.norm(g, axis=1); g /= n[:, None] + 1e-9; good = (n > 0.2) & (np.abs((g * T[b]).sum(1)) < 0.55); ok[b[~good]] = False; b, g = b[good], g[good]
            for _ in range(3): Q[b] += g * np.clip(need + 0.03 - self.clear(Q[b]), 0, 1.5)[:, None]
            ok[b[(self.clear(Q[b]) < need - 0.05) | (np.linalg.norm(Q[b] - P[b], axis=1) > 3.0)]] = False
        i = np.where(ok)[0]; h = self.W.off_house(Q[i]); ok[i[h < 0.4]] = False
        i = np.where(ok)[0]
        if self.W.taken: ok[i[[tuple(v) in self.W.taken for v in np.floor(Q[i] / 0.9).astype(int)]]] = False
        at = 0
        for rank, k, p in D:
            n = len(p); s = slice(at, at + n); at += n; o, q = ok[s], Q[s]; o = o.copy(); o[1:] &= np.linalg.norm(np.diff(q, axis=0), axis=1) < 1.6
            for a, b in _runs(o):
                if b - a > 3 and np.linalg.norm(np.diff(q[a:b], axis=0), axis=1).sum() > 1.4: self.runs.append([k, self.tidy(q[a:b])])
            self.crossings(p, o)

    def tidy(self, q):
        """no steps where a line was pushed and its neighbour was not"""
        if len(q) > 6:
            m = np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 0.05]; q = q[m]
        return q

    # ---- gates
    def crossings(self, p, ok):
        """where a drive to a house goes through the line p, between two pieces that stand"""
        if self.c is None or ok.all(): return
        c = self.c
        for a, b in _runs(~ok):
            if a == 0 or b == len(p) or b - a > 40: continue
            q = p[a - 1:b + 1]; d, j = self.M.side_rows_tree()[1].query(q); k = int(d.argmin())
            if d[k] > 1.8: continue
            j = int(j[k]); st = self.st[c['sid'][j]]; r = int(c['six'][j]); la = ((q[[0, -1]] - st['q'][r]) * st['lf'][r]).sum(1)
            if la[0] * la[1] < 0: self.drive(st, r)

    def drive(self, st, r):
        t = self.M.WAYS.get(str(st['wid'][r]), {}).get('tags', {}); hw = t.get('highway'); n = len(st['q'])
        if st['mname'] == 'rail' or hw != 'service' or t.get('service') in ('alley', 'parking_aisle', 'emergency_access', 'drive-through') or st['under'][r]: return
        if not (t.get('service') == 'driveway' or t.get('access') in ('private', 'no', 'permissive') or st['sl'][-1] < 130): return
        q = st['q'][r]; w = float(st['wl'][r] + st['wr'][r]); lf = st['lf'][r]; c = q + lf * (st['wl'][r] - st['wr'][r]) / 2
        if w > 6.2 or st['e5'][:, r].min() < 1.5: return          # (not in the mouth of a junction)
        d = self.house(c); go = np.array([-lf[1], lf[0]]); go *= 1 if d is None or (d - c) @ go > 0 else -1; rest = st['sl'][-1] - st['sl'][r] if go @ st['tg'][r] > 0 else st['sl'][r]
        self.gate(c, lf, go, max(w + 0.35, 2.9), None, open_=rest > 70 or None, road=True)

    def house(self, p, far=40.0):
        if self.kh is None: return None
        d, j = self.kh.query(p); return self.M.HOUSES[self.hi[j]]['cen'] if d < far else None

    def gate(self, c, r, f, w, walk, open_=None, road=False, kind=None):
        """opening centred on c, r = along the fence, f = into the property, w = clear width of the car gate (0 = none), walk = clear width of the small gate beside it (on the side of -r)"""
        if any(np.linalg.norm(g['c'] - c) < (4.5 if road else 7) for g in self.gates): return False
        r, f = r / np.linalg.norm(r), f / np.linalg.norm(f); h = int(abs(c[0]) * 7.3) * 7919 + int(abs(c[1]) * 5.1) * 104729; u = h * 2654435761 % 2 ** 32 / 2 ** 32
        self.gates.append(dict(c=c, r=r, f=f, w=w, walk=walk, open=u < 0.26 if open_ is None else open_, slide=u * 7 % 1 < 0.4, road=road, u=u, kind=kind)); return True

    def entrances(self):
        """one for every house whose fence runs along a road and that has no gate yet: opposite its door or garage"""
        M = self.M
        if self.kh is None or not self.runs: return
        P = np.concatenate([q for _, q in self.runs]); own = np.concatenate([np.full(len(q), i) for i, (_, q) in enumerate(self.runs)]); T = np.concatenate([np.gradient(q, axis=0) for _, q in self.runs]); T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9; e = self.near(P); kind = np.array([k not in ('retain', 'dry') for k, _ in self.runs])[own]
        dh, jh = self.kh.query(P); H = self.hi[jh]; _, jr = self.kr.query(P); R = self.kr.data[jr] - P; R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-9
        front = kind & (e < 6.5) & (dh > 1.6) & (dh < 28) & (np.abs((R * T).sum(1)) < 0.35); has = set()
        for g in self.gates:
            d, j = self.kh.query(g['c'])
            if d < 30: has.add(int(self.hi[j]))
        G = M.terrain_h(*P.T); GR = M.terrain_h(*(P + R * np.maximum(e, 0)[:, None]).T); front &= np.abs(G - GR) < 0.25 + 0.16 * np.maximum(e, 0)
        for k in np.unique(H[front]):
            h = M.HOUSES[k]
            if int(k) in has or h['fam'] not in ('house', 'flat', 'farm') or h['area'] < 55 or h['dd'][0] > 260: continue
            i = np.where(front & (H == k))[0]; best = None; n = len(h['poly']); a = h['poly']; m = (a + np.roll(a, -1, 0)) / 2; door = m[h.get('front', 0) % n]
            for p0, p1 in _runs(np.isin(np.arange(i[0], i[-1] + 1), i)):
                s = np.arange(i[0] + p0, i[0] + p1)
                for q in np.split(s, np.where(np.diff(own[s]) != 0)[0] + 1):
                    if len(q) < 6: continue
                    L = _arc(P[q])
                    for w, walk in ((3.6, 1.0), (3.4, None), (0.0, 1.0)):
                        half = (w + 0.9 + (walk + 0.45 if walk and w else 0)) / 2 if w else 1.0; mid = q[(L > half + 0.5) & (L < L[-1] - half - 0.5)]
                        if len(mid) == 0: continue
                        d = np.linalg.norm(P[mid] - door, axis=1); o = mid[d.argmin()]; a_, b_ = q[np.searchsorted(L, L[list(q).index(o)] - half)], q[min(np.searchsorted(L, L[list(q).index(o)] + half), len(q) - 1)]; ch = P[b_] - P[a_]; ln = np.linalg.norm(ch)
                        if ln < 1.5 * half or np.abs((P[a_:b_ + 1] - P[a_]) @ np.array([-ch[1], ch[0]]) / ln).max() > 0.2 or np.ptp(G[a_:b_ + 1]) > 0.6: continue
                        v = d.min() + (0 if w else 8)
                        if best is None or v < best[0]: best = (v, o, w, walk, ch / ln)
                        break
            if best is None: continue
            _, o, w, walk, r = best; f = -R[o]; f = f - r * (f @ r); c = P[o]
            if self.gate(c, r, f, w, walk): self.gates[-1]['house'] = int(k); self.count('entrances of houses')

    def openings(self):
        """gates where the map leaves the fence open: on both sides of a private drive, or a gap as wide as a gate along a road, in front of a house"""
        if not self.runs: return
        E, T, K = [], [], []
        for i, (k, q) in enumerate(self.runs):
            for a, b in ((0, min(4, len(q) - 1)), (-1, -min(5, len(q)))): t = q[a] - q[b]; E.append(q[a]); T.append(t / (np.linalg.norm(t) + 1e-9)); K.append(k)
        E, T = np.array(E), np.array(T); n = len(self.gates)
        if self.c is not None:
            c = self.c; _, j = self.M.side_rows_tree()[1].query(E); sid, r = c['sid'][j], c['six'][j].astype(int); near = {}
            for i in range(len(E)):
                st = self.st[sid[i]]; la = float((E[i] - st['q'][r[i]]) @ st['lf'][r[i]]); w = float((st['wl'] if la > 0 else st['wr'])[r[i]])
                if w < abs(la) < w + 2.6: near.setdefault(int(sid[i]), []).append((float(st['sl'][r[i]]), la > 0, int(r[i])))
            for k, v in near.items():
                for s, left, a in v:
                    o = [(abs(s - s2), b) for s2, l2, b in v if left and not l2 and abs(s - s2) < 3.0]
                    if o: self.drive(self.st[k], (a + min(o)[1]) // 2)
        self.count('gates at drives', len(self.gates) - n); n = len(self.gates)
        for a, b in sorted(cKDTree(E).query_pairs(6.9), key=lambda p: np.linalg.norm(E[p[0]] - E[p[1]])):
            v = E[b] - E[a]; ln = np.linalg.norm(v); m = (E[a] + E[b]) / 2
            if ln < 1.35 or 1.9 < ln < 3.0 or K[a] in ('retain', 'dry') or K[b] in ('retain', 'dry'): continue
            v = v / ln
            if max(T[a] @ v, -T[b] @ v) < 0.93 or min(T[a] @ v, -T[b] @ v) < -0.3 or self.near(m[None])[0] > 9 or self.clear(E[a] + (E[b] - E[a]) * np.linspace(0, 1, 7)[:, None]).min() < 0.3 or self.W.off_house(m[None])[0] < 1.0: continue
            h = self.house(m, 30.0)
            if h is None or np.ptp(self.M.terrain_h(*np.array([E[a], m, E[b]]).T)) > 0.6: continue
            f = np.array([-v[1], v[0]]); _, jr = self.kr.query(m); to = self.kr.data[jr] - m; to = to / (np.linalg.norm(to) + 1e-9)
            if abs(to @ f) < 0.8: continue          # (a gap between two gardens)
            f = -f if to @ f > 0 else f; self.gate(m, v, f, *((ln - 0.44, None) if ln > 2.9 else (0.0, ln - 0.4)))
        self.count('gates in gaps', len(self.gates) - n)

    def settle(self):
        """no crumbs left standing alone, and a retaining wall only where it holds something"""
        M = self.M; out = []; ends = np.array([q[i] for _, q in self.runs for i in (0, -1)] + [g['c'] + g['r'] * g[s] for g in self.gates for s in ('x0', 'x1')]).reshape(-1, 2); own = np.array([i for i in range(len(self.runs)) for _ in (0, 1)] + [-1] * 2 * len(self.gates)); kd = cKDTree(ends) if len(ends) else None
        for i, (k, q) in enumerate(self.runs):
            ln = _arc(q)[-1]
            if ln < 6:
                tied = [any(own[j] != i for j in kd.query_ball_point(e, 1.2)) or self.W.off_house(e[None])[0] < 1.2 for e in q[[0, -1]]]
                if not any(tied) or ln < 1.6 and not all(tied): self.count('crumbs left out'); continue
            if k == 'retain':
                t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; nr = np.c_[t[:, 1], -t[:, 0]]; a, b = (M.terrain_h(*(q + nr * o).T) for o in (1.6, -1.6))
                if np.median(np.abs(a - b)) < 0.55:          # level ground: the wall of a garden, or nothing worth drawing
                    if self.kh is None or np.median(self.kh.query(q)[0]) > 25: self.count('level walls left out'); continue
                    k = 'wall'
            out.append([k, q])
        self.runs = out

    def mapped(self):
        """gates that OpenStreetMap has: on a fence of ours or across a private drive; never on a public road"""
        P = np.concatenate([q for _, q in self.runs]) if self.runs else np.zeros((1, 2)) + 1e9; kd = cKDTree(P); own = np.concatenate([np.full(len(q), i) for i, (_, q) in enumerate(self.runs)]) if self.runs else None
        for c, d, b in self.points:
            if self.near(c[None])[0] > REACH or self.W.off_house(c[None])[0] < 0.4: continue
            if self.c is not None:
                e, j = self.M.side_rows_tree()[1].query(c); st = self.st[self.c['sid'][j]]; r = int(self.c['six'][j])
                if e < max(st['wl'][r], st['wr'][r]) + 0.4:
                    t = self.M.WAYS.get(str(st['wid'][r]), {}).get('tags', {}); n = len(self.gates)
                    if t.get('highway') == 'service' and st['mname'] != 'rail' and st['e5'][:, r].min() > 1.0 and st['wl'][r] + st['wr'][r] < 6.5: w = float(st['wl'][r] + st['wr'][r]); lf = st['lf'][r]; self.gate(st['q'][r] + lf * (st['wl'][r] - st['wr'][r]) / 2, lf, st['tg'][r], w + 0.35, None, True if t.get('service') != 'driveway' and t.get('access') not in ('private', 'no') else None, True, 'lift' if b == 'lift_gate' else None)
                    if len(self.gates) > n: self.count('mapped gates')
                    continue
            if self.clear(c[None])[0] < 0.4: continue
            if d is None:
                e, j = kd.query(c)
                if e > 1.5: continue
                q = self.runs[own[j]][1]; j -= int(np.searchsorted(own, own[j])); d = q[min(j + 3, len(q) - 1)] - q[max(j - 3, 0)]; c = q[j]; w = 3.4 if self.near(c[None])[0] < 8 else 1.1
            else: w = min(np.linalg.norm(d) - 0.35, 6.5)
            ln = np.linalg.norm(d)
            if ln < 0.3: continue
            d = d / ln; f = np.array([-d[1], d[0]]); h = self.house(c); _, jr = self.kr.query(c); to = self.kr.data[jr] - c; f = f * (-1 if f @ (h - c if h is not None else -to) < 0 else 1); x = c + d * np.array([[-w / 2 - .4], [0], [w / 2 + .4]])
            if self.clear(x).min() < 0.3: continue
            if self.gate(c, d, f, *((w, None) if w > 1.8 else (0.0, max(w, 0.9)))): self.count('mapped gates')

    def cut(self):
        """the fences stop at the pillars of the gates"""
        for g in self.gates:
            r, f = g['r'], g['f']; a = g['w'] / 2 + 0.22 if g['w'] else -0.2; g['x1'] = a; b = -a - (g['walk'] + 0.42 if g['walk'] and g['w'] else 0)
            if not g['w']: b = -g['walk'] / 2 - 0.2; g['x1'] = a = g['walk'] / 2 + 0.2
            if g['walk'] and g['w']: s = g['walk'] / 2 + 0.2; g['c'] = g['c'] + r * s
            g['x0'] = b; g['ends'] = []
        if not self.gates: return
        kd = cKDTree([g['c'] for g in self.gates]); out = []
        for k, q in self.runs:
            keep = np.ones(len(q), bool); hit = [g for g in {j for l in kd.query_ball_point(q[::4], 9.0) for j in l}]; tie = {}
            for j in hit:
                g = self.gates[j]; v = q - g['c']; x, y = v @ g['r'], v @ g['f']; ins = (x > g['x0'] - 0.05) & (x < g['x1'] + 0.05) & (np.abs(y) < 1.3); keep &= ~ins
                for i in range(len(q)):          # the first point outside: tied to the pillar when it is close to it
                    if keep[i] and not ins[i] and ((i and ins[i - 1]) or (i + 1 < len(q) and ins[i + 1]) or i in (0, len(q) - 1)):
                        for s in ('x0', 'x1'):
                            p = g['c'] + g['r'] * g[s]
                            if np.linalg.norm(q[i] - p) < 2.6 and (x[i] - g[s]) * (1 if s == 'x1' else -1) > -0.1 and (g['road'] or abs(y[i]) < 0.6): tie.setdefault(i, []).append((np.linalg.norm(q[i] - p), p))
            for a, b in _runs(keep):
                s = [q[a:b]]
                if a in tie: s.insert(0, min(tie[a], key=lambda t: t[0])[1][None])
                if b - 1 in tie and b - 1 != a: s.append(min(tie[b - 1], key=lambda t: t[0])[1][None])
                s = np.concatenate(s)
                if len(s) > 1 and _arc(s)[-1] > 0.6: out.append([k, s])
        self.runs = out

    # ---- where nothing is mapped
    def guess(self, L, zone_veneto):
        """a fence between house and road, along the road: only for the houses close to a residential road with nothing mapped around"""
        M = self.M
        if self.kh is None or zone_veneto: return []
        P = [_dense(p, 8.0) for _, _, p in L]; P = [p for p in P if p is not None]; kd = cKDTree(np.concatenate(P)) if P else None; out = []; rows = {}
        roads = [r for r in [self.W.course] + self.W.sides if len(r.s) > 5]
        ok = [np.array([M.COURSE_TAGS[i].get('highway') if r.strip is None else M.WAYS.get(str(r.strip['wid'][i]), {}).get('tags', {}).get('highway') for i in range(len(r.s))]) for r in roads]
        Q = np.concatenate([r.q for r in roads]); I = np.concatenate([np.full(len(r.s), i) for i, r in enumerate(roads)]); J = np.concatenate([np.arange(len(r.s)) for r in roads]); K = np.isin(np.concatenate(ok), ('residential', 'living_street', 'unclassified')); T = cKDTree(Q)
        for k, h in enumerate(M.HOUSES):
            if h['fam'] != 'house' or h['area'] < 60 or h['area'] > 420 or h['dd'][0] > 170 or kd is not None and kd.query(h['cen'])[0] < 150: continue
            d, j = T.query(h['poly']); v = int(d.argmin()); j = int(j[v]); r = roads[I[j]]; i = J[j]; sd = 1 if (h['cen'] - r.q[i]) @ r.lf[i] > 0 else -1; w = float((r.wl if sd > 0 else r.wr)[i])
            if not K[j] or not 3.2 < d[v] - w < 25: continue
            tg = np.array([-r.lf[i][1], r.lf[i][0]]); al = (h['poly'] - r.q[i]) @ tg; g = np.sign(r.s[-1] - r.s[0]) * (1 if (r.q[min(i + 1, len(r.q) - 1)] - r.q[max(i - 1, 0)]) @ tg > 0 else -1); a, b = sorted((r.s[i] + g * al.min(), r.s[i] + g * al.max())); rows.setdefault((int(I[j]), sd), []).append((a, b, k, d[v] - w))
        for (i, sd), H in rows.items():
            H.sort(); r = roads[i]
            for n, (a, b, k, dep) in enumerate(H):
                s0 = max(a - 7, (H[n - 1][1] + a) / 2 + 0.2 if n else -1e9, r.s[0] + 1); s1 = min(b + 7, (H[n + 1][0] + b) / 2 - 0.2 if n + 1 < len(H) else 1e9, r.s[-1] - 1)
                if s1 - s0 < 7: continue
                x = np.linspace(s0, s1, max(3, int((s1 - s0) / 2))); st = r.strip; pw = np.interp(x, r.s, st['pl' if sd > 0 else 'pr']) if st is not None and 'pl' in st else np.zeros(len(x)); q = r.at(x, sd, 1.0)[0]; lf = -r.at(x, sd, 1.0)[2]; q = q + lf * (np.maximum(pw.max() - 0.45, 0) + 0.0); back = min(dep - 1.0, 9.0) if dep > 4 else 0; ln = [q[0] + lf[0] * back] * int(back > 2) + list(q) + [q[-1] + lf[-1] * back] * int(back > 2); u = hash_(M.HOUSES[k]['wid']) * 40503 % 65536 / 65536; out.append((2, 'fence' if u < 0.45 else 'wall' if u < 0.85 else 'hedge', np.array(ln)))
        self.count('plausible fences', len(out)); return out


# ================================================================== geometry
class Soup:
    def __init__(self): self.P, self.N, self.U, self.I, self.n = [], [], [], [], 0

    def quads(self, P, N, U):
        """P (k, 4, 3) corners in order, N (k, 3), U (k, 4, 2)"""
        P = np.asarray(P, float).reshape(-1, 4, 3); k = len(P); N = np.broadcast_to(np.asarray(N, float), (k, 3)); f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); bad = (f * N).sum(1) < 0; I = np.arange(k)[:, None] * 4 + np.where(bad[:, None], [[0, 2, 1, 0, 3, 2]], [[0, 1, 2, 0, 2, 3]])
        self.P.append(P.reshape(-1, 3)); self.N.append(np.repeat(N, 4, 0)); self.U.append(np.broadcast_to(np.asarray(U, float), (k, 4, 2)).reshape(-1, 2)); self.I.append(I.ravel() + self.n); self.n += 4 * k

    def strip(self, A, B, nr, u, va, vb):
        """band between the lines A and B (n, 3): va / vb = v at A and at B"""
        n = len(A); P = np.empty((2 * n, 3)); P[::2], P[1::2] = A, B; nr = np.broadcast_to(np.asarray(nr, float), (n, 3)); U = np.empty((2 * n, 2)); U[::2, 0] = U[1::2, 0] = u; U[::2, 1], U[1::2, 1] = va, vb
        j = np.arange(n - 1)[:, None] * 2; t = j + np.array([[0, 1, 3]]), j + np.array([[0, 3, 2]]); f = np.cross(P[t[0][:, 1]] - P[t[0][:, 0]], P[t[0][:, 2]] - P[t[0][:, 0]]); bad = (f * (nr[:-1] + nr[1:])).sum(1) < 0; I = np.concatenate([np.where(bad[:, None], x[:, [0, 2, 1]], x) for x in t]); self.P.append(P); self.N.append(np.repeat(nr, 2, 0)); self.U.append(U); self.I.append(I.ravel() + self.n); self.n += 2 * n

    def box(self, c, r, f, sz, band, bottom=False, t0=0.0, faces='frlbt'):
        """upright block standing on c; r right, f front (level unit vectors), sz = width, height, depth"""
        w, h, d = sz[0] / 2, sz[1], sz[2] / 2; up = np.array([0, 1.0, 0]); Q, N, U = [], [], []; v0, v1 = V(band, t0), V(band, min(1.0, t0 + h / AT[band][2]))
        for k, n, a, la, o in (('f', f, r, w, d), ('b', -f, r, w, d), ('r', r, f, d, w), ('l', -r, f, d, w)):
            if k in faces: Q.append([c + n * o - a * la, c + n * o + a * la, c + n * o + a * la + up * h, c + n * o - a * la + up * h]); N.append(n); U.append([(.1, v1), (.1 + 2 * la / TW, v1), (.1 + 2 * la / TW, v0), (.1, v0)])
        if 't' in faces: Q.append([c + r * w * i + f * d * j + up * h for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); N.append(up); U.append([(.1, v0), (.1 + 2 * w / TW, v0), (.1 + 2 * w / TW, v0 + .004), (.1, v0 + .004)])
        if bottom: Q.append([c + r * w * i + f * d * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); N.append(-up); U.append([(.1, v0)] * 4)
        self.quads(Q, N, U)

    def bit(self, c, r, f, w, h, name):
        """small picture on a face"""
        x0, x1, y0, y1 = BITS[name]; y, hh, m = AT['bits']; up = np.array([0, 1.0, 0]); self.quads([[c - r * w / 2, c + r * w / 2, c + r * w / 2 + up * h, c - r * w / 2 + up * h]], [f], [[(x0 / TW, V('bits', y1 / m)), (x1 / TW, V('bits', y1 / m)), (x1 / TW, V('bits', y0 / m)), (x0 / TW, V('bits', y0 / m))]])

    def arrays(self): return np.concatenate(self.P), np.concatenate(self.N), np.concatenate(self.U), np.concatenate(self.I).astype(np.int64)


class Draw:
    def __init__(self, P):
        self.p, self.M = P, P.M; self.solid, self.thin, self.small, self.phys = Soup(), Soup(), Soup(), P.M.MB(); self.len = {}; self.nodes = [n for n in P.M.NODES_OUT if n.name.startswith(('1GRASS', '1ROAD', '1DIRT', '1PAVE', '1ASPH'))]

    def ground(self, Q):
        """height of what is really built there: verge, pavement or field, not a bridge above"""
        g = self.M.terrain_h(Q[:, 0], Q[:, 1]); y, _ = self.M.tops(self.nodes, lambda m: 0, Q[:, 0], Q[:, 1]); return np.where(np.isfinite(y) & (np.abs(y - g) < 1.0), y, g)

    def styles(self):
        """every run in pieces of one property; ground of all the points at once"""
        R = []; far = 45.0
        for i, (k, q) in enumerate(self.p.runs):
            if self.p.kh is None: R.append((k, q, i, True, None)); continue
            d, j = self.p.kh.query(q); h = self.p.hi[j]; h = np.where(d < far, h, -1); e = np.r_[0, np.where(np.diff(h) != 0)[0] + 1, len(q)]; b = [0]
            for x in e[1:-1]:
                if x - b[-1] > 14 and len(q) - x > 14: b.append(int(x))
            for x, y in zip(b, b[1:] + [len(q) - 1]):
                if y <= x: continue
                m = np.bincount(h[x:y + 1] + 1).argmax() - 1; R.append((k, q[x:y + 1], hash_(self.M.HOUSES[m]['wid']) if m >= 0 else i * 131 + 7, m < 0, m if m >= 0 else None))
        self.R = R; T = []; self.off = [0]
        for k, q, *_ in R: t = np.gradient(q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; T.append(np.c_[t[:, 1], -t[:, 0]]); self.off.append(self.off[-1] + len(q))
        if not R: return
        self.nr = T; P = np.concatenate([r[1] for r in R]); N = np.concatenate(T); self.g = np.stack([self.ground(P + N * o) for o in (0.0, 0.26, -0.26)]); self.e = self.p.near(P)

    def draw(self):
        for i, (k, q, h, far, m) in enumerate(self.R):
            s = slice(self.off[i], self.off[i + 1]); base, top, _ = look(k, h, far)
            if k == 'wall' and base[1] > 1.2 and _arc(q)[-1] < 12: base, top, _ = LOOK['wall'][0 if base[0] == 'white' else 2]          # a high wall only where it is long
            self.run(k, q, self.nr[i], self.g[:, s], self.e[s], base, top, h)
        for g in self.p.gates: self.gate(g)

    def run(self, k, q, n, g, e, base, top, h):
        L = _arc(q); y = g[0].copy(); lo = g.min(0) - 0.30; hi = g.max(0)
        if len(q) > 8: w = np.ones(5) / 5; ys = np.convolve(np.pad(y, 2, 'edge'), w, 'valid'); y = np.maximum(ys, hi - 0.12)          # the top follows the slope, without the small bumps
        else: y = np.maximum(y, hi - 0.12)
        P3 = np.c_[q[:, 0], y, q[:, 1]]; j = self.M._thin(np.stack([P3, np.c_[q[:, 0], g[0], q[:, 1]]], 1), 0.05); fl = lambda v: np.c_[v[:, 0], np.zeros(len(v)), v[:, 1]]; P, N, u = P3[j], fl(n[j]), L[j] / TW + (h % 7) * 0.13; lo = np.array([lo[a:b + 1].min() for a, b in zip(np.maximum(np.r_[0, j[:-1]], 0), np.r_[j[1:], j[-1]])]); up = np.array([0, 1.0, 0]); close = e.min() < 26; name = base[0] if base else top[0]; self.len[name] = self.len.get(name, 0) + L[-1]
        if base:
            b, bh, th = base; S = self.solid
            if b == 'hedge':          # a little thicker and thinner along its way, narrower at the top, loose twigs on it
                j = np.unique(np.r_[j, np.arange(0, len(q), 5)]) if close else j; P, N, u = P3[j], fl(n[j]), L[j] / TW; a = L[j] + h % 50; dh = 0.08 * np.sin(a * 0.9) + 0.06 * np.sin(a * 2.3); T = P + up * (bh + dh)[:, None]; hw = th / 2 * (1 + 0.12 * np.sin(a * 1.3)); bt = P * [1, 0, 1] + up * (g[:, j].min(0) - 0.15)[:, None]
                for sg in (1, -1): S.strip(T + N * (hw * 0.78 * sg)[:, None], bt + N * (hw * sg)[:, None], N * sg * 0.95 + up * 0.3, u, V('hedge', 0.02), V('hedge', 0.99))
                S.strip(T + N * (hw * 0.78)[:, None], T - N * (hw * 0.78)[:, None], up, u, V('hedge', 0.05), V('hedge', 0.35))
                if close:
                    for sg in (1, -1):
                        for z in (1, -1): self.thin.strip(T + N * (hw * 0.72 * sg)[:, None] + up * 0.17 + N * 0.03 * sg, T + N * (hw * 0.80 * sg)[:, None] - up * 0.12, N * z * 0.7 + up * 0.7, u, V('leaves', 0.0), V('leaves', 1.0))
                for e_, i_ in ((0, 1), (-1, -2)): d = (P[e_] - P[i_]) * [1, 0, 1]; d /= np.linalg.norm(d) + 1e-9; S.quads([[T[e_] + N[e_] * hw[e_] * .78, T[e_] - N[e_] * hw[e_] * .78, bt[e_] - N[e_] * hw[e_], bt[e_] + N[e_] * hw[e_]]], [d], [[(0, V('hedge', 0.02)), (.18, V('hedge', 0.02)), (.18, V('hedge', .99)), (0, V('hedge', .99))]])
            else:
                T = P + up * bh; bt = np.c_[P[:, 0], np.minimum(lo, P[:, 1] - 0.2), P[:, 2]]; H = AT[b][2]; v = V(b, np.minimum((T[:, 1] - bt[:, 1]) / H, 1.0)); plain = b in ('stone', 'dry'); c = 0.0 if plain or not close else 0.035
                for sg in (1, -1): S.strip(T + N * th / 2 * sg, bt + N * th / 2 * sg, N * sg, u, V(b, 0.0), v)
                if c:          # coping stone that stands out a little
                    for sg in (1, -1): S.strip(T + N * (th / 2 + c) * sg + up * 0.045, T + N * (th / 2 + c) * sg, N * sg, u, V('cap', .05), V('cap', .2))
                    S.strip(T + N * (th / 2 + c) + up * 0.045, T - N * (th / 2 + c) + up * 0.045, up, u, V('cap', .1), V('cap', .9))
                else: S.strip(T + N * th / 2, T - N * th / 2, up, u, V(b if plain else 'cap', .1), V(b if plain else 'cap', .6))
                for e_, i_ in ((0, 1), (-1, -2)):
                    d = (P[e_] - P[i_]) * [1, 0, 1]; d /= np.linalg.norm(d) + 1e-9; S.quads([[T[e_] + N[e_] * (th / 2 + c) + up * 0.045 * bool(c), T[e_] - N[e_] * (th / 2 + c) + up * 0.045 * bool(c), bt[e_] - N[e_] * (th / 2), bt[e_] + N[e_] * (th / 2)]], [d], [[(0, V(b, 0.0)), (th / TW, V(b, 0.0)), (th / TW, v[e_]), (0, v[e_])]])
        if top:
            b, th = top; y0 = (base[1] if base else -0.1); T = P + up * (y0 + th); B = P + up * (y0 - (0 if base else 0.15))
            for z in (1, -1): self.thin.strip(T, B, N * z, u, V(b, 0.0), V(b, 1.0))
        if e.min() < 9 and L[-1] > 0.8:          # solid only where a car can get
            j = self.M._thin(P3[:, None], 0.15); self.M.wall_prism(self.phys, np.c_[q[j, 0], g[0][j], q[j, 1]], -0.5, min(1.7, (base[1] if base else 0) + (top[1] if top else 0.2)), max(0.24, base[2] * 0.8 if base else 0.2))

    def gate(self, g):
        c, r, f = g['c'], g['r'], g['f']; v3 = lambda a, y=0.0: np.array([a[0], y, a[1]]); R, F = v3(r), v3(f); up = np.array([0, 1.0, 0]); m = None
        if self.p.kh is not None: d, j = self.p.kh.query(c); m = self.M.HOUSES[self.p.hi[j]] if d < 45 else None
        k = 'wall'
        near = [i for i, (_, q, *_) in enumerate(self.R) if len(q) and abs(q[0] - c).max() < 200 and np.linalg.norm(q - c, axis=1).min() < 4.0] if self.R else []; base = top = None; leaf = 'gbars'
        if near: i = near[0]; base, top, leaf = look(self.R[i][0], self.R[i][2], self.R[i][3])
        elif m is not None: base, top, leaf = look('wall', hash_(m['wid']), False)
        farm = near and self.R[near[0]][3] and not g['road']
        if leaf is None: leaf = 'gwood'
        xs = [g['x0'], g['x1']]; w = g['w']; walk = g['walk'] if g['walk'] else 0
        if w and walk: xs = [g['x0'], g['x1'] - w - 0.44, g['x1']]
        P2 = np.array([c + r * x for x in xs]); gy = self.ground(np.concatenate([P2 + f * o for o in (-.2, .2)])).reshape(2, -1); line = c + r * np.linspace(xs[0], xs[-1], 9)[:, None]; yl = self.ground(line); y = max(yl.max(), gy.max()); hw = (base[1] if base and base[0] != 'hedge' else 0.5) + (top[1] if top else 0.0); H = float(np.clip(hw if base is None or base[0] != 'hedge' else 1.5, 1.35, 1.75)); S = self.small
        band = base[0] if base and base[0] not in ('hedge', 'dry') else 'white' if g['u'] < 0.5 else 'stone'; sq = 0.40; post = w < 1.9 and not w or k is None
        for x, p, y0 in zip(xs, P2, gy.min(0)):          # pillars with a cap; a lamp on some
            q = v3(p, y0 - 0.35); h = y + H + 0.12 - q[1]; t = max(0.0, 0.0); S.box(q, R, F, (sq, h, sq), band, faces='frlb') if h < AT[band][2] else self.tall(S, q, R, F, sq, h, band); S.box(q + up * h, R, F, (sq + 0.10, 0.07, sq + 0.10), 'cap', True)
            if g['u'] * 13 % 1 < 0.35 and w: S.box(q + up * (h + 0.07), R, F, (0.16, 0.2, 0.16), 'bits'); [S.bit(q + up * (h + 0.09) + d * 0.082, np.cross(up, d), d, 0.15, 0.17, 'lamp') for d in (R, -R, F, -F)]
        def panel(a, d, L, y0, h, u0, u1, th=0.045):
            """leaf from the hinge a along d"""
            n = np.array([d[2], 0, -d[0]]); y_, hh, _ = AT[leaf]; q = lambda o: [[a + n * o + up * (y0 - a[1]), a + d * L + n * o + up * (y0 - a[1]), a + d * L + n * o + up * (y0 + h - a[1]), a + n * o + up * (y0 + h - a[1])]]; uv = [[(u0, V(leaf, 1)), (u1, V(leaf, 1)), (u1, V(leaf, 0)), (u0, V(leaf, 0))]]; S.quads(q(th / 2), [n], uv); S.quads(q(-th / 2), [-n], uv)
            for z, nr in ((h, up), (0, -up)): S.quads([[a + n * o + d * L * t + up * (y0 + z - a[1]) for t, o in ((0, -th / 2), (1, -th / 2), (1, th / 2), (0, th / 2))]], [nr], [[(.02, V(leaf, .02))] * 4])
            for t, s in ((0, -1), (1, 1)): S.quads([[a + d * L * t + n * o + up * (y0 + z - a[1]) for o, z in ((-th / 2, 0), (th / 2, 0), (th / 2, h), (-th / 2, h))]], [d * s], [[(.02, V(leaf, .02))] * 4])
        y0 = y + 0.05; solid = lambda a, b: self.M.wall_prism(self.phys, np.array([[a[0], y, a[2]], [b[0], y, b[2]]]), -0.4, H, 0.18)
        if w:
            a, b = v3(c + r * (g['x1'] - 0.2)), v3(c + r * (g['x1'] - 0.24 - w)); ln = np.linalg.norm(a - b)
            if g['kind'] == 'lift':          # barrier: a post and a striped arm
                S.box(v3(P2[-1], y - 0.2) - F * 0.35, R, F, (0.3, 1.2, 0.3), 'conc'); d = -R; e = d * ln if not g['open'] else d * ln * 0.2 + up * ln * 0.95; q = v3(P2[-1], y + 0.95) - F * 0.35; x0, x1, t0, t1 = BITS['red']; t = np.array([(x0 / TW, V('bits', t0 / .5)), (x1 / TW, V('bits', t0 / .5)), (x1 / TW, V('bits', t1 / .5)), (x0 / TW, V('bits', t1 / .5))]); o = np.cross(e / np.linalg.norm(e), F) * 0.05
                for z in (1, -1): S.quads([[q - o, q + e - o, q + e + o, q + o]], [F * z], [t])
            elif g['slide'] and self.p.W.off_house((c + r * (g['x1'] + np.array([0.5, ln * 0.6, ln * 0.9]))[:, None]) + f * 0.24).min() > 0.3:          # one leaf that runs behind the wall
                s = R * (ln * 0.88 if g['open'] else 0) + F * 0.24; panel(b + s - R * 0.1, R, ln + 0.2, y0, H - 0.05, 0.0, 1.0)
                if not g['open']: solid(a, b)
            else:
                th = math.radians(86 if g['open'] else 0)
                for q, d in ((a, -R), (b, R)): d2 = d * math.cos(th) + F * math.sin(th); panel(q, d2, ln / 2 - 0.012, y0 if not g['open'] else y0 + 0.02, H - 0.05, 0.0, 0.5)
                if not g['open']: solid(a, b)
        if walk:
            a = v3(c + r * (xs[0] + 0.2)); panel(a, R, walk + 0.02 if w else xs[-1] - xs[0] - 0.4, y0, H - 0.05, 0.0, 0.25); solid(a, a + R * walk)
        if not (w and not walk and g['road']) or m is not None:          # letterbox and bell on the pillar, on the side of the road
            q = v3(P2[min(1, len(P2) - 1)], y) - F * (sq / 2 + 0.01); S.box(q + up * 0.95, R, F, (0.32, 0.30, 0.12), 'bits', True); S.bit(q + up * 0.95 - F * 0.062, R, -F, 0.32, 0.30, 'letter'); S.bit(q + up * 1.30 - F * 0.006, R, -F, 0.12, 0.20, 'phone')
        self.p.count('gates'); self.p.count('of them open', int(bool(g['open']) and bool(w)))

    def tall(self, S, q, R, F, sq, h, band):
        """pillar higher than its band: two pieces"""
        up = np.array([0, 1.0, 0]); a = h - AT[band][2]; S.box(q, R, F, (sq, a, sq), band, faces='frlb', t0=max(0, 1 - a / AT[band][2])); S.box(q + up * a, R, F, (sq, h - a, sq), band, faces='frlb')

    def out(self):
        M = self.M; M.TEX['fences.dds'] = atlas(M); M.mat('fences', 'fences.dds', shader='ksPerPixelAT', at=True, ksAmbient=0.42, ksDiffuse=0.43, ksSpecular=0.04, ksSpecularEXP=20.0, ksAlphaRef=0.4); tri = {}
        for nm, S, size, lod, sh in (('FENCE', self.solid, 225.0, 900.0, True), ('FENCE_RAILS', self.thin, 225.0, 450.0, False), ('FENCE_GATES', self.small, 225.0, 400.0, True)):
            if not S.n: continue
            P, N, U, I = S.arrays(); tri[nm] = len(I) // 3
            for k, (used, inv) in enumerate(M.chunk_by_xy(P, I, size)): M.add_node('%s_%03d' % (nm, k), P[used], N[used], U[used], inv, 'fences', lod_out=lod, cast_shadows=sh)
        if self.phys.nv: M.put_mesh('1WALL_FENCES', self.phys, 'plinth', cast_shadows=False, renderable=False)
        return tri, sum(len(i) for i in self.phys.i) // 3


def build(M, W):
    """W: life.World, that also learns where the fences are (no parked car or people in them)"""
    mode = M.CFG.get('fences', 'auto'); mode = {True: 'auto', False: 'off'}.get(mode, mode)
    if mode == 'off': print('fences: off'); return
    p = os.path.join(M.DATA, 'fences.json'); x = {}
    if os.path.exists(p):
        with open(p, encoding='utf8') as f: x = json.load(f)
    F = Plan(M, W); L = F.lines(x)
    if mode == 'all' or mode == 'auto' and not M.ZONE: L += F.guess(L, bool(x.get('veneto')))
    F.fit(L); F.mapped(); F.openings(); F.entrances(); F.cut(); F.settle()
    if not F.runs and not F.gates: print('fences: none known here'); return
    D = Draw(F); D.styles(); D.draw(); tri, solid = D.out()
    if F.runs: W.book(np.concatenate([q for _, q in F.runs]))
    for g in F.gates: W.book(g['c'] + g['r'] * np.linspace(g['x0'], g['x1'], 9)[:, None] + g['f'] * np.array([-1, 0, 1.0])[:, None, None])
    print('fences: %.1f km (%s); %s; %d triangles (%s), %d invisible ones for the collisions' % (sum(D.len.values()) / 1000, ', '.join('%s %.1f' % (k, v / 1000) for k, v in sorted(D.len.items(), key=lambda q: -q[1])), ', '.join('%d %s' % (v, k) for k, v in F.stat.items()), sum(tri.values()), ', '.join('%s %d' % q for q in tri.items()), solid))
