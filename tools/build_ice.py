"""Ice plaza track generator: a closed drift circuit on a frozen, flat area (e.g. a frozen lake) with snowbanks,
snowy terrain, mountains and the nearby village.
usage: python tools/build_ice.py stages/<id>.json      (config with "type": "ice", "center", "axis_deg", "plaza")"""
import os, sys, json, math, io, struct, shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, distance_transform_edt
from scipy.spatial import cKDTree
from matplotlib.path import Path as MPath
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import WORK as ROOT, APP
import kn5, dds

CFG = json.load(open(next(a for a in sys.argv[1:] if a.endswith('.json')), encoding='utf8'))
TID = CFG['id']
DATA = os.path.join(ROOT, 'data', 'stages', TID)
OUT = os.path.join(ROOT, 'build', 'tracks', TID)
META = json.load(open(os.path.join(DATA, 'meta.json')))
LAT0, LON0 = META['origin']
MX = 111320 * math.cos(math.radians(LAT0)); MY = 110574.0
RNG = np.random.default_rng(11)


def to_xz(la, lo): return (np.asarray(lo) - LON0) * MX, -(np.asarray(la) - LAT0) * MY
def to_ll(X, Z): return LAT0 - np.asarray(Z) / MY, LON0 + np.asarray(X) / MX


# ------------------------------------------------------------------ elevation
from pyproj import Transformer
_T = np.load(os.path.join(DATA, 'tinitaly.npz'))
_TZ = _T['Z'].astype(float); _TZ[_TZ < -1000] = np.nan
_TZ = np.where(np.isnan(_TZ), np.nanmean(_TZ), _TZ)
_TE0, _TN1, _TR = float(_T['E0']), float(_T['N1']), float(_T['res'])
_tr = Transformer.from_crs(4326, 32632, always_xy=True)
_tin = RegularGridInterpolator((-(_TN1 - (np.arange(_TZ.shape[0]) + 0.5) * _TR), _TE0 + (np.arange(_TZ.shape[1]) + 0.5) * _TR), _TZ,
                               bounds_error=False, fill_value=np.nan)
_F = np.load(os.path.join(DATA, 'far.npz'))
_far = RegularGridInterpolator((_F['lats'], _F['lons']), _F['Z'], bounds_error=False, fill_value=None)


def dem(X, Z):
    la, lo = to_ll(X, Z); e, n = _tr.transform(lo, la)
    h = _tin(np.c_[-np.asarray(n), e])
    bad = np.isnan(h)
    if bad.any(): h[bad] = _far(np.c_[np.asarray(la)[bad], np.asarray(lo)[bad]])
    return h


# ------------------------------------------------------------------ plaza frame
CX0, CZ0 = [float(v) for v in to_xz(*CFG['center'])]
th = math.radians(CFG.get('axis_deg', 0))
AU = np.array([math.cos(th), -math.sin(th)])        # long axis (AC x/z)
AV = np.array([-math.sin(th), -math.cos(th)])       # across
PL, PW = CFG.get('plaza', [560, 300]); PL2, PW2 = PL / 2, PW / 2
Y0 = float(np.median(dem(CX0 + np.linspace(-50, 50, 11), CZ0 + np.zeros(11)))) + 0.05      # ice level
print('ice level %.2f m' % Y0)


def uv2xz(u, v): return CX0 + AU[0] * u + AV[0] * v, CZ0 + AU[1] * u + AV[1] * v
def xz2uv(x, z):
    dx, dz = np.asarray(x) - CX0, np.asarray(z) - CZ0
    return dx * AU[0] + dz * AU[1], dx * AV[0] + dz * AV[1]


def in_plaza(u, v, m=0.0, rc=40.0):
    """rounded rectangle (corner radius rc), grown by m"""
    qu = np.maximum(np.abs(u) - (PL2 - rc), 0); qv = np.maximum(np.abs(v) - (PW2 - rc), 0)
    return np.hypot(qu, qv) <= rc + m


# ------------------------------------------------------------------ circuit (original layout, closed loop)
CTRL = np.array([(-170, -105), (-60, -110), (60, -100), (170, -105), (225, -85), (245, -40), (240, 20), (215, 70), (170, 100),
                 (110, 105), (60, 80), (25, 30), (-15, 15), (-55, 40), (-90, 90), (-140, 105), (-200, 95), (-235, 55),
                 (-245, 0), (-235, -60), (-210, -95)], float)
CTRL[:, 0] *= PL / 560.0; CTRL[:, 1] *= PW / 300.0
HW = 6.0                       # half width of the cleared ice lane
BANK_W, BANK_H = 3.2, 0.9      # snowbank width / height


def catmull_closed(P, n_per=60):
    out = []
    N = len(P)
    for i in range(N):
        p0, p1, p2, p3 = P[(i - 1) % N], P[i], P[(i + 1) % N], P[(i + 2) % N]
        for t in np.linspace(0, 1, n_per, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    return np.array(out)


dense = catmull_closed(CTRL)
seg = np.linalg.norm(np.diff(np.r_[dense, dense[:1]], axis=0), axis=1); L_ = np.r_[0, np.cumsum(seg)]
LAP = L_[-1]
S = np.arange(0, LAP, 2.0); NS = len(S)
loop = np.r_[dense, dense[:1]]
U = np.interp(S, L_, loop[:, 0]); V = np.interp(S, L_, loop[:, 1])
U = gaussian_filter1d(U, 2, mode='wrap'); V = gaussian_filter1d(V, 2, mode='wrap')
CX, CZ = uv2xz(U, V)
T = np.c_[np.roll(CX, -1) - np.roll(CX, 1), np.roll(CZ, -1) - np.roll(CZ, 1)]; T /= np.linalg.norm(T, axis=1, keepdims=True)
LEFT = np.c_[-T[:, 1], T[:, 0]]
hd = np.unwrap(np.arctan2(T[:, 1], T[:, 0])); KAPPA = np.gradient(hd) / 2.0
KAPPA = np.where(np.abs(KAPPA) > np.pi, 0, KAPPA)
print('lap %.0f m, min radius %.1f m' % (LAP, 1 / max(np.abs(KAPPA).max(), 1e-6)))
# legs must stay apart (lane + two banks + gap)
_kd = cKDTree(np.c_[CX, CZ])
_close = 0
for i in range(NS):
    for j in _kd.query_ball_point([CX[i], CZ[i]], 2 * (HW + BANK_W) + 4):
        d_ = min(abs(i - j), NS - abs(i - j))
        if d_ * 2.0 > 60: _close += 1
assert _close == 0, 'circuit legs too close (%d)' % _close
assert in_plaza(U, V, m=-(HW + BANK_W + 4)).all(), 'circuit leaves the plaza'


# ------------------------------------------------------------------ mesh helpers
NODES = []; MATS = {}; TEX = {}


class MB:
    def __init__(self): self.p, self.n, self.uv, self.i, self.nv = [], [], [], [], 0
    def add(self, P, N, UV, I):
        P = np.asarray(P, np.float32); self.p.append(P); self.n.append(np.asarray(N, np.float32)); self.uv.append(np.asarray(UV, np.float32))
        self.i.append(np.asarray(I, np.int64) + self.nv); self.nv += len(P)


def orient_up(P, I):
    t = np.asarray(I).reshape(-1, 3).copy(); fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    t[fn[:, 1] < 0] = t[fn[:, 1] < 0][:, [0, 2, 1]]; return t.reshape(-1)


def facing(P, I, want):
    t = np.asarray(I).reshape(-1, 3).copy(); fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    bad = np.sum(fn * want, 1) < 0; t[bad] = t[bad][:, [0, 2, 1]]; return t.reshape(-1)


def vnormals(P, I):
    N = np.zeros_like(P, dtype=np.float64); t = np.asarray(I).reshape(-1, 3)
    fn = np.cross(P[t[:, 1]] - P[t[:, 0]], P[t[:, 2]] - P[t[:, 0]])
    for k in range(3): np.add.at(N, t[:, k], fn)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    return np.where(ln < 1e-12, [0, 1.0, 0], N / np.maximum(ln, 1e-12)).astype(np.float32)


def strip(nu, nv):
    a = np.arange(nu - 1)[:, None]; b = np.arange(nv - 1)[None, :]
    p00 = a * nv + b; p01 = p00 + 1; p10 = p00 + nv; p11 = p10 + 1
    return np.stack([p00, p01, p10, p10, p01, p11], -1).reshape(-1)


def emit(name, P, N, UV, I, mat, tile=300.0, **kw):
    """add a mesh, split in spatial tiles (AC culls by bounding sphere, uint16 indices)"""
    P = np.asarray(P, np.float32); I = np.asarray(I).reshape(-1, 3)
    if not len(I): return
    c = P[I].mean(1); key = np.floor(c[:, 0] / tile).astype(int) * 100000 + np.floor(c[:, 2] / tile).astype(int)
    k = 0
    for kk in np.unique(key):
        sel = I[key == kk]
        for part in np.array_split(sel, max(1, int(math.ceil(len(sel) * 3 / 60000)))):
            used, inv = np.unique(part.reshape(-1), return_inverse=True)
            NODES.append(kn5.Node('%s_%03d' % (name, k), mesh=kn5.Mesh(P[used], np.asarray(N)[used], np.asarray(UV)[used], inv.astype(np.uint32), mat, **kw)))
            k += 1


def emit_mb(name, mb, mat, **kw):
    if mb.nv: emit(name, np.concatenate(mb.p), np.concatenate(mb.n), np.concatenate(mb.uv), np.concatenate(mb.i), mat, **kw)


def mat(name, tex, shader='ksPerPixel', at=False, **props):
    p = {'ksAmbient': 0.45, 'ksDiffuse': 0.45, 'ksSpecular': 0.0, 'ksSpecularEXP': 10.0, 'ksEmissive': (0, 0, 0), 'ksAlphaRef': 0.0}
    p.update(props); MATS[name] = kn5.Material(name, shader, p, {'txDiffuse': tex}, alphatest=at)


# ------------------------------------------------------------------ textures (procedural)
def noise(size, beta, seed):
    r = np.random.default_rng(seed); f = np.fft.fftfreq(size); fx, fy = np.meshgrid(f, f); fr = np.sqrt(fx ** 2 + fy ** 2); fr[0, 0] = 1
    n = np.real(np.fft.ifft2((r.normal(size=(size, size)) + 1j * r.normal(size=(size, size))) / fr ** beta)); return (n - n.mean()) / (n.std() + 1e-9)


def rgba(a, alpha=255):
    a = np.clip(a, 0, 255).astype(np.uint8)
    return np.dstack([a, np.full(a.shape[:2], alpha, np.uint8)])


def tex_snow(base, seed, var=7.0, blue=1.0):
    n = noise(512, 1.3, seed) * var + noise(512, 0.6, seed + 1) * 2.5
    a = np.stack([base[0] + n, base[1] + n, base[2] + n * blue], -1)
    return dds.encode(rgba(a))


def tex_ice_lane():
    s = 512; n = noise(s, 1.2, 5)
    a = np.stack([168 + n * 6, 188 + n * 6, 203 + n * 6], -1)
    x = np.arange(s)[None, :] / s
    for c, w, k in ((0.3, 0.05, 28), (0.7, 0.05, 28), (0.5, 0.12, 12)):      # polished, darker driving lines
        a -= (np.exp(-((x - c) / w) ** 2) * k)[..., None] * np.array([1.0, 0.9, 0.7])
    edge = np.clip(1 - np.minimum(x, 1 - x) / 0.07, 0, 1)                      # loose snow at the lane edges
    a = a * (1 - edge[..., None]) + np.array([238, 242, 248]) * edge[..., None]
    sc = (np.abs(noise(s, 2.2, 9)) > 2.2) * 25                                 # scratches
    a += sc[..., None]
    return dds.encode(rgba(a))


def tex_ice_plaza():
    s = 1024; n = noise(s, 1.7, 21); c = (np.abs(noise(s, 2.1, 22)) < 0.02) * 14
    a = np.stack([212 + n * 3 + c, 226 + n * 3 + c, 236 + n * 2.5 + c], -1)
    frost = np.clip(noise(s, 2.4, 23) * 0.25 + 0.3, 0, 1)[..., None]           # only fine frost: no large blotches that show the tiling
    a = a * (1 - frost * 0.35) + np.array([240, 244, 250]) * frost * 0.35
    return dds.encode(rgba(a))


def tex_rock():
    n = noise(512, 1.6, 31); w = np.clip(noise(512, 1.2, 32) * 0.6 + 0.2, 0, 1)[..., None]
    a = np.stack([100 + n * 14, 100 + n * 14, 106 + n * 14], -1)
    return dds.encode(rgba(a * (1 - w) + np.array([235, 238, 245]) * w))


def tex_facade(wall, seed, wood=False):
    W_, H_ = 256, 256; n = noise(256, 1.4, seed)
    a = np.stack([wall[0] + n * 6, wall[1] + n * 6, wall[2] + n * 6], -1)
    if wood:
        y = np.arange(H_)[:, None] % 16; a = a - (y < 2)[..., None] * 25
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for wx in (40, 152):                       # two windows per 4 m module, balcony rail
        d.rectangle([wx, 70, wx + 64, 170], fill=(50, 45, 40)); d.rectangle([wx + 4, 74, wx + 60, 166], fill=(70, 95, 120))
        d.line([wx + 32, 74, wx + 32, 166], fill=(230, 230, 225), width=4); d.line([wx + 4, 120, wx + 60, 120], fill=(230, 230, 225), width=4)
        d.rectangle([wx - 14, 70, wx - 2, 170], fill=(110, 50, 30)); d.rectangle([wx + 66, 70, wx + 78, 170], fill=(110, 50, 30))
    return dds.encode(np.dstack([np.asarray(im), np.full((H_, W_), 255, np.uint8)]))


def tex_banner(text, sub):
    im = Image.new('RGBA', (2048, 256), (20, 60, 140, 255)); d = ImageDraw.Draw(im)
    try: fb = ImageFont.truetype('arialbd.ttf', 130); fs = ImageFont.truetype('arialbd.ttf', 56)
    except Exception: fb = fs = ImageFont.load_default()
    d.rectangle([0, 0, 2048, 16], fill=(250, 200, 0, 255)); d.rectangle([0, 240, 2048, 256], fill=(250, 200, 0, 255))
    d.text((1024, 112), text, fill=(255, 255, 255, 255), font=fb, anchor='mm'); d.text((1024, 202), sub, fill=(250, 200, 0, 255), font=fs, anchor='mm')
    return dds.encode(np.asarray(im))


def tex_far():
    meta = json.load(open(os.path.join(DATA, 's2_mosaic.json')))
    im = Image.open(os.path.join(DATA, 's2_mosaic.jpg')).convert('RGB').resize((2048, 2048), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    lum = a.mean(-1, keepdims=True)
    forest = np.clip((70 - lum) / 40, 0, 1)                      # dark = conifers: stay dark green-grey
    snow = np.array([236, 240, 247], np.float32)
    out = snow * (1 - forest * 0.75) + (a * 0.7 + np.array([10, 14, 18])) * forest * 0.75
    out = out * (0.86 + 0.14 * lum / 255.0)                      # keep the relief shading
    return dds.encode(rgba(out)), meta


TEX['snow.dds'] = tex_snow((236, 240, 247), 1)
TEX['snow_lake.dds'] = tex_snow((228, 236, 246), 2, var=5)
def tex_bank():
    h, w = 512, 256; n = noise(512, 1.3, 3)[:, :w] * 7 + noise(512, 0.7, 4)[:, :w] * 2
    x = np.arange(w)[None, :] / (w - 1)                                  # 0 = lane side foot, 1 = outer foot
    spray = np.exp(-(x / 0.22) ** 2) * (0.55 + 0.45 * np.clip(noise(512, 1.0, 5)[:, :w], -1, 1))
    shade = np.exp(-((1 - x) / 0.18) ** 2) * 0.6 + np.exp(-(x / 0.12) ** 2) * 0.3
    base = np.stack([246 + n, 248 + n, 252 + n], -1)
    base = base * (1 - shade[..., None] * 0.12) - shade[..., None] * np.array([18, 10, 0])
    base = base * (1 - spray[..., None] * 0.22) + np.array([150, 150, 148]) * spray[..., None] * 0.22
    return dds.encode(rgba(base))


def tex_road_snow():
    s_ = 512; n = noise(s_, 1.2, 71); x = np.arange(s_)[None, :] / s_
    a = np.stack([98 + n * 8, 100 + n * 8, 104 + n * 8], -1)
    tracks = np.exp(-((x - 0.27) / 0.07) ** 2) + np.exp(-((x - 0.73) / 0.07) ** 2)
    cover = np.clip(0.75 - tracks * 0.9 + noise(s_, 1.6, 72) * 0.25, 0, 1)            # packed snow between the wheel tracks
    edge = np.clip(1 - np.minimum(x, 1 - x) / 0.12, 0, 1)
    cover = np.maximum(cover, edge)
    a = a * (1 - cover[..., None]) + np.array([228, 232, 238]) * cover[..., None]
    return dds.encode(rgba(a))


def tex_board(txt, sub, bg, fg):
    im = Image.new('RGBA', (1024, 256), bg + (255,)); d = ImageDraw.Draw(im)
    try: fb = ImageFont.truetype('arialbd.ttf', 120); fs = ImageFont.truetype('arialbd.ttf', 44)
    except Exception: fb = fs = ImageFont.load_default()
    d.text((512, 105), txt, fill=fg + (255,), font=fb, anchor='mm'); d.text((512, 205), sub, fill=fg + (255,), font=fs, anchor='mm')
    return dds.encode(np.asarray(im))


TEX['snowbank.dds'] = tex_bank()
TEX['road_snow.dds'] = tex_road_snow()
TEX['board0.dds'] = tex_board('LIVIGNO ICE', 'LAGO DI LIVIGNO  -  1795 m', (20, 60, 140), (255, 255, 255))
TEX['board1.dds'] = tex_board('ICE DRIVING', 'NEVE BATTUTA  -  GOMME CHIODATE', (230, 230, 235), (20, 60, 140))
TEX['board2.dds'] = tex_board('DRIFT ZONE', 'AC STAGE BUILDER', (240, 120, 20), (255, 255, 255))
TEX['marker.dds'] = dds.encode(rgba(np.repeat(np.repeat(np.array([[[245, 120, 20]], [[245, 120, 20]], [[245, 120, 20]], [[20, 20, 20]]], float), 16, 0), 4, 1)))
TEX['lamp.dds'] = dds.solid((250, 248, 230))
TEX['ice_lane.dds'] = tex_ice_lane()
TEX['ice_plaza.dds'] = tex_ice_plaza()
TEX['rock.dds'] = tex_rock()


def tex_conifers():
    """the spruces of the tree atlas with fresh snow lying on the branches: (texture, [(u0, v0, u1, v1, width / height)])"""
    A = Image.open(os.path.join(APP, 'assets', 'tree_atlas.webp')).convert('RGBA'); J = [q for q in json.load(open(os.path.join(APP, 'assets', 'tree_atlas.json'))) if q['kind'] == 'conifer'][:5]
    W_, H_ = 2048, 1024; o = Image.new('RGBA', (W_, H_)); R = []; x = 6
    for q in J:
        im = A.crop((round(q['uv'][0] * A.width), round(q['uv'][1] * A.height), round(q['uv'][2] * A.width), round(q['uv'][3] * A.height))); w = min(int(1000 * q['asp'] * 0.72), 396); im = im.resize((w, 1000), Image.LANCZOS)
        a = np.asarray(im).astype(np.float32); al = a[..., 3] / 255; up = np.zeros_like(al)
        for d, k in ((3, 0.5), (7, 0.5), (12, 0.35)): up[d:] += k * np.clip(al[d:] - al[:-d], 0, 1)          # upper side of every branch
        n_ = noise(1024, 1.1, 91)[:1000, :w]; cov = np.clip(gaussian_filter(up, 1.6) * 1.9 + gaussian_filter(al, 9) * 0.34 + n_ * 0.16 - 0.10, 0, 0.94)[..., None]
        a[..., :3] = a[..., :3] * 0.72 * (1 - cov) + np.array([236, 240, 247], np.float32) * (0.90 + 0.08 * n_[..., None]) * cov; o.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (x, 12)); R.append((x / W_, 12 / H_, (x + w) / W_, 1012 / H_, w / 1000)); x += w + 12
    b = np.asarray(o).copy(); m = b[..., 3] < 60; b[m, :3] = (120, 130, 128); return dds.encode(b, alpha_coverage=0.2), R          # (no dark halo)


TEX['conifer.dds'], CONIFERS = tex_conifers()
TEX['trunk.dds'] = dds.solid((70, 50, 38))
TEX['roof.dds'] = tex_snow((246, 247, 250), 51, var=5)
TEX['facade0.dds'] = tex_facade((150, 100, 60), 61, wood=True)
TEX['facade1.dds'] = tex_facade((225, 215, 190), 62)
TEX['facade2.dds'] = tex_facade((235, 230, 220), 63)
TEX['plinth.dds'] = dds.solid((120, 118, 112))
TEX['cone.dds'] = dds.solid((240, 110, 20))
TEX['banner.dds'] = tex_banner(CFG['banner'], CFG.get('subtitle', ''))
TEX['post.dds'] = dds.solid((60, 62, 66))
TEX['line.dds'] = dds.solid((40, 90, 200))
TEX['far.dds'], S2META = tex_far()
mat('snow', 'snow.dds', ksAmbient=0.48, ksDiffuse=0.42)
mat('snow_lake', 'snow_lake.dds', ksAmbient=0.48, ksDiffuse=0.42, ksSpecular=0.15, ksSpecularEXP=30.0)
mat('snowbank', 'snowbank.dds', ksAmbient=0.5, ksDiffuse=0.42)
mat('road_snow', 'road_snow.dds', ksAmbient=0.45, ksDiffuse=0.42, ksSpecular=0.2, ksSpecularEXP=40.0)
for k in range(3): mat('board%d' % k, 'board%d.dds' % k, ksAmbient=0.5, ksDiffuse=0.45)
mat('marker', 'marker.dds', ksAmbient=0.55, ksDiffuse=0.5)
mat('lamp', 'lamp.dds', ksAmbient=0.6, ksDiffuse=0.4, ksEmissive=(1.5, 1.5, 1.3))
mat('ice_lane', 'ice_lane.dds', ksAmbient=0.42, ksDiffuse=0.4, ksSpecular=0.55, ksSpecularEXP=80.0)
mat('ice_plaza', 'ice_plaza.dds', ksAmbient=0.44, ksDiffuse=0.4, ksSpecular=0.45, ksSpecularEXP=60.0)
mat('rock', 'rock.dds', ksAmbient=0.42, ksDiffuse=0.45)
mat('conifer', 'conifer.dds', shader='ksTree', at=True, ksAmbient=0.42, ksDiffuse=0.24, ksSpecularEXP=20.0, ksAlphaRef=0.2)
mat('trunk', 'trunk.dds')
mat('roof', 'roof.dds', ksAmbient=0.5, ksDiffuse=0.42)
for k in range(3): mat('facade%d' % k, 'facade%d.dds' % k, ksAmbient=0.42, ksDiffuse=0.45)
mat('plinth', 'plinth.dds')
mat('cone', 'cone.dds', ksAmbient=0.5, ksDiffuse=0.5)
mat('banner', 'banner.dds', ksAmbient=0.5, ksDiffuse=0.45)
mat('post', 'post.dds')
mat('line', 'line.dds', ksAmbient=0.5, ksDiffuse=0.5)
mat('far', 'far.dds', ksAmbient=0.5, ksDiffuse=0.4)


# ------------------------------------------------------------------ roads (OSM, snowy) + entrance to the plaza
R_DET = 1700.0
osm = json.load(open(os.path.join(DATA, 'osm_all.json')))
NODES_OSM = {int(k): v for k, v in osm['nodes'].items()}
RCLASS = {'primary': 4.0, 'secondary': 3.6, 'tertiary': 3.2, 'unclassified': 2.8, 'residential': 2.7, 'service': 2.2, 'track': 2.0}
ROADS = []          # dicts: xz (n,2), y (n,), hw, name


def resample(pts, step=2.0):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if L[-1] < step: return pts
    s_ = np.arange(0, L[-1], step); return np.c_[np.interp(s_, L, pts[:, 0]), np.interp(s_, L, pts[:, 1])]


def road_profile(q):
    y = dem(q[:, 0], q[:, 1])
    return gaussian_filter1d(y, 4, mode='nearest') if len(y) > 4 else y


for wid, w_ in osm['ways'].items():
    hw_ = RCLASS.get(w_['tags'].get('highway'))
    if hw_ is None or w_['tags'].get('tunnel') not in (None, 'no'): continue
    ns = [n for n in w_['nodes'] if n in NODES_OSM]
    if len(ns) < 2: continue
    q = resample(np.array([to_xz(*NODES_OSM[n]) for n in ns], float))
    keep = np.hypot(q[:, 0] - CX0, q[:, 1] - CZ0) < 1450
    if keep.sum() < 3: continue
    q = q[keep]
    y = road_profile(q)
    if (y < Y0 + 0.6).mean() > 0.5: continue                       # ways drawn across the frozen lake
    ROADS.append({'xz': q, 'y': np.maximum(y, Y0 + 0.04), 'hw': hw_, 'name': w_['tags'].get('name', ''), 'cls': w_['tags']['highway']})
# entrance: from the closest main road down to the plaza edge
main = [r for r in ROADS if r['cls'] in ('primary', 'secondary', 'tertiary', 'unclassified')] or ROADS
best = min(((np.hypot(r['xz'][:, 0] - CX0, r['xz'][:, 1] - CZ0).min(), k) for k, r in enumerate(main)))[1]
rr = main[best]; jR = int(np.argmin(np.hypot(rr['xz'][:, 0] - CX0, rr['xz'][:, 1] - CZ0)))
RPT = rr['xz'][jR]
du_, dv_ = xz2uv(RPT[0], RPT[1]); dirn = np.array([du_, dv_]) / math.hypot(du_, dv_)
t_ = 0.0
while in_plaza(dirn[0] * t_, dirn[1] * t_): t_ += 1.0
BU = dirn * (t_ - 18.0)                                             # 18 m inside the plaza edge
B = np.array(uv2xz(BU[0], BU[1]))
ent = resample(np.array([B, RPT]), 2.0)
ey = road_profile(ent); eu, ev = xz2uv(ent[:, 0], ent[:, 1])
ey = np.where(in_plaza(eu, ev, m=8), Y0 + 0.04, np.maximum(ey, Y0 + 0.04))
ey = gaussian_filter1d(ey, 3, mode='nearest'); ey[in_plaza(eu, ev, m=2)] = Y0 + 0.035
ENT = {'xz': ent, 'y': ey, 'hw': 4.0, 'name': 'ingresso', 'cls': 'entrance'}
ROADS.append(ENT)
print('entrance %.0f m from %s, %d roads' % (len(ent) * 2.0, rr['name'] or rr['cls'], len(ROADS)))
_rp = np.concatenate([r['xz'] for r in ROADS]); _ry = np.concatenate([r['y'] for r in ROADS])
_rh = np.concatenate([np.full(len(r['xz']), r['hw']) for r in ROADS]); _rkd = cKDTree(_rp)
_ekd = cKDTree(ent)

# ------------------------------------------------------------------ terrain (snow) + frozen lake
xs = np.arange(CX0 - R_DET, CX0 + R_DET + 1, 12.0); zs = np.arange(CZ0 - R_DET, CZ0 + R_DET + 1, 12.0)
gx, gz = np.meshgrid(xs, zs); nz_, nx_ = gx.shape
gh = dem(gx.ravel(), gz.ravel()).reshape(gx.shape)
lake = np.abs(gh - (Y0 - 0.05)) < 0.7
lake = gaussian_filter(lake.astype(float), 1.0) > 0.5
gu, gv = xz2uv(gx, gz)
plaza_g = in_plaza(gu, gv, m=10)
gh = np.where(lake | plaza_g, Y0 - 0.12, gh)
# shore: blend the land within 25 m of the lake down/up to the ice level (no cliffs at the DTM lake edge)
dl = distance_transform_edt(~(lake | plaza_g)) * 12.0
w = np.clip(dl / 25.0, 0, 1); w = w * w * (3 - 2 * w)
gh = (Y0 - 0.12) * (1 - w) + gh * w
# flatten the ground under the roads (cut / fill), blended over 9 m
dr, ir = _rkd.query(np.c_[gx.ravel(), gz.ravel()])
t2 = np.clip((dr - _rh[ir] - 1.5) / 9.0, 0, 1); t2 = t2 * t2 * (3 - 2 * t2)
ghr = gh.ravel(); ghr = np.where(dr < _rh[ir] + 10.5, (_ry[ir] - 0.14) * (1 - t2) + ghr * t2, ghr)
gh = ghr.reshape(gh.shape)
P = np.c_[gx.ravel(), gh.ravel(), gz.ravel()]
I = orient_up(P, strip(nz_, nx_))
N = vnormals(P, I)
tri = I.reshape(-1, 3); c = P[tri].mean(1); fn = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
ny = np.abs(fn[:, 1]) / (np.linalg.norm(fn, axis=1) + 1e-9)
lake_t = (lake | plaza_g).ravel()[tri].all(1)
kind = np.where(lake_t, 'snow_lake', np.where(ny < 0.72, 'rock', 'snow'))
UVt = np.c_[P[:, 0] / 16, P[:, 2] / 16]
for k_, m_ in (('snow', 'SNOW'), ('snow_lake', 'SNOW'), ('rock', 'SNOW')):
    emit('1%s_T_%s' % (m_, k_.upper()), P, N, UVt, tri[kind == k_], k_)
TERR = RegularGridInterpolator((zs, xs), gh, bounds_error=False, fill_value=None)
def terr(X, Z): return TERR(np.c_[np.asarray(Z), np.asarray(X)])
print('terrain %d tris (%d lake)' % (len(tri), lake_t.sum()))

# ------------------------------------------------------------------ ice plaza + lane
pu = np.arange(-PL2, PL2 + 0.1, 8.0); pv = np.arange(-PW2, PW2 + 0.1, 8.0)
qu, qv = np.meshgrid(pu, pv); px, pz = uv2xz(qu, qv)
Pp = np.c_[px.ravel(), np.full(px.size, Y0 + 0.02), pz.ravel()]
Ip = strip(*qu.shape).reshape(-1, 3)
cc = np.c_[qu.ravel(), qv.ravel()][Ip].mean(1)
Ip = Ip[in_plaza(cc[:, 0], cc[:, 1], m=-2)]
Ip = orient_up(Pp, Ip)
emit('1ROAD_PLAZA', Pp, np.tile([0, 1.0, 0], (len(Pp), 1)), np.c_[Pp[:, 0] / 35, Pp[:, 2] / 35], Ip, 'ice_plaza')
# lane: 9 rows across, 4 cm above the plaza
fr = np.linspace(-1, 1, 9)
rows = [np.c_[CX + LEFT[:, 0] * HW * f, np.full(NS, Y0 + 0.06), CZ + LEFT[:, 1] * HW * f] for f in fr]
Pl = np.stack(rows, 1); Pl = np.r_[Pl, Pl[:1]]                     # close the loop
UVl = np.stack([np.repeat(((fr + 1) / 2)[None, :], NS + 1, 0), np.repeat((np.r_[S, LAP] / 10.0)[:, None], len(fr), 1)], -1)
Il = orient_up(Pl.reshape(-1, 3), strip(NS + 1, len(fr)))
emit('1ROAD_ICE', Pl.reshape(-1, 3), np.tile([0, 1.0, 0], ((NS + 1) * len(fr), 1)), UVl.reshape(-1, 2), Il, 'ice_lane')

# ------------------------------------------------------------------ snowbanks along the lane + around the plaza
def bank(path_xz, side_vec, y0, w, h, name, closed=True, seed=0):
    n = len(path_xz); r = np.random.default_rng(seed); y0 = np.broadcast_to(np.asarray(y0, float), (n,))
    prof_o = np.array([0, 0.18, 0.5, 0.82, 1.0]) * w; prof_h = np.array([0.02, 0.62, 1.0, 0.6, 0.0]) * h
    lump = 1 + gaussian_filter1d(r.normal(0, 0.25, n), 3, mode='wrap' if closed else 'nearest')
    rows = []
    for o, hh in zip(prof_o, prof_h):
        rows.append(np.c_[path_xz[:, 0] + side_vec[:, 0] * o, y0 - 0.05 + hh * lump, path_xz[:, 1] + side_vec[:, 1] * o])
    Pb = np.stack(rows, 1)
    if closed: Pb = np.r_[Pb, Pb[:1]]
    nu = len(Pb); Pf = Pb.reshape(-1, 3)
    Ib = orient_up(Pf, strip(nu, len(prof_o)))
    uv = np.stack([np.repeat((prof_o / w * 0.98 + 0.01)[None, :], nu, 0), np.repeat((np.arange(nu) * 2.0 / 8.0)[:, None], len(prof_o), 1)], -1).reshape(-1, 2)
    emit(name, Pf, vnormals(Pf, Ib), uv, Ib, 'snowbank')


for side in (1, -1):
    base = np.c_[CX + LEFT[:, 0] * (HW + 0.3) * side, CZ + LEFT[:, 1] * (HW + 0.3) * side]
    bank(base, LEFT * side, Y0 + 0.06, BANK_W, BANK_H, '1BANK_%s' % ('L' if side > 0 else 'R'), seed=side + 5)
# outer berm: plowed snow around the plaza (2.2 m), then an invisible wall behind it
ang = np.linspace(0, 2 * np.pi, 720, endpoint=False)
def plaza_ring(m):
    rc = 40.0 + m; out = []
    for a in ang:
        cu, cv = math.cos(a), math.sin(a)
        su = (PL2 - 40.0) * np.sign(cu); sv = (PW2 - 40.0) * np.sign(cv)
        out.append((su + cu * rc, sv + cv * rc))
    o = np.array(out); o = gaussian_filter1d(o, 3, axis=0, mode='wrap')
    return o
ring = plaza_ring(0.0); rx, rz = uv2xz(ring[:, 0], ring[:, 1]); rxz = np.c_[rx, rz]
tg = np.roll(rxz, -1, 0) - np.roll(rxz, 1, 0); tg /= np.linalg.norm(tg, axis=1, keepdims=True)
outv = np.c_[tg[:, 1], -tg[:, 0]]
mid = np.c_[CX0, CZ0]
if np.mean(np.sum((rxz + outv - mid) ** 2, 1) - np.sum((rxz - mid) ** 2, 1)) < 0: outv = -outv
gap = _ekd.query(rxz)[0] < ENT['hw'] + 3.0
k0 = int(np.where(gap)[0][-1]) + 1                                   # open the ring right after the gap
order = np.r_[np.arange(k0, len(rxz)), np.arange(0, k0)]; order = order[~gap[order]]
bank(rxz[order], outv[order], Y0 + 0.02, 7.0, 2.2, '1BANK_OUTER', closed=False, seed=9)
wb = MB(); wr = rxz + outv * 9.0
wgap = _ekd.query(wr)[0] < ENT['hw'] + 8.0


def wall_box(mb_, a, b, y0, y1, th=0.6):
    d = b - a; L = np.linalg.norm(d); nrm = np.array([d[1], -d[0]]) / max(L, 1e-6)
    q = [a + nrm * th, b + nrm * th, b - nrm * th, a - nrm * th]
    Pq = np.array([[p[0], y0, p[1]] for p in q] + [[p[0], y1, p[1]] for p in q]); Iq = []
    for f in range(4): f2 = (f + 1) % 4; Iq += [f, f2, 4 + f2, f, 4 + f2, 4 + f]
    Iq += [4, 5, 6, 4, 6, 7, 0, 2, 1, 0, 3, 2]
    ctr = Pq.mean(0); tt = np.array(Iq).reshape(-1, 3); Iq = facing(Pq, np.array(Iq), Pq[tt].mean(1) - ctr)
    mb_.add(Pq, vnormals(Pq, Iq), np.zeros((8, 2)), Iq)


for k in range(len(wr)):
    if wgap[k] or wgap[(k + 1) % len(wr)]: continue
    a, b = wr[k], wr[(k + 1) % len(wr)]; d = b - a; L = np.linalg.norm(d); nrm = np.array([d[1], -d[0]]) / max(L, 1e-6)
    q = [a + nrm * 0.6, b + nrm * 0.6, b - nrm * 0.6, a - nrm * 0.6]
    Pq = np.array([[p[0], Y0 - 2, p[1]] for p in q] + [[p[0], Y0 + 6, p[1]] for p in q]); Iq = []
    for f in range(4): f2 = (f + 1) % 4; Iq += [f, f2, 4 + f2, f, 4 + f2, 4 + f]
    Iq += [4, 5, 6, 4, 6, 7, 0, 2, 1, 0, 3, 2]
    ctr = Pq.mean(0); tt = np.array(Iq).reshape(-1, 3); Iq = facing(Pq, np.array(Iq), Pq[tt].mean(1) - ctr)
    wb.add(Pq, vnormals(Pq, Iq), np.zeros((8, 2)), Iq)
# outer limit of the scenery: invisible ring wall
bang = np.linspace(0, 2 * np.pi, 400, endpoint=False); br = R_DET - 80
bxz = np.c_[CX0 + np.cos(bang) * br, CZ0 + np.sin(bang) * br]
for k in range(len(bxz)):
    a, b = bxz[k], bxz[(k + 1) % len(bxz)]; ya = float(terr([a[0]], [a[1]])[0])
    wall_box(wb, a, b, ya - 30, ya + 60, 1.0)
emit_mb('1WALL_PLAZA', wb, 'post', cast_shadows=False, renderable=False)

# roads: snowy asphalt strips on the flattened ground, entrance in packed snow between plowed banks
rmb = MB(); emb = MB()
for r in ROADS:
    q = r['xz']
    if len(q) < 2: continue
    tg = np.gradient(q, axis=0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-9; lf = np.c_[-tg[:, 1], tg[:, 0]]
    n = len(q); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    fr2 = np.linspace(-1, 1, 5)
    rows2 = [np.c_[q[:, 0] + lf[:, 0] * r['hw'] * f, r['y'] - 0.02 * abs(f), q[:, 1] + lf[:, 1] * r['hw'] * f] for f in fr2]
    Pr2 = np.stack(rows2, 1).reshape(-1, 3)
    UVr = np.stack([np.repeat(((fr2 + 1) / 2)[None, :], n, 0), np.repeat((L / 10.0)[:, None], 5, 1)], -1).reshape(-1, 2)
    Ir2 = orient_up(Pr2, strip(n, 5))
    (emb if r is ENT else rmb).add(Pr2, np.tile([0, 1.0, 0], (len(Pr2), 1)), UVr, Ir2)
    if r is ENT:
        eu2, ev2 = xz2uv(q[:, 0], q[:, 1]); outp = ~in_plaza(eu2, ev2, m=6)
        for side in (1, -1):
            sel = outp & (np.arange(n) < n - 6)
            if sel.sum() > 3:
                bank(np.c_[q[sel, 0] + lf[sel, 0] * (r['hw'] + 0.3) * side, q[sel, 1] + lf[sel, 1] * (r['hw'] + 0.3) * side], lf[sel] * side,
                     r['y'][sel], 2.6, 1.0, '1BANK_ENT%d' % (side > 0), closed=False, seed=20 + side)
emit_mb('1ROAD_STREET', rmb, 'road_snow')
emit_mb('1ROAD_ENTRANCE', emb, 'road_snow')

# ------------------------------------------------------------------ conifers (dark, low slopes below the tree line, not on the lake)
def conifers(name, X, Y, Z, h):
    """snowy spruces: pictures on three crossed planes"""
    n = len(X); sp = np.array(CONIFERS)[RNG.integers(0, len(CONIFERS), n)]; hw = sp[:, 4] * h / 2 * RNG.uniform(0.9, 1.15, n); rot = RNG.uniform(0, math.pi, n); Ps, Us, Ns = [], [], []
    for q in range(3):
        c, s_ = np.cos(rot + q * math.pi / 3) * hw, np.sin(rot + q * math.pi / 3) * hw
        for sx, up, u, v in ((-1, 0, 0, 3), (1, 0, 2, 3), (1, 1, 2, 1), (-1, 1, 0, 1)):
            Ps.append(np.c_[X + sx * c, Y - 0.4 + up * (h + 0.4), Z + sx * s_]); Us.append(sp[:, [u, v]]); N = np.c_[sx * c * 0.55 / hw, np.full(n, 0.8 + 0.3 * up), sx * s_ * 0.55 / hw]; Ns.append(N / np.linalg.norm(N, axis=1, keepdims=True))
    P, U, N = (np.stack(a_, 1).reshape(-1, a_[0].shape[1]) for a_ in (Ps, Us, Ns)); I = (np.arange(n * 3)[:, None] * 4 + np.array([0, 1, 2, 0, 2, 3, 0, 2, 1, 0, 3, 2])[None, :])
    emit(name, P, N, U, I.reshape(-1), 'conifer', lod_out=2500.0)


try:
    meta = S2META; im = np.asarray(Image.open(os.path.join(DATA, 's2_mosaic.jpg')).convert('L')).astype(float)
    def sat_lum(X, Z):
        la, lo = to_ll(X, Z); n = 2 ** meta['z']
        tx = (lo + 180) / 360 * n; ty = (1 - np.log(np.tan(np.radians(la)) + 1 / np.cos(np.radians(la))) / math.pi) / 2 * n
        px = ((tx - meta['x0']) * 256).astype(int).clip(0, im.shape[1] - 1); py = ((ty - meta['y0']) * 256).astype(int).clip(0, im.shape[0] - 1)
        return im[py, px]
except Exception:
    sat_lum = None
trees_ = []
for spacing, r0, r1 in ((10.0, 0, 650), (17.0, 650, 1500)):
    tx_, tz_ = np.meshgrid(np.arange(CX0 - r1, CX0 + r1, spacing), np.arange(CZ0 - r1, CZ0 + r1, spacing))
    tx_ = tx_.ravel() + RNG.uniform(-0.45, 0.45, tx_.size) * spacing; tz_ = tz_.ravel() + RNG.uniform(-0.45, 0.45, tz_.size) * spacing
    d_ = np.hypot(tx_ - CX0, tz_ - CZ0); sel = (d_ >= r0) & (d_ < r1)
    tx_, tz_ = tx_[sel], tz_[sel]
    hh = terr(tx_, tz_)
    ok = (hh > Y0 + 1.5) & (hh < 2250)
    if sat_lum is not None: ok &= sat_lum(tx_, tz_) < 72
    uu, vv = xz2uv(tx_, tz_); ok &= ~in_plaza(uu, vv, m=30)
    ok &= _rkd.query(np.c_[tx_, tz_])[0] > _rh[_rkd.query(np.c_[tx_, tz_])[1]] + 4.0
    trees_.append(np.c_[tx_[ok], hh[ok], tz_[ok], RNG.uniform(9, 21, int(ok.sum()))])
trees_ = np.concatenate(trees_); conifers('TREES', *trees_.T)
print('conifers', len(trees_))

# ------------------------------------------------------------------ village buildings (OSM)
hb = {}
nb = 0
for wid, w_ in osm['ways'].items():
    if 'building' not in w_['tags']: continue
    ns = [n for n in w_['nodes'] if n in NODES_OSM]
    if len(ns) < 4 or ns[0] != ns[-1]: continue
    poly = np.array([to_xz(*NODES_OSM[n]) for n in ns[:-1]], float)
    cen = poly.mean(0)
    if np.hypot(cen[0] - CX0, cen[1] - CZ0) > 1600: continue
    area = 0.5 * abs(np.dot(poly[:, 0], np.roll(poly[:, 1], 1)) - np.dot(poly[:, 1], np.roll(poly[:, 0], 1)))
    if area < 12: continue
    if (_rkd.query(poly)[0] < 2.0).any(): continue
    if np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]) < 0: poly = poly[::-1]
    r_ = np.random.default_rng(int(wid))
    try: lv = max(1, int(float(w_['tags'].get('building:levels', 0)) + 0.99))
    except Exception: lv = 0
    lv = lv or (1 if area < 60 else int(r_.choice([2, 3, 3, 4])))
    yb = terr(poly[:, 0], poly[:, 1]); y0 = yb.min() - 0.8; yt = yb.mean() + 0.4 + lv * 2.9
    fk = 'facade%d' % (int(wid) % 3)
    g = hb.setdefault(fk, MB()); gp = hb.setdefault('plinth', MB()); gr = hb.setdefault('roof', MB())
    n = len(poly)
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]; L = np.linalg.norm(b - a)
        if L < 0.1: continue
        nn = np.array([b[1] - a[1], 0, -(b[0] - a[0])]) / L
        for mb_, ya, yb_, uvv in ((gp, y0, yb.mean() + 0.4, (0.3, 0)), (g, yb.mean() + 0.4, yt, (lv * 0.5 * 2.9 / 2.9, 0))):
            Pq = np.array([[a[0], ya, a[1]], [b[0], ya, b[1]], [b[0], yb_, b[1]], [a[0], yb_, a[1]]])
            um = max(1, round(L / 4.0)) / 2.0 * 2
            UVq = [(0, uvv[0]), (um / 2, uvv[0]), (um / 2, 0), (0, 0)]
            mb_.add(Pq, [nn] * 4, UVq, facing(Pq, np.array([0, 1, 2, 0, 2, 3]), nn))
    ext = poly + (poly - cen) / (np.linalg.norm(poly - cen, axis=1, keepdims=True) + 1e-9) * 0.8
    ridge = yt + min(3.5, 0.35 * math.sqrt(area))
    Pr = np.r_[np.c_[ext[:, 0], np.full(n, yt - 0.2), ext[:, 1]], [[cen[0], ridge, cen[1]]]]
    Ir = []
    for k in range(n): Ir += [k, (k + 1) % n, n]
    Ir = orient_up(Pr, np.array(Ir)); gr.add(Pr, vnormals(Pr, Ir), np.c_[Pr[:, 0] / 4, Pr[:, 2] / 4], Ir)
    Pu = Pr - [0, 0.15, 0]; Iu = facing(Pu, np.array(Ir), np.array([0, -1.0, 0])); gp.add(Pu, np.tile([0, -1.0, 0], (n + 1, 1)), np.zeros((n + 1, 2)), Iu)
    nb += 1
for k_, mb_ in hb.items(): emit_mb('HOUSE_' + k_.upper(), mb_, k_)
print('buildings', nb)

# ------------------------------------------------------------------ far mountains (36 km, satellite turned to winter)
la, lo = _F['lats'], _F['lons']; FZ = _F['Z']
fx, fz = to_xz(la[:, None] * np.ones((1, len(lo))), lo[None, :] * np.ones((len(la), 1)))
Pf = np.c_[fx.ravel(), FZ.ravel(), fz.ravel()]
dfar = np.hypot(Pf[:, 0] - CX0, Pf[:, 2] - CZ0); Pf[dfar < R_DET - 150, 1] -= 40.0
If = orient_up(Pf, strip(len(la), len(lo)))
LA = (la[:, None] * np.ones((1, len(lo)))).ravel(); LO = (lo[None, :] * np.ones((len(la), 1))).ravel(); nz2 = 2 ** S2META['z']
tx2 = (LO + 180) / 360 * nz2; ty2 = (1 - np.log(np.tan(np.radians(LA)) + 1 / np.cos(np.radians(LA))) / math.pi) / 2 * nz2
UVf = np.c_[(tx2 - S2META['x0']) / S2META['nx'], (ty2 - S2META['y0']) / S2META['ny']]
emit('FAR_TERRAIN', Pf, vnormals(Pf, If), UVf, If, 'far', tile=20000.0, cast_shadows=False)

# ------------------------------------------------------------------ start gantry, cones, dummies
def frame(i, o=0.0):
    i = i % NS; f = np.array([T[i, 0], 0, T[i, 1]]); l = np.array([LEFT[i, 0], 0, LEFT[i, 1]])
    p = np.array([CX[i], Y0 + 0.06, CZ[i]]) + l * o
    return p, f, l


def dummy(p, f):
    up = np.array([0, 1.0, 0]); x = np.cross(up, f); x /= np.linalg.norm(x)
    M = np.eye(4, dtype=np.float32); M[0, :3] = x; M[1, :3] = up; M[2, :3] = f; M[3, :3] = p; return M


I_SF = int(np.argmin(np.hypot(U - (-20), V - (-105))))       # start/finish on the long bottom straight
p, f, l = frame(I_SF)
gw = HW + BANK_W + 1.0
pm = MB()
for s_ in (1, -1):
    c_ = p + l * gw * s_
    bp = np.array([[-0.12, 0, -0.12], [0.12, 0, -0.12], [0.12, 0, 0.12], [-0.12, 0, 0.12]])
    Pq = np.r_[c_ + bp - [0, 0.5, 0], c_ + bp + [0, 5.6, 0]]; Iq = []
    for k in range(4): k2 = (k + 1) % 4; Iq += [k, k2, 4 + k2, k, 4 + k2, 4 + k]
    tt = np.array(Iq).reshape(-1, 3); Iq = facing(Pq, np.array(Iq), Pq[tt].mean(1) - (c_ + [0, 2.5, 0])); pm.add(Pq, vnormals(Pq, Iq), np.zeros((8, 2)), Iq)
emit_mb('GANTRY_POSTS', pm, 'post')
for sgn in (1, -1):
    c_ = p + f * 0.05 * sgn; rt = l
    Pq = np.array([c_ - rt * gw + [0, 4.3, 0], c_ + rt * gw + [0, 4.3, 0], c_ + rt * gw + [0, 5.6, 0], c_ - rt * gw + [0, 5.6, 0]])
    want = f * sgn; UVq = [(0, 1), (1, 1), (1, 0), (0, 0)] if sgn < 0 else [(1, 1), (0, 1), (0, 0), (1, 0)]
    pmb = MB(); pmb.add(Pq, [want] * 4, UVq, facing(Pq, np.array([0, 1, 2, 0, 2, 3]), want)); emit_mb('BANNER_%d' % (sgn > 0), pmb, 'banner')
# start/finish line (blue painted on the ice)
Pq = np.array([p - l * HW - f * 0.3, p + l * HW - f * 0.3, p + l * HW + f * 0.3, p - l * HW + f * 0.3]) + [0, 0.012, 0]
lm = MB(); lm.add(Pq, np.tile([0, 1.0, 0], (4, 1)), np.zeros((4, 2)), orient_up(Pq, np.array([0, 1, 2, 0, 2, 3]))); emit_mb('LINE_START', lm, 'line', cast_shadows=False)
# cones on the inside of every tight corner
cm = MB(); nc = 0
for i in range(0, NS, 6):
    if abs(KAPPA[i]) < 1 / 75.0: continue
    side = -np.sign(KAPPA[i]); pp, ff, ll = frame(i, side * (HW - 0.6))
    a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    Pc = np.r_[np.c_[pp[0] + np.cos(a) * 0.17, np.full(8, pp[1]), pp[2] + np.sin(a) * 0.17], [[pp[0], pp[1] + 0.5, pp[2]]]]
    Ic = []
    for k in range(8): Ic += [k, (k + 1) % 8, 8]
    Ic = facing(Pc, np.array(Ic), np.array([Pc[[k, (k + 1) % 8, 8]].mean(0) - (pp + [0, 0.1, 0]) for k in range(8)]))
    cm.add(Pc, vnormals(Pc, Ic), np.zeros((9, 2)), Ic); nc += 1
emit_mb('CONES', cm, 'cone')


def box(mb_, c3, du, dv, y0, y1, hu, hv, uvs=1.0):
    cs = [c3 + du * a * hu + dv * b * hv for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    Pb = np.array([q_ + [0, y0, 0] for q_ in cs] + [q_ + [0, y1, 0] for q_ in cs]); Ib = []
    for f_ in range(4): a_, b_ = f_, (f_ + 1) % 4; Ib += [a_, b_, 4 + b_, a_, 4 + b_, 4 + a_]
    Ib += [4, 5, 6, 4, 6, 7, 0, 2, 1, 0, 3, 2]
    tt = np.array(Ib).reshape(-1, 3); Ib = facing(Pb, np.array(Ib), Pb[tt].mean(1) - (c3 + [0, (y0 + y1) / 2, 0]))
    mb_.add(Pb, vnormals(Pb, Ib), np.c_[(Pb[:, 0] + Pb[:, 2]) * 0.25 * uvs, Pb[:, 1] * 0.25 * uvs], Ib)


# snow marker poles (orange, black tip) on the outer edge of the lane banks, every ~24 m
mk = MB(); X3 = np.array([1.0, 0, 0]); Z3 = np.array([0, 0, 1.0])
for i in range(0, NS, 12):
    for side in (1, -1):
        pp, ff, ll = frame(i, side * (HW + BANK_W + 0.6))
        y_ = Y0 + 0.02
        Pm = []; a = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        ring0 = np.c_[pp[0] + np.cos(a) * 0.03, np.full(6, y_), pp[2] + np.sin(a) * 0.03]
        ring1 = ring0 + [0, 1.7, 0]
        Pm = np.r_[ring0, ring1]; Im = []
        for k in range(6): k2 = (k + 1) % 6; Im += [k, k2, 6 + k2, k, 6 + k2, 6 + k]
        tt = np.array(Im).reshape(-1, 3); Im = facing(Pm, np.array(Im), Pm[tt].mean(1) - (pp + [0, 0.85, 0]))
        mk.add(Pm, vnormals(Pm, Im), np.c_[np.r_[a, a] / 6, np.r_[np.zeros(6), np.ones(6) * 0.999]], Im)
emit_mb('MARKERS', mk, 'marker', cast_shadows=False)

# advertising boards behind the lane banks of the start straight (invented names)
bd = {0: MB(), 1: MB(), 2: MB()}; kb = 0
for i in range(I_SF - 60, I_SF + 60, 7):
    for side in (1, -1):
        pp, ff, ll = frame(i, side * (HW + BANK_W + 2.0))
        c_ = pp.copy(); c_[1] = Y0 + 0.02; want = -ll * side
        rt = np.cross([0, 1.0, 0], want); rt /= np.linalg.norm(rt)
        Pq = np.array([c_ - rt * 2.9 + [0, 0.25, 0], c_ + rt * 2.9 + [0, 0.25, 0], c_ + rt * 2.9 + [0, 1.25, 0], c_ - rt * 2.9 + [0, 1.25, 0]])
        m_ = bd[kb % 3]; kb += 1
        m_.add(Pq, [want] * 4, [(0, 1), (1, 1), (1, 0), (0, 0)], facing(Pq, np.array([0, 1, 2, 0, 2, 3]), want))
        Pk = Pq + want * -0.04; m_.add(Pk, [-want] * 4, [(0, 1), (1, 1), (1, 0), (0, 0)], facing(Pk, np.array([0, 1, 2, 0, 2, 3]), -want))
for k, m_ in bd.items(): emit_mb('BOARDS_%d' % k, m_, 'board%d' % k)

# light towers around the plaza, just behind the berm
lt = MB(); lh = MB()
for k in range(10):
    a = 2 * np.pi * k / 10
    o = plaza_ring(0.0)[int(k * 72)]; x_, z_ = uv2xz(o[0], o[1]); c_ = np.array([x_, 0, z_])
    ov = np.array([x_ - CX0, 0, z_ - CZ0]); ov /= np.linalg.norm(ov); c_ = c_ + ov * 12.0
    y_ = float(terr([c_[0]], [c_[2]])[0])
    box(lt, c_, X3, Z3, y_ - 0.5, y_ + 18.0, 0.22, 0.22)
    box(lh, c_ - ov * 0.6, X3, Z3, y_ + 17.6, y_ + 18.6, 1.3, 0.5)
emit_mb('LIGHT_TOWERS', lt, 'post'); emit_mb('LIGHT_HEADS', lh, 'lamp', cast_shadows=False)

# entrance arch over the access road (where it enters the plaza) + race control hut beside it
eu2, ev2 = xz2uv(ent[:, 0], ent[:, 1]); jE = int(np.argmax(~in_plaza(eu2, ev2, m=8)))
pe = np.array([ent[jE, 0], ENT['y'][jE], ent[jE, 1]]); fe = np.array([ent[min(jE + 1, len(ent) - 1), 0] - ent[jE, 0], 0, ent[min(jE + 1, len(ent) - 1), 1] - ent[jE, 1]])
fe /= np.linalg.norm(fe); le = np.array([-fe[2], 0, fe[0]])
am = MB(); aw = ENT['hw'] + 3.5
for s_ in (1, -1): box(am, pe + le * aw * s_, X3, Z3, pe[1] - 0.5, pe[1] + 5.6, 0.15, 0.15)
emit_mb('ARCH_POSTS', am, 'post')
for sgn in (1, -1):
    want = fe * sgn; c_ = pe + fe * 0.05 * sgn
    Pq = np.array([c_ - le * aw + [0, 4.4, 0], c_ + le * aw + [0, 4.4, 0], c_ + le * aw + [0, 5.6, 0], c_ - le * aw + [0, 5.6, 0]])
    Pq[:, 1] = pe[1] + np.array([4.4, 4.4, 5.6, 5.6])
    UVq = [(1, 1), (0, 1), (0, 0), (1, 0)] if sgn > 0 else [(0, 1), (1, 1), (1, 0), (0, 0)]
    m_ = MB(); m_.add(Pq, [want] * 4, UVq, facing(Pq, np.array([0, 1, 2, 0, 2, 3]), want)); emit_mb('ARCH_BANNER_%d' % (sgn > 0), m_, 'banner')
hc = pe + le * (aw + 9.0) + fe * 6.0; hy = float(terr([hc[0]], [hc[2]])[0])
hw_ = MB(); hr_ = MB()
box(hw_, hc, fe, le, hy - 0.6, hy + 2.8, 3.0, 2.2, uvs=0.25)
Pr = np.array([hc + fe * 3.5 + le * 2.7 + [0, 2.8, 0], hc - fe * 3.5 + le * 2.7 + [0, 2.8, 0], hc - fe * 3.5 + [0, 4.2, 0], hc + fe * 3.5 + [0, 4.2, 0],
               hc + fe * 3.5 - le * 2.7 + [0, 2.8, 0], hc - fe * 3.5 - le * 2.7 + [0, 2.8, 0]])
Pr[:, 1] += hy
for tri_ in ((0, 1, 2, 0, 2, 3), (4, 3, 2, 4, 2, 5)):
    Iq = orient_up(Pr, np.array(tri_)); hr_.add(Pr, vnormals(Pr, Iq), np.c_[Pr[:, 0] / 3, Pr[:, 2] / 3], Iq)
emit_mb('HUT_WALLS', hw_, 'facade0'); emit_mb('HUT_ROOF', hr_, 'roof')
# grid (behind the line), pits (parking row on the plaza, off the lane), hotlap, timing
for k in range(8):
    pp, ff, ll = frame(I_SF - 5 - k * 4, (2.2 if k % 2 == 0 else -2.2))
    NODES.append(kn5.Node('AC_START_%d' % k, matrix=dummy(pp + [0, 0.3, 0], ff)))
pit_u = np.linspace(-150, 60, 8)
for k, uu in enumerate(pit_u):
    x_, z_ = uv2xz(uu, -PW2 + 22.0); fwd = np.array([AU[0], 0, AU[1]])
    NODES.append(kn5.Node('AC_PIT_%d' % k, matrix=dummy(np.array([x_, Y0 + 0.35, z_]), fwd)))
pp, ff, ll = frame(I_SF - 40); NODES.append(kn5.Node('AC_HOTLAP_START_0', matrix=dummy(pp + [0, 0.3, 0], ff)))
p, f, l = frame(I_SF)
NODES.append(kn5.Node('AC_TIME_0_L', matrix=dummy(p + l * (HW + 1.5) + [0, 1, 0], f)))
NODES.append(kn5.Node('AC_TIME_0_R', matrix=dummy(p - l * (HW + 1.5) + [0, 1, 0], f)))
for k, frac in enumerate((1 / 3, 2 / 3)):
    i_ = (I_SF + int(NS * frac)) % NS; p_, f_, l_ = frame(i_)
    NODES.append(kn5.Node('AC_TIME_%d_L' % (k + 1), matrix=dummy(p_ + l_ * (HW + 1.5) + [0, 1, 0], f_)))
    NODES.append(kn5.Node('AC_TIME_%d_R' % (k + 1), matrix=dummy(p_ - l_ * (HW + 1.5) + [0, 1, 0], f_)))

# ------------------------------------------------------------------ write kn5 + data
if os.path.exists(OUT): shutil.rmtree(OUT)
for d_ in ('data', 'ui', 'ai', 'extension'): os.makedirs(os.path.join(OUT, d_))
root = kn5.Node(TID, NODES)
used = []
for n in NODES:
    if n.mesh is not None and n.mesh.mat not in used: used.append(n.mesh.mat)
mats = [MATS[m] for m in used]
kn5.write(os.path.join(OUT, TID + '.kn5'), [(t, TEX[t]) for t in sorted(set(t for m in mats for t in m.tex.values()))], mats, root)

W_ = lambda p_, t_: open(os.path.join(OUT, p_), 'w', encoding='utf8').write(t_)
fi, fs_ = CFG.get('friction_ice', 0.5), CFG.get('friction_snow', 0.4)
surf = ''
for k, (key, fr_, dmp, valid) in enumerate((('ROAD', fi, 0.0, 1), ('SNOW', fs_, 0.06, 1), ('BANK', 0.35, 0.3, 1))):
    surf += ('[SURFACE_%d]\nKEY=%s\nFRICTION=%.2f\nDAMPING=%.2f\nWAV=\nWAV_PITCH=0\nFF_EFFECT=NULL\nDIRT_ADDITIVE=0\nBLACK_FLAG_TIME=0\n'
             'IS_VALID_TRACK=%d\nSIN_HEIGHT=0\nSIN_LENGTH=0\nIS_PITLANE=0\nVIBRATION_GAIN=0\nVIBRATION_LENGTH=0\n_EXT_SURFACE_TYPE=%s\n\n'
             % (k, key, fr_, dmp, valid, 'ICE' if key == 'ROAD' else 'SNOW'))
W_('data/surfaces.ini', surf)
W_('data/lighting.ini', '[LIGHTING]\nSUN_PITCH_ANGLE=28\nSUN_HEADING_ANGLE=-20\n')
W_('data/crew.ini', '[HEADER]\nSIDE=-1\n'); W_('data/audio_sources.ini', '')
# AI line (closed loop): fast_lane.ai v7 as written by OpenLaps (MIT)
idx = np.r_[np.arange(I_SF, NS), np.arange(0, I_SF)]
Pp = np.c_[CX[idx], np.full(NS, Y0 + 0.11), CZ[idx]]
segl = np.linalg.norm(np.diff(np.r_[Pp, Pp[:1]], axis=0), axis=1); Lc = np.r_[0, np.cumsum(segl[:-1])]
Rr = 1.0 / np.maximum(np.abs(KAPPA[idx]), 1e-4); spd = np.minimum(np.sqrt(9.81 * fi * 0.8 * Rr), 30.0)
b = io.BytesIO(); b.write(struct.pack('<4i', 7, NS, 0, 0))
for i in range(NS): b.write(struct.pack('<4fi', *Pp[i], Lc[i], i))
b.write(struct.pack('<i', NS))
for i, j in enumerate(idx):
    b.write(struct.pack('<18f', spd[i], 1.0, 0.0, 0.0, min(Rr[i], 5000.0), HW, HW, 0.0, 1.0, 0.0, 1.0, 0.0, segl[i], T[j, 0], 0.0, T[j, 1], 0.0, 0.0))
b.write(struct.pack('<i', 0))
open(os.path.join(OUT, 'ai', 'fast_lane.ai'), 'wb').write(b.getvalue())
# map
SC, MG = 1.0, 20
minx, maxx, minz, maxz = CX.min(), CX.max(), CZ.min(), CZ.max()
Wm, Hm = (maxx - minx) / SC + 2 * MG, (maxz - minz) / SC + 2 * MG
W_('data/map.ini', '[PARAMETERS]\nWIDTH=%.2f\nHEIGHT=%.2f\nMARGIN=%d\nSCALE_FACTOR=%.1f\nMAX_SIZE=1600\nX_OFFSET=%.2f\nZ_OFFSET=%.2f\nDRAWING_SIZE=10\n'
   % (Wm, Hm, MG, SC, -minx, -minz))
pts = [((x - minx) / SC + MG, (z - minz) / SC + MG) for x, z in zip(np.r_[CX, CX[:1]], np.r_[CZ, CZ[:1]])]
im = Image.new('RGBA', (int(Wm), int(Hm)), (0, 0, 0, 0)); ImageDraw.Draw(im).line(pts, fill=(255, 255, 255, 255), width=10, joint='curve')
im.save(os.path.join(OUT, 'map.png'))
ol = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ol); d.line(pts, fill=(255, 255, 255, 255), width=14, joint='curve')
ps = pts[I_SF]; d.ellipse([ps[0] - 12, ps[1] - 12, ps[0] + 12, ps[1] + 12], fill=(60, 140, 255, 255)); ol.save(os.path.join(OUT, 'ui', 'outline.png'))
pv = Image.new('RGB', (1022, 575), (200, 215, 230)); d = ImageDraw.Draw(pv)
try: fb = ImageFont.truetype('arialbd.ttf', 48); fsm = ImageFont.truetype('arial.ttf', 24)
except Exception: fb = fsm = ImageFont.load_default()
d.text((30, 24), CFG['banner'], fill=(20, 60, 140), font=fb); d.text((32, 84), '%s  |  %.2f km' % (CFG.get('subtitle', ''), LAP / 1000), fill=(30, 40, 60), font=fsm)
th_ = ol.copy(); th_.thumbnail((900, 420)); pv.paste(th_, (60, 135), th_); pv.save(os.path.join(OUT, 'ui', 'preview.png'))
ui = {'name': CFG['name'], 'description': CFG.get('description', ''), 'tags': CFG.get('tags', ['circuit']), 'geotags': ['%.5f' % CFG['center'][0], '%.5f' % CFG['center'][1]],
      'country': CFG.get('country', 'Italy'), 'city': CFG.get('city', ''), 'length': '%d' % round(LAP), 'width': '%.0f' % (2 * HW), 'pitboxes': '8', 'run': 'circuit',
      'author': 'Andrea De Bortoli', 'url': 'https://github.com/andreadebortoli01/ac-stage-builder', 'version': '1.0', 'year': CFG.get('year', 2026)}
json.dump(ui, open(os.path.join(OUT, 'ui', 'ui_track.json'), 'w', encoding='utf8'), indent=2, ensure_ascii=False)
W_('extension/ext_config.ini', '[BASIC]\nLATITUDE=%.4f\nLONGITUDE=%.4f\n' % tuple(CFG['center']))
W_('ATTRIBUTION.txt', '''Track generated with AC Stage Builder - (c) Andrea De Bortoli - https://github.com/andreadebortoli01

Original circuit layout. Data and sources
- Buildings: (c) OpenStreetMap contributors, ODbL - https://www.openstreetmap.org/copyright
- Elevation: TINITALY/01 DEM 10 m, INGV (CC BY 4.0) - https://tinitaly.pi.ingv.it ; EU-DEM v1.1 (Copernicus) via OpenTopoData
- Satellite image (recoloured for winter): Sentinel-2 cloudless by EOX IT Services GmbH, CC BY-NC-SA 4.0 (the ground pictures of this track are adapted from it: share them under the same licence, never sell them) - https://creativecommons.org/licenses/by-nc-sa/4.0/
- AI line format: as written by OpenLaps (MIT License)
''')
np.savez(os.path.join(ROOT, 'build', 'tracks', TID + '_centerline.npz'), CX=CX, CZ=CZ, H=np.full(NS, Y0), H_dtm=np.full(NS, Y0), HW=np.full(NS, HW), S=S,
         I_START=0, I_FINISH=NS - 1, KAPPA=KAPPA, BRIDGE=np.zeros(NS, bool), name=CFG['name'])
print('track built -> %s nodes %d, lap %.0f m, cones %d' % (OUT, len(NODES), LAP, nc))
