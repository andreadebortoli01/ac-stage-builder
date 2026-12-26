"""Pictures of the fields and of the paved yards (land.py): crops seen from the side in one picture with alpha, crops from above, tilled ground, concrete.
Drawn by the program in metres, like road_tex.py, with the CC0 photo grain and the trees of our own atlas."""
import os, json
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter
import road_tex
from road_tex import noise, grain, smooth, DIRT, GREEN, DRY

SIZE = 2048
# strips of the picture `crops`: first and last row of pixels, metres of the picture along the row (it repeats) and of its height
ROWS = {k: (a, b, SIZE * h / (b - a), h) for k, (a, b, h) in {'maize': (0, 640, 2.6), 'wheat': (640, 832, 0.95), 'soy': (832, 1024, 0.75), 'orchard': (1024, 1504, 3.6), 'olives': (1504, 1920, 4.2)}.items()}
CELLS = {'straw': (0, 1920, 512, 2048), 'coil': (512, 1920, 640, 2048), 'film': (640, 1920, 1664, 2048), 'filmend': (1664, 1920, 2048, 2048)}          # x0, y0, x1, y1: bales, greenhouses


def _paint(w, h, items, S=2):
    """items = [(polygon in pixels, colour)] on a transparent picture that repeats in x, drawn S times larger; the colour goes on under the transparent part"""
    im = Image.new('RGBA', (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); W = w * S
    for p, c in items:
        q = [(x * S, y * S) for x, y in p]; xs = [a for a, _ in q]; c = (*(int(np.clip(v, 0, 255)) for v in c), 255)
        for o in (0, W, -W):
            if max(xs) + o >= 0 and min(xs) + o < W: d.polygon([(x + o, y) for x, y in q], fill=c)
    return _fill(np.asarray(im.resize((w, h), Image.BOX), np.float32) if S == 1 else _box(np.asarray(im, np.float32), S))


def _box(a, S):
    h, w = a.shape[0] // S, a.shape[1] // S; al = a[..., 3:] / 255; c = (a[..., :3] * al).reshape(h, S, w, S, 3).sum((1, 3)); n = al.reshape(h, S, w, S, 1).sum((1, 3)); return np.dstack([c / np.maximum(n, 1e-3), n[..., 0] / S / S * 255])


def _fill(a, s=6):
    al = a[..., 3:] / 255; c = a[..., :3] * al; g = lambda v: gaussian_filter(v, (s, s, 0), mode=('nearest', 'wrap', 'nearest'), truncate=3.0); n = g(al); far = c.sum((0, 1)) / max(al.sum(), 1); b = np.where(n > 1e-3, g(c) / np.maximum(n, 1e-3), far); return np.dstack([np.where(al > 0.4, a[..., :3], b), a[..., 3]])


def _leaf(p, a, ln, wd, bend, n=7):
    """a blade: from p at the angle a (0 = up), it bends towards the ground; outline in the units of p (y down)"""
    t = np.linspace(0, 1, n); an = a + np.sign(a if a else 1) * bend * t ** 1.4; st = ln / (n - 1); x = p[0] + np.r_[0, np.cumsum(np.sin(an[1:]) * st)]; y = p[1] - np.r_[0, np.cumsum(np.cos(an[1:]) * st)]; hw = wd * np.sin(np.pi * np.clip(t * 0.86 + 0.14, 0, 1)) ** 0.7 / 2; nx, ny = np.cos(an), np.sin(an)
    return [*zip(x - nx * hw, y - ny * hw), *zip((x + nx * hw)[::-1], (y + ny * hw)[::-1])], np.c_[x, y]


def _maize():
    y0, y1, W, H = ROWS['maize']; w, h = SIZE, y1 - y0; px = w / W; r = np.random.default_rng(11); it = []; ground = h - 2
    for layer, (n, tone) in enumerate(((62, 0.42), (52, 0.66), (42, 1.0))):          # plants behind are darker: the depth of the field
        for k in range(n):
            x = (k + r.uniform(0.2, 0.8)) / n * w; top = r.uniform(2.05, 2.42) * px; ln = r.normal(0, 0.02); s = lambda q: (x + ln * q, ground - q); g = np.array([92, 112, 46.0]) * r.uniform(0.86, 1.12) * tone; stem = np.array([112, 122, 62.0]) * tone; hw = 0.013 * px
            it.append(([(x - hw, ground), (x + hw, ground), (s(top)[0] + hw * .5, s(top)[1]), (s(top)[0] - hw * .5, s(top)[1])], stem)); sd = r.choice((-1, 1)); m = r.integers(10, 13)
            for j in range(m):
                q = (0.10 + 0.84 * j / (m - 1)) * top; sd = -sd; f = j / (m - 1); L = px * r.uniform(0.55, 0.90) * (0.62 + 0.75 * np.sin(np.pi * min(f + 0.15, 1))); a = sd * r.uniform(0.35, 0.75) * (1.0 - 0.35 * f); wd = px * r.uniform(0.055, 0.085)
                old = f < 0.16 and r.random() < 0.7; c = (np.array([150, 132, 82.0]) * tone if old else g * (0.52 + 0.62 * f)) * r.uniform(0.88, 1.12); poly, mid = _leaf(s(q), a, L, wd, r.uniform(1.3, 2.3)); it.append((poly, c))
                if layer == 2: it.append(([(mid[i][0] + o, mid[i][1]) for i, o in [(i, -.7) for i in range(6)] + [(i, .7) for i in range(5, -1, -1)]], c * 1.22))          # the pale rib of the leaf
            if r.random() < 0.75:          # the cob, with its brown beard
                q = 0.45 * top; a = r.choice((-1, 1)) * 0.28; c = np.array([128, 138, 74.0]) * tone; poly, mid = _leaf(s(q), a, 0.24 * px, 0.062 * px, 0.0); it.append((poly, c)); it.append((_leaf(tuple(mid[-1]), a, 0.05 * px, 0.03 * px, 0.4)[0], np.array([110, 74, 44.0]) * tone))
            for a in np.r_[0, r.normal(0, 0.38, 7)]: it.append((_leaf(s(top - 0.03 * px), a, px * r.uniform(0.16, 0.27), 0.017 * px, 0.35)[0], np.array([168, 150, 98.0]) * r.uniform(0.85, 1.1) * (0.5 + 0.5 * tone)))          # tassel
    a = _paint(w, h, it); a[..., :3] *= (0.62 + 0.42 * np.linspace(1, 0, h) ** 0.8)[:, None, None]; return a


def _wheat():
    y0, y1, W, H = ROWS['wheat']; w, h = SIZE, y1 - y0; px = w / W; r = np.random.default_rng(12); it = []
    for tone, n in ((0.55, 1150), (0.78, 1150), (1.0, 1000)):
        for x, t, l in zip(r.uniform(0, w, n), r.uniform(0.62, 0.84, n) * px, r.normal(0, 0.10, n)):
            c = np.array([192, 162, 96.0]) * r.uniform(0.85, 1.12) * tone; top = (x + l * t, h - 2 - t); hw = 0.0035 * px; it.append(([(x - hw, h), (x + hw, h), (top[0] + hw, top[1]), (top[0] - hw, top[1])], c * 0.92)); a = np.arctan(l) + r.normal(0, 0.35); it.append((_leaf(top, a, 0.085 * px, 0.017 * px, 0.5, 5)[0], c * 1.06))
            for b in a + r.normal(0, 0.16, 3): it.append((_leaf(top, b, 0.13 * px, 0.004 * px, 0.4, 4)[0], c * 1.12))
    a = _paint(w, h, it); a[..., :3] *= (0.60 + 0.44 * np.linspace(1, 0, h))[:, None, None]; return a


def _soy():
    y0, y1, W, H = ROWS['soy']; w, h = SIZE, y1 - y0; px = w / W; r = np.random.default_rng(13); it = []
    for tone, n in ((0.45, 700), (0.70, 850), (1.0, 850)):
        for _ in range(n):
            x = r.uniform(0, w); f = r.random() ** 0.8; y = h - 2 - f * r.uniform(0.50, 0.66) * px; g = np.array([84, 108, 48.0]) * tone * r.uniform(0.82, 1.18) * (0.62 + 0.5 * f); z = px * r.uniform(0.035, 0.055)
            for a in (r.normal(0, 0.3), r.normal(1.3, 0.3), r.normal(-1.3, 0.3)):          # three leaves on a stalk
                t = np.linspace(0, 2 * np.pi, 9)[:-1]; ex, ey = np.cos(t) * z * 0.62, np.sin(t) * z - z * 0.9; it.append(([(x + ex[i] * np.cos(a) - ey[i] * np.sin(a), y + ex[i] * np.sin(a) * 0.8 + ey[i] * np.cos(a) * 0.8) for i in range(8)], g * r.uniform(0.9, 1.12)))
    return _paint(w, h, it)


def _trees(name, atlas, kinds, n, height, tint, trunk, fruit):
    """a row of n trees of our atlas side by side: orchard, olives"""
    y0, y1, W, H = ROWS[name]; w, h = SIZE, y1 - y0; px = w / W; r = np.random.default_rng(len(name)); A = Image.open(atlas + ('.png' if os.path.exists(atlas + '.png') else '.webp')).convert('RGBA'); S = [s for s in json.load(open(atlas + '.json')) if s['kind'] in kinds]; out = np.zeros((h, w, 4), np.float32)
    for k in range(n):
        s = S[r.integers(len(S))]; u0, v0, u1, v1 = (int(v * A.width) for v in s['uv']); t = height * r.uniform(0.88, 1.04); wd = W / n * (r.uniform(1.25, 1.5) if name == 'orchard' else r.uniform(0.72, 0.92)); tw, th = int(wd * px), min(int((t - trunk) * px), h - 2 - int(trunk * px)); p = A.crop((u0, v0, u1, v1)).resize((tw, th), Image.LANCZOS)
        if r.random() < 0.5: p = p.transpose(Image.FLIP_LEFT_RIGHT)
        p = np.asarray(p, np.float32).copy(); g = p[..., :3].mean(-1, keepdims=True); p[..., :3] = np.clip((g * (1 - tint[3]) + p[..., :3] * tint[3]) * np.array(tint[:3]) * r.uniform(0.93, 1.08), 0, 255)
        if fruit:
            d = Image.fromarray(np.zeros((th, tw), np.uint8)); q = ImageDraw.Draw(d); z = 0.030 * px
            for x, y in zip(r.uniform(0.12, 0.88, 30) * tw, r.uniform(0.2, 0.92, 30) * th): q.ellipse([x - z, y - z, x + z, y + z], fill=255)
            m = (np.asarray(d) / 255.0 * (p[..., 3] > 150) * smooth(20, 60, g[..., 0]))[..., None]; p[..., :3] = p[..., :3] * (1 - m) + np.array([140, 66, 42.0]) * m
        cx = int((k + 0.5 + r.uniform(-0.05, 0.05)) / n * w); T = np.zeros((h, tw, 4), np.float32); yy = np.arange(h)[:, None]; xx = np.arange(tw)[None] - tw / 2; hw = 0.055 * px * (1 if name == 'orchard' else 2.2) * (0.7 + 0.5 * smooth(h - 0.5 * px, h, yy)); m = (np.abs(xx + 0.03 * px * np.sin(yy / px * 5 + k)) < hw) & (yy > h - 2 - (trunk + 0.25 * (t - trunk)) * px)
        T[m] = np.r_[np.array([104, 92, 76.0]), 255]; T[..., :3] *= (0.75 + 0.5 * smooth(-hw, hw, xx))[..., None]; b = h - 2 - int(trunk * px); a = p[..., 3:] / 255; R = T[b - th:b]; R[..., :3] = R[..., :3] * (1 - a) + p[..., :3] * a; R[..., 3:] = np.maximum(R[..., 3:], p[..., 3:]); X = (cx - tw // 2 + np.arange(tw)) % w; a = T[..., 3:] / 255
        O = out[:, X]; O[..., :3] = O[..., :3] * (1 - a) + T[..., :3] * a; O[..., 3:] = np.maximum(O[..., 3:], T[..., 3:]); out[:, X] = O
    return _fill(out)


def crops(atlas):
    out = np.zeros((SIZE, SIZE, 4), np.float32); put = lambda n, a: out.__setitem__(slice(*ROWS[n][:2]), a); put('maize', _maize()); put('wheat', _wheat()); put('soy', _soy())
    put('orchard', _trees('orchard', atlas, ('sapling',), 9, 3.35, (1.10, 1.12, 0.98, 1.0), 0.55, True)); put('olives', _trees('olives', atlas, ('top',), 4, 3.9, (1.42, 1.48, 1.34, 0.38), 0.9, False))
    for k, (x0, a, x1, b) in CELLS.items():
        w, h = x1 - x0, b - a; y, x = np.mgrid[0:h, 0:w].astype(np.float32); n = noise(w, h, w / 128, h / 128, 0.6, x0 + 1)
        if k == 'straw': c = np.array([182, 154, 98.0]) * (1 + 0.10 * noise(w, h, 4, 1, 0.3, 5, 0.15) + 0.05 * n)[..., None] * (0.80 + 0.2 * np.sin(np.pi * (y + .5) / h))[..., None]; al = 255
        elif k == 'coil': r_ = np.hypot(x - w / 2, y - h / 2) / (w / 2); c = np.array([172, 144, 90.0]) * (1 + 0.13 * np.sin(r_ * 46 + 2 * n * 0.4) + 0.08 * n)[..., None] * (1.05 - 0.25 * r_)[..., None]; al = 255
        else: rib = np.exp(-((x % (w / (5 if k == 'film' else 3)) - 6) / 3.0) ** 2) + (np.exp(-((y - h * 0.86) / 2) ** 2) if k == 'film' else 0); c = np.array([198, 206, 204.0]) * (1 + 0.035 * n - 0.20 * np.clip(rib, 0, 1))[..., None] * (0.86 + 0.14 * np.sin(np.pi * np.clip(y / h, 0, 1)))[..., None]; al = 255
        out[a:b, x0:x1, :3] = c; out[a:b, x0:x1, 3] = al
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the same crops from above, and the tilled ground: x across the rows, y along them
def field(kind, photo=True, size=1024, side=6.0):
    n = lambda b, s, st=1.0: noise(size, size, side, side, b, 1200 + s, st); x = ((np.arange(size, dtype=np.float32) + .5) / size * side)[None] * np.ones((size, 1), np.float32); y = x.T; r = np.random.default_rng(31); px = size / side
    soil = np.array([122, 102, 80.0]) * grain('gravel', size, size, side, side, photo) * (1 + 0.05 * n(1.0, 1))[..., None]
    if kind == 'maizetop':          # leaves of eight rows meeting over the furrows, tassels
        it = []
        for tone, m in ((0.40, 900), (0.68, 1500), (1.0, 1700)):
            for _ in range(m):
                c = r.integers(8) * 0.75 + 0.375 + r.normal(0, 0.05); p = (c * px, r.uniform(0, size)); a = r.uniform(0, 2 * np.pi); t = np.linspace(0, 1, 6); L = r.uniform(0.30, 0.55) * px; a2 = a + r.normal(0, 0.5) * t; qx, qy = p[0] + np.cos(a2) * L * t, p[1] + np.sin(a2) * L * t; hw = 0.034 * px * np.sin(np.pi * (t * .85 + .15)); g = np.array([96, 118, 50.0]) * tone * r.uniform(0.82, 1.15)
                it.append(([*zip(qx - np.sin(a) * hw, qy + np.cos(a) * hw), *zip((qx + np.sin(a) * hw)[::-1], (qy - np.cos(a) * hw)[::-1])], g))
        for _ in range(420):
            p = ((r.integers(8) * 0.75 + 0.375 + r.normal(0, 0.05)) * px, r.uniform(0, size))
            for a in r.uniform(0, 6.28, 4): it.append(([p, (p[0] + np.cos(a) * 0.10 * px, p[1] + np.sin(a) * 0.10 * px), (p[0] + np.cos(a + .25) * 0.09 * px, p[1] + np.sin(a + .25) * 0.09 * px)], np.array([160, 146, 96.0]) * r.uniform(.85, 1.1)))
        im = Image.new('RGB', (size, size), (38, 44, 20)); d = ImageDraw.Draw(im)
        for p, c in it:
            xs = [q[0] for q in p]; ys = [q[1] for q in p]
            for ox in (0, size, -size):
                for oy in (0, size, -size):
                    if max(xs) + ox >= 0 and min(xs) + ox < size and max(ys) + oy >= 0 and min(ys) + oy < size: d.polygon([(a + ox, b + oy) for a, b in p], fill=tuple(int(np.clip(v, 0, 255)) for v in c))
        img = np.asarray(im, np.float32) * (1 + 0.05 * n(1.0, 2))[..., None]
    elif kind == 'wheattop':
        f = n(0.1, 3); g = n(0.35, 4, 0.5); img = np.array([188, 159, 96.0]) * (1 + 0.13 * f + 0.07 * g + 0.04 * n(1.1, 5))[..., None]; tram = np.exp(-((np.abs(x - 3.0) - 0.9) / 0.13) ** 2); img = img * (1 - 0.32 * tram[..., None])
    elif kind == 'stubble':          # rows of cut straw every 15 cm, chaff, earth between
        row = np.exp(-(((x + 0.006 * n(1.0, 6, 3)) % 0.15 - 0.075) / 0.028) ** 2) * smooth(-1.3, 0.2, n(0.15, 7)); chaff = smooth(0.1, 1.5, n(0.5, 8) + 0.6 * n(1.2, 9)); k = np.clip(0.80 * row + 0.40 * chaff + 0.30, 0, 1)[..., None]
        green = (smooth(1.2, 2.0, n(1.0, 10)) * 0.45)[..., None]; img = soil * (1 - k) + np.array([186, 161, 108.0]) * (1 + 0.12 * n(0.1, 11))[..., None] * k; img = img * (1 - green) + GREEN * green
    elif kind == 'plough':          # clods and furrows every 50 cm
        f = np.sin(2 * np.pi * (x + 0.035 * n(0.9, 12, 2)) / 0.5); clod = n(0.45, 13); img = np.array([116, 93, 71.0]) * (soil / np.array([122, 102, 80.0])) ** 1.15 * (1 + 0.15 * f + 0.10 * clod)[..., None] * (1 - 0.30 * smooth(0.9, 2.2, n(0.3, 14)))[..., None]
    else:          # 'rows': eight rows of low green leaves
        d = np.abs(x % 0.75 - 0.375); e = d + 0.07 * n(0.5, 15) + 0.05 * n(0.15, 16); k = smooth(0.34, 0.25, e)[..., None]; leaf = np.array([84, 110, 47.0]) * (1 + 0.26 * n(0.2, 17) + 0.10 * n(0.7, 18))[..., None] * (0.60 + 0.44 * smooth(0.34, 0.02, d))[..., None]; img = soil * (0.90 - 0.25 * smooth(0.36, 0.22, d))[..., None] * (1 - k) + leaf * k
    return np.clip(img, 0, 255).astype(np.uint8)


def hay(photo=True, size=2048, side=15.0):
    """a meadow just cut: swaths three metres wide, one lighter than the other as the machine went and came back, with some dry grass left on the ground"""
    g = road_tex._ground('lawn', 14.0, size, photo); n = lambda b, s, st=1.0: noise(size, size, side, side, b, 1300 + s, st); x = ((np.arange(size, dtype=np.float32) + .5) / size * side)[None]; p = (x + 0.05 * n(1.2, 1, 3)) % 6.0; up = smooth(-0.12, 0.12, p - 1.5) * smooth(0.12, -0.12, p - 4.5)
    img = g * (0.95 + 0.085 * up[..., None]) * (1 + 0.05 * n(0.9, 2))[..., None]; dry = (smooth(0.55, 0.10, np.abs((x + 0.08 * n(1.0, 3, 2)) % 3.0 - 1.5)) * smooth(-0.2, 1.2, n(0.35, 4)) * 0.75)[..., None]; img = img * (1 - dry) + np.array([152, 144, 92.0]) * (1 + 0.13 * n(0.1, 5))[..., None] * dry; return np.clip(img * np.array([1.05, 1.02, 0.92]), 0, 255).astype(np.uint8)


def yard(kind='concrete', photo=True, size=2048, side=16.0):
    """16 x 16 m of paved yard. concrete: slabs of 4 m with dark joints, some of another age, cracks, oil, water stains, grass in the joints; asphalt: worn grey, patches, sealed cracks"""
    n = lambda b, s, st=1.0: noise(size, size, side, side, b, 1400 + s, st); c = (np.arange(size, dtype=np.float32) + .5) / size * side; x, y = np.meshgrid(c, c); r = np.random.default_rng(41); s_ = lambda *a: road_tex._strokes(size, size, side, side, *a)
    if kind == 'concrete':
        i, j = (x // 4).astype(int), (y // 4).astype(int); tone = r.normal(1, 0.035, (4, 4))[j, i]; img = np.array([152, 147, 137.0]) * (1 + (grain('asphalt', size, size, side, side, photo) - 1) * 0.42) * (tone * (1 + 0.035 * n(1.2, 1) + 0.025 * n(0.5, 2)))[..., None]
        dx, dy = np.abs((x + 2) % 4 - 2), np.abs((y + 2) % 4 - 2); e = np.minimum(dx, dy) + 0.004 * n(0.6, 3); joint = smooth(0.022, 0.010, e); dirt = smooth(0.30, 0.0, e + 0.05 * n(0.7, 4)); img = img * (1 - 0.13 * dirt - 0.45 * joint)[..., None]
        weed = (smooth(0.06, 0.02, e) * smooth(1.0, 1.8, n(1.0, 5)) * 0.8)[..., None]; img = img * (1 - weed) + np.array([84, 92, 54.0]) * weed; img *= (1 - 0.38 * s_(10, 51, (1.0, 4.0), (0.006, 0.012), 0.5, 0.25))[..., None]
    else:
        img = np.array([112, 110, 106.0]) * (1 + (grain('asphalt', size, size, side, side, photo) - 1) * 1.15) * (1 + 0.04 * n(1.2, 6) + 0.03 * n(0.6, 7))[..., None]
        for _ in range(6):
            cx, cy, a, b = r.uniform(2, 14), r.uniform(2, 14), r.uniform(0.6, 1.8), r.uniform(0.6, 1.6); m = smooth(0.02, -0.02, np.maximum(np.abs(x - cx) - a, np.abs(y - cy) - b) + 0.012 * n(1.0, 8))[..., None]; img = img * (1 - m) + img * r.choice((0.88, 0.92, 1.06)) * m
        img *= (1 - 0.5 * s_(34, 52, (0.8, 4.0), (0.006, 0.014), 0.5, 0.35))[..., None]; k = s_(6, 53, (2, 6), (0.04, 0.06), 0.5, 0.15)[..., None]; img = img * (1 - 0.75 * k) + 62 * 0.75 * k; dust = (smooth(0.6, 2.0, n(1.3, 9)) * 0.45)[..., None]; img = img * (1 - dust) + DIRT * dust
    for _ in range(9):          # oil under what was parked
        cx, cy, z = r.uniform(1, 15), r.uniform(1, 15), r.uniform(0.12, 0.45); d = np.hypot(x - cx, (y - cy) * r.uniform(.7, 1.3)) + 0.06 * n(0.9, 10); img = img * (1 - r.uniform(0.18, 0.42) * smooth(z, z * 0.35, d))[..., None]
    img = img * (1 - 0.09 * smooth(0.5, 1.8, n(1.4, 11, 0.6)))[..., None]; return np.clip(img, 0, 255).astype(np.uint8)
