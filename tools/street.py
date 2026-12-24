"""Street furniture: one texture atlas (signs, colours, pylon lattice) and the geometry of every object.
Shapes only - positions come from OpenStreetMap in build_track.build_street()."""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont

N = 8; PX = 256                                   # 8 x 8 cells of 256 px
CELLS = {}
COL = {'zinc': (150, 154, 156), 'dark': (38, 41, 43), 'white': (232, 232, 226), 'black': (18, 18, 18), 'red': (176, 22, 24),
       'green_off': (16, 58, 34), 'red_off': (74, 14, 14), 'wood': (112, 84, 58), 'pole': (92, 98, 98), 'lamp': (236, 232, 210),
       'concrete': (165, 162, 154), 'cabinet': (128, 136, 128), 'bin': (52, 76, 58), 'wire': (48, 50, 52), 'reflector': (214, 60, 30)}
LIMITS = (30, 40, 50, 60, 70, 80, 90)


def _font(sz):
    for f in ('arialbd.ttf', 'DejaVuSans-Bold.ttf'):
        try: return ImageFont.truetype(f, sz)
        except OSError: pass
    return ImageFont.load_default()


def _faces():
    w, k, r, b = (240, 240, 236, 255), (20, 20, 20, 255), (190, 18, 24, 255), (16, 72, 158, 255); g = (128, 131, 133, 255)
    octo = lambda m: [(128 + (128 - m) * 1.08 * math.cos(math.radians(22.5 + 45 * i)), 128 + (128 - m) * 1.08 * math.sin(math.radians(22.5 + 45 * i))) for i in range(8)]
    tri = lambda m: [(4 + m * 1.7, 14 + m), (252 - m * 1.7, 14 + m), (128, 232 - m * 2)]

    def stop(d): d.polygon(octo(6), fill=w); d.polygon(octo(14), fill=r); d.text((128, 128), 'STOP', font=_font(76), fill=w, anchor='mm')
    def give(d): d.polygon(tri(0), fill=r); d.polygon(tri(26), fill=w)
    def back8(d): d.polygon(octo(6), fill=g)
    def back3(d): d.polygon(tri(0), fill=g)
    def back0(d): d.ellipse([4, 4, 252, 252], fill=g)
    def back4(d): d.rectangle([0, 0, 256, 256], fill=g)

    def cross(d):
        d.rectangle([0, 0, 256, 256], fill=w); d.rectangle([7, 7, 249, 249], fill=b); d.polygon([(128, 28), (232, 222), (24, 222)], fill=w)
        d.ellipse([117, 72, 139, 94], fill=k); d.line([(128, 94), (124, 146)], fill=k, width=20)
        d.line([(124, 144), (104, 194)], fill=k, width=12); d.line([(124, 144), (150, 194)], fill=k, width=12)
        d.line([(127, 104), (102, 132)], fill=k, width=9); d.line([(127, 104), (152, 130)], fill=k, width=9)
        for x in range(62, 200, 28): d.rectangle([x, 203, x + 15, 212], fill=k)

    def bus(d):
        d.rectangle([0, 0, 256, 256], fill=b); d.rounded_rectangle([44, 62, 212, 176], 16, fill=w)
        for x in (58, 98, 138, 178): d.rectangle([x, 78, x + 26, 114], fill=b)
        for x in (72, 156): d.ellipse([x, 160, x + 32, 192], fill=w, outline=b, width=6)
        d.text((128, 222), 'BUS', font=_font(44), fill=w, anchor='mm')

    def chev(d):
        d.rectangle([0, 0, 256, 256], fill=k); d.polygon([(206, 14), (132, 14), (50, 128), (132, 242), (206, 242), (124, 128)], fill=w)

    def lim(v):
        def f(d): d.ellipse([4, 4, 252, 252], fill=r); d.ellipse([36, 36, 220, 220], fill=w); d.text((128, 130), str(v), font=_font(112), fill=k, anchor='mm')
        return f

    def lattice(d):
        for x in (6, 250): d.line([(x, 0), (x, 256)], fill=(142, 146, 148, 255), width=13)
        for y in range(0, 256, 128):
            d.line([(6, y), (250, y + 128)], fill=(142, 146, 148, 255), width=9); d.line([(250, y), (6, y + 128)], fill=(142, 146, 148, 255), width=9)
            d.line([(6, y + 2), (250, y + 2)], fill=(142, 146, 148, 255), width=8)
    F = {'stop': stop, 'give': give, 'back8': back8, 'back3': back3, 'back0': back0, 'back4': back4, 'cross': cross, 'bus': bus, 'chev': chev, 'lattice': lattice}
    F.update({'lim%d' % v: lim(v) for v in LIMITS}); return F


for _i, _n in enumerate(list(COL) + ['stop', 'give', 'back8', 'back3', 'back0', 'back4', 'cross', 'bus', 'chev', 'lattice'] + ['lim%d' % v for v in LIMITS]):
    CELLS[_n] = (_i % N, _i // N)


def texture():
    """RGBA atlas: alpha = shape of the sign"""
    A = Image.new('RGBA', (N * PX, N * PX), (128, 131, 133, 0)); F = _faces()
    rn = np.random.default_rng(12)
    for n, (cx, cy) in CELLS.items():
        c = Image.new('RGBA', (PX, PX), (COL[n] + (255,)) if n in COL else (128, 131, 133, 0))
        if n in COL:          # weathered: blotches and runs
            w = np.asarray(Image.fromarray(rn.random((16, 16)).astype(np.float32)).resize((PX, PX), Image.BICUBIC)) - 0.5 + 0.6 * (np.asarray(Image.fromarray(rn.random((4, 40)).astype(np.float32)).resize((PX, PX), Image.BICUBIC)) - 0.5); c = Image.fromarray(np.dstack([np.clip(np.array(COL[n]) * (1 + 0.16 * w)[..., None], 0, 255), np.full((PX, PX), 255)]).astype(np.uint8), 'RGBA')
        if n in F: F[n](ImageDraw.Draw(c))
        A.paste(c, (cx * PX, cy * PX))
    return np.asarray(A)


def uv(cell, u, v):
    cx, cy = CELLS[cell]; m = 0.02 if cell in COL else 0.004
    return np.c_[(cx + m + np.asarray(u, float) * (1 - 2 * m)) / N, (cy + m + np.asarray(v, float) * (1 - 2 * m)) / N]


class Geo:
    """triangle soup of one material"""
    def __init__(self): self.P = []; self.N = []; self.U = []; self.I = []; self.n = 0

    def _add(self, P, nr, U, I):
        P = np.asarray(P, float); I = np.asarray(I).reshape(-1, 3).copy(); nr = np.asarray(nr, float); nr = np.broadcast_to(nr, P.shape)
        fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]); bad = (fn * nr[I[:, 0]]).sum(1) < 0; I[bad] = I[bad][:, [0, 2, 1]]
        self.P.append(P); self.N.append(nr); self.U.append(U); self.I.append(I.reshape(-1) + self.n); self.n += len(P)

    def quad(self, c, rt, up, nr, cell, flip=False):
        """board: centre, half vectors right / up, facing"""
        c, rt, up = (np.asarray(v, float) for v in (c, rt, up)); u = [1, 0, 0, 1] if flip else [0, 1, 1, 0]
        self._add([c - rt - up, c + rt - up, c + rt + up, c - rt + up], nr, uv(cell, u, [1, 1, 0, 0]), [0, 1, 2, 0, 2, 3])

    def tube(self, a, b, ra, rb, cell, k=6):
        a, b = np.asarray(a, float), np.asarray(b, float); ax = b - a; ax /= np.linalg.norm(ax) + 1e-9
        s = np.cross(ax, [0, 0, 1.0] if abs(ax[2]) < 0.9 else [1.0, 0, 0]); s /= np.linalg.norm(s); t = np.cross(ax, s)
        an = np.arange(k + 1) * 2 * np.pi / k; d = np.cos(an)[:, None] * s + np.sin(an)[:, None] * t
        I = [q for i in range(k) for q in (i, i + 1, k + 2 + i, i, k + 2 + i, k + 1 + i)]
        self._add(np.r_[a + d * ra, b + d * rb], np.r_[d, d], uv(cell, np.r_[an, an] / 7, np.r_[np.zeros(k + 1), np.ones(k + 1)]), I)

    def box(self, c, f, sz, cell):
        """box centred at c, f = forward, sz = (width, height, depth)"""
        f = np.asarray(f, float); r = np.array([f[2], 0, -f[0]]); u = np.array([0, 1.0, 0]); c = np.asarray(c, float); w, h, d = np.asarray(sz) / 2
        for n, a, b, o in ((f, r * w, u * h, d), (-f, r * w, u * h, d), (r, f * d, u * h, w), (-r, f * d, u * h, w), (u, r * w, f * d, h), (-u, r * w, f * d, h)):
            self.quad(c + n * o, a, b, n, cell)

    def disc(self, c, f, r, cell, k=12):
        f = np.asarray(f, float); s = np.array([f[2], 0, -f[0]]); an = np.arange(k) * 2 * np.pi / k
        P = np.r_[[c], np.asarray(c) + r * (np.cos(an)[:, None] * s + np.sin(an)[:, None] * np.array([0, 1.0, 0]))]
        self._add(P, f, uv(cell, np.full(k + 1, .5), np.full(k + 1, .5)), [q for i in range(k) for q in (0, 1 + i, 1 + (i + 1) % k)])

    def arrays(self): return np.concatenate(self.P), np.concatenate(self.N), np.concatenate(self.U), np.concatenate(self.I).astype(np.int64)


UP = np.array([0, 1.0, 0])
BACK = {'stop': 'back8', 'give': 'back3', 'cross': 'back4', 'bus': 'back4', 'chev': 'back4'}


def sign(g, p, f, cell, size=0.6, y=1.9, both=False, flip=False):
    """post with a board; p = foot, f = direction the face looks at"""
    f = np.asarray(f, float); r = np.array([-f[2], 0, f[0]]) * size / 2 * -1; c = np.asarray(p, float) + UP * (y + size / 2)
    r = np.cross(UP, f) * size / 2
    g.tube(np.asarray(p) - UP * 0.4, c + UP * size * 0.4, 0.03, 0.03, 'zinc')
    g.quad(c + f * 0.045, r, UP * size / 2, f, cell, flip)
    if both: g.quad(c - f * 0.045, -r, UP * size / 2, -f, cell, flip)
    else: g.quad(c + f * 0.04, r, UP * size / 2, -f, BACK.get(cell, 'back0'))


def traffic_light(g, amber, p, f, arm=None):
    """three-lamp head on a post, amber lit (flashing-amber state of a closed road); arm = vector to a second head over the lane"""
    p, f = np.asarray(p, float), np.asarray(f, float)
    heads = [p + UP * 2.75 + f * 0.14]
    g.tube(p - UP * 0.4, p + UP * 3.4, 0.06, 0.05, 'pole', 8)
    if arm is not None:
        a = np.asarray(arm, float); g.tube(p + UP * 3.3, p + UP * 5.9, 0.055, 0.05, 'pole', 8); g.tube(p + UP * 5.9, p + UP * 6.0 + a, 0.05, 0.035, 'pole', 8)
        heads.append(p + a + UP * 5.55 + f * 0.05)
    for c in heads:
        g.box(c, f, (0.32, 0.96, 0.2), 'dark'); g.quad(c - f * 0.12, np.cross(UP, f) * 0.3, UP * 0.62, f, 'black')
        for dy, cell in ((0.3, 'red_off'), (0.0, None), (-0.3, 'green_off')):
            q = c + UP * dy + f * 0.106; (amber if cell is None else g).disc(q, f, 0.105, cell or 'lamp')
            g.box(q + UP * 0.115 + f * 0.07, f, (0.23, 0.015, 0.15), 'dark')


def street_lamp(g, p, to_road, h=8.0, glow=None):
    """tapered galvanised pole with a wider foot and its door, bent arm, flat LED head; glow = geometry of the lit glass"""
    p, d = np.asarray(p, float), np.asarray(to_road, float); arm = 1.3 if h > 6 else 0.35; top = p + UP * h
    g.tube(p - UP * 0.4, p + UP * 1.0, 0.085, 0.082, 'zinc'); g.tube(p + UP * 1.0, top, 0.066, 0.042, 'zinc'); g.quad(p + UP * 0.62 - d * 0.088, np.cross(UP, -d) * 0.04, UP * 0.14, -d, 'pole')
    a = top + UP * 0.12 + d * arm * 0.25; b = top + UP * 0.18 + d * arm; g.tube(top, a, 0.042, 0.036, 'zinc', 4); g.tube(a, b, 0.036, 0.03, 'zinc', 4)
    c = b + d * 0.25; g.box(c + UP * 0.03, d, (0.30, 0.07, 0.72), 'pole'); (glow or g).quad(c - UP * 0.012, np.cross(UP, d) * 0.11, d * 0.27, -UP, 'lamp')


def delineator(g, p, f):
    """Italian 'delineatore normale': white post, slanted black band, reflector"""
    p = np.asarray(p, float); g.box(p + UP * 0.38, f, (0.1, 1.0, 0.1), 'white'); g.box(p + UP * 0.72, f, (0.106, 0.25, 0.106), 'black')
    g.quad(p + UP * 0.72 + np.asarray(f) * 0.056, np.cross(UP, f) * 0.025, UP * 0.05, f, 'reflector')


def bench(g, p, f):
    g.box(p + UP * 0.45, f, (1.7, 0.06, 0.45), 'wood'); g.box(p + UP * 0.75 - np.asarray(f) * 0.22, f, (1.7, 0.35, 0.05), 'wood')
    r = np.cross(UP, f)
    for s in (-0.65, 0.65): g.box(p + r * s + UP * 0.15, f, (0.07, 0.65, 0.4), 'dark')


def level_crossing(g, p, f, over, width):
    """St Andrew's cross with its two lamps, facing f; width > 0: also a half barrier for a road that wide, raised. over: towards the road"""
    p, f, o = (np.asarray(v, float) for v in (p, f, over)); c = p + UP * 2.75 + f * 0.07; g.tube(p - UP * 0.4, p + UP * 3.2, 0.045, 0.045, 'zinc')
    for sg in (1, -1):
        a = o * math.cos(math.radians(32)) + UP * sg * math.sin(math.radians(32)); b = np.cross(f, a); q = c + f * 0.012 * sg
        for d, cell in ((f, 'white'), (-f, 'zinc')): g.quad(q, a * 0.60, b * 0.075, d, cell)
        for e in (1, -1): g.quad(q + a * 0.52 * e + f * 0.004, a * 0.08, b * 0.075, f, 'red')
    g.box(p + UP * 2.12 + f * 0.05, f, (0.62, 0.30, 0.06), 'black')
    for s in (-0.16, 0.16): g.disc(p + UP * 2.12 + f * 0.085 + o * s, f, 0.095, 'red_off')
    if width <= 0: return
    b = p - f * 0.9; g.box(b + UP * 0.45, f, (0.42, 1.3, 0.42), 'cabinet'); a = UP * math.sin(math.radians(80)) + o * math.cos(math.radians(80)); s = b + UP * 1.0 + f * 0.27; L = min(max(width * 0.55, 2.4), 6.0); n = max(3, int(round(L / 0.6)))
    for k in range(n): g.tube(s + a * L * k / n, s + a * L * (k + 1) / n, 0.05, 0.05, 'red' if k % 2 else 'white', 5)
    g.box(s - a * 0.45, f, (0.28, 0.5, 0.14), 'dark')


def pylon(g, p, along, h=30.0):
    """lattice tower: four tapering faces and three cross-arms; returns the wire attachment points"""
    p = np.asarray(p, float); a = np.array([along[0], 0, along[1]]); r = np.cross(UP, a); hb, ht = h * 0.085, h * 0.018; n = 6
    for k in range(n):
        y0, y1 = h * k / n, h * (k + 1) / n; w0, w1 = (hb + (ht - hb) * min(1, y / (h * 0.75)) for y in (y0, y1))
        for d, s in ((a, r), (-a, r), (r, a), (-r, a)):
            P = [p + UP * y0 + d * w0 - s * w0, p + UP * y0 + d * w0 + s * w0, p + UP * y1 + d * w1 + s * w1, p + UP * y1 + d * w1 - s * w1]
            for sg in (1, -1): g._add(P, d * sg, uv('lattice', [0, 1, 1, 0], [1, 1, 0, 0]), [0, 1, 2, 0, 2, 3])
    out = []
    for y, w in ((0.70, 0.15), (0.82, 0.12), (0.94, 0.09)):
        for s in (1, -1):
            tip = p + UP * h * y + r * s * h * w; g.tube(p + UP * h * (y + 0.025), tip, 0.13, 0.06, 'zinc', 4); g.tube(p + UP * h * (y - 0.01), tip, 0.1, 0.06, 'zinc', 4); out.append(tip - UP * h * 0.03)
    return out


def wire(g, a, b, sag=0.03, r=0.035):
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); t = np.linspace(0, 1, max(3, int(L / 25) + 2))
    q = a + (b - a) * t[:, None] - UP * (4 * sag * L * t * (1 - t))[:, None]
    for i in range(len(q) - 1): g.tube(q[i], q[i + 1], r, r, 'wire', 3)
