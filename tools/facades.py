"""Walls, roofs and metalwork of the scenery: texture atlases (procedural + CC0 photo detail) and the light geometry that goes with them.

A wall is a grid of modules (about 3.2 m wide, one storey high) and every module shows one cell of a 4 x 4 atlas: the same house has
open and closed shutters, curtains, a blank bay, one front door. Cells with a hole (OPEN) are really recessed on the walls near the road.
All the atlases of a family share the drawing: one normal map and one map of gloss and reflection serve every plaster colour.
Used by build_track.build_buildings(); nothing here knows about roads or OpenStreetMap."""
import functools, math, re, struct
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d
import dds, textures

N, PX = 4, 512                       # cells per side, pixels per cell
CW, CH = 3.2, 2.9                    # metres shown by a cell (warehouse cells: WW x WH)
WW, WH = 5.0, 4.6
HOUSE = [((206, 188, 152), (56, 78, 56)), ((196, 158, 104), (88, 62, 44)), ((198, 164, 142), (62, 84, 68)), ((206, 200, 186), (98, 72, 52)),
         ((206, 180, 122), (54, 74, 60)), ((190, 140, 108), (92, 54, 44))]          # plaster, shutters
FLAT = [((198, 192, 179), (164, 160, 148)), ((194, 166, 126), (144, 122, 96)), ((182, 166, 152), (190, 186, 176))]          # plaster, roller shutters
WARE = [((196, 199, 200), (62, 84, 110)), ((206, 199, 182), (118, 44, 38))]          # cladding, doors
WARE_GREEN = ((72, 122, 84), (52, 88, 62))          # only where the stage file asks for it
CHURCH = [((190, 178, 154), (182, 174, 158)), ((200, 172, 132), (186, 178, 160))]          # plaster, stone
XW, XH = 4.0, 5.0                    # metres shown by a church cell (two rows only)
# cells: upper storeys in rows 0-1, ground floor in rows 2-3
UP_WIN, UP_BLANK, UP_BATH, UP_FRENCH = (0, 1, 2, 3, 7), 5, 4, 6
GR_WIN, GR_BLANK, GR_DOOR, GR_GARAGE, GR_SHOP, GR_LOW = (8, 9, 15), 12, 10, 11, 14, 13
STAIR = 7                            # flats: strip of glass blocks


# ------------------------------------------------------------------ texture files
def bc1(img):
    """opaque DXT1 with mip chain: half the size of DXT5"""
    img = np.dstack([np.clip(img, 0, 255).astype(np.uint8), np.full(img.shape[:2], 255, np.uint8)]); h, w = img.shape[:2]; mips = dds._mips(img)
    hdr = struct.pack('<4sIIIIIII', b'DDS ', 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000, h, w, max(1, w // 4) * max(1, h // 4) * 8, 0, len(mips)) + b'\0' * 44
    hdr += struct.pack('<II4sIIIII', 32, 0x4, b'DXT1', 0, 0, 0, 0, 0) + struct.pack('<IIIII', 0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    return hdr + b''.join(np.frombuffer(dds._bc3_level(m), np.uint8).reshape(-1, 16)[:, 8:].tobytes() for m in mips)


@functools.lru_cache(400)
def noise(w, h, beta, seed, stretch=1.0):
    """seamless noise, mean 0, deviation 1; stretch > 1: longer along y"""
    r = np.random.default_rng(seed); fx, fy = np.meshgrid(np.fft.fftfreq(w) * max(w, h), np.fft.fftfreq(h) * max(w, h) * stretch); f = np.hypot(fx, fy); f[0, 0] = 1
    s = np.fft.fft2(r.normal(size=(h, w))) / f ** beta; s[0, 0] = 0; n = np.real(np.fft.ifft2(s)); return (n - n.mean()) / (n.std() + 1e-9)


def photo(slot, w, h, reps, strength, on=True):
    """detail of a photo (mean 1), or 1 when it is not available"""
    d = textures.detail(slot, (w, h), reps, strength) if on else None
    return 1.0 if d is None else d


def normal_map(H, sx, sy, size=None):
    """height in metres -> DirectX normal map; sx, sy = pixels per metre"""
    gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) * sx / 2; gy = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) * sy / 2; n = np.dstack([np.clip(-gx, -1.2, 1.2), np.clip(-gy, -1.2, 1.2), np.ones_like(H)])
    if size: k = H.shape[0] // size; n = n.reshape(size, k, size, k, 3).mean((1, 3))
    return (n / np.linalg.norm(n, axis=2, keepdims=True) + 1) * 127.5


class Cell:
    """drawing of one module, in metres: x from the middle, y from the floor. C colour, H height over the wall, G gloss, R reflection"""
    def __init__(self, col, w, h, seed, on=True):
        self.w, self.h = w, h; self.r = np.random.default_rng(seed); self.base = np.array(col, float)
        self.C = np.ones((PX, PX, 3)) * self.base; self.H = np.zeros((PX, PX)); self.G = np.full((PX, PX), 0.10); self.R = np.zeros((PX, PX))

    def s(self, x0, x1, y0, y1):
        f = lambda x: int(np.clip(round((x / self.w + 0.5) * PX), 0, PX)); g = lambda y: int(np.clip(round((1 - y / self.h) * PX), 0, PX))
        return slice(g(y1), g(y0)), slice(f(x0), f(x1))

    def box(self, x0, x1, y0, y1, col=None, h=None, g=None, r=None):
        q = self.s(x0, x1, y0, y1)
        if col is not None: self.C[q] = col
        if h is not None: self.H[q] = h
        if g is not None: self.G[q] = g
        if r is not None: self.R[q] = r
        return q

    def glass(self, x0, x1, y0, y1, curtain=0.0, depth=-0.12, tone=1.0):
        """pane: dark room, the sky in the upper part, curtains at the sides"""
        q = self.box(x0, x1, y0, y1, h=depth, g=1.0, r=1.0); n = self.C[q].shape; v = np.linspace(0, 1, n[0])[:, None, None]; u = np.linspace(0, 1, n[1])[None, :, None]
        k = np.clip(1.25 - 1.5 * v - 0.35 * u + 0.08 * np.sin(u * 9 + self.r.uniform(0, 6)), 0, 1); c = (np.array([26, 29, 32]) * (1 - k) + np.array([104, 124, 142]) * k) * tone
        if curtain > 0:
            f = 0.86 + 0.14 * np.sin(u * 60 + 4 * np.sin(v * 3)); m = np.clip((np.maximum(curtain - u, u - 1 + curtain)) * 30, 0, 1) * 0.72; c = c * (1 - m) + np.array([186, 182, 170]) * f * m
        self.C[q] = c

    def window(self, x0, x1, y0, y1, frame=(226, 224, 216), curtain=0.0, leaves=2, bar=None, depth=-0.12, tone=1.0):
        self.glass(x0, x1, y0, y1, curtain, depth, tone); f = 0.055; kw = dict(col=frame, h=depth + 0.035, g=0.35, r=0.04)
        for a, b in ((x0, x0 + f), (x1 - f, x1)): self.box(a, b, y0, y1, **kw)
        for a, b in ((y0, y0 + f + .02), (y1 - f, y1)): self.box(x0, x1, a, b, **kw)
        for k in range(1, leaves): c = x0 + (x1 - x0) * k / leaves; self.box(c - 0.045, c + 0.045, y0, y1, **kw)
        if bar: self.box(x0, x1, y0 + bar - 0.02, y0 + bar + 0.02, **kw)

    def surround(self, x0, x1, y0, y1, col, w=0.13, h=0.022, bottom=False):
        for a in ((x0 - w, x0, y0 - (w if bottom else 0), y1 + w), (x1, x1 + w, y0 - (w if bottom else 0), y1 + w), (x0, x1, y1, y1 + w)) + (((x0, x1, y0 - w, y0),) if bottom else ()): self.box(*a, col=col, h=h, g=0.12)

    def sill(self, x0, x1, y, col=(186, 180, 168)):
        self.box(x0 - 0.14, x1 + 0.14, y - 0.07, y, col=col, h=0.06, g=0.2)

    def drips(self, x0, x1, y, k=0.5, ln=1.1):
        """dirt washed down from a sill: strongest under its ends"""
        q = self.s(x0 - 0.2, x1 + 0.2, max(y - ln, 0), y - 0.07); a = self.C[q]; h, w = a.shape[:2]
        if not h or not w: return
        u = np.linspace(x0 - 0.2, x1 + 0.2, w); s = np.abs(noise(w, 8, 0.4, int(self.r.integers(1e6)))[0]) * 0.35 + 0.9 * np.exp(-((u - x0 + 0.12) / 0.045) ** 2) + 0.9 * np.exp(-((u - x1 - 0.12) / 0.045) ** 2)
        ln_ = np.clip(0.35 + 0.35 * np.abs(noise(w, 8, 0.5, int(self.r.integers(1e6)))[0]), 0.15, 1); v = np.linspace(0, 1, h)[:, None]
        m = np.clip(1 - v / ln_[None], 0, 1) * np.clip(s, 0, 1.2)[None] * k; self.C[q] = a * (1 - 0.42 * m[..., None]) * (1 - np.array([0, .02, .05]) * m[..., None])

    def shutter(self, x0, x1, y0, y1, col, h=0.035, slats=True):
        c = np.array(col, float) * self.r.uniform(0.9, 1.1); q = self.box(x0, x1, y0, y1, col=c, h=h, g=0.25); f = 0.06
        if slats:
            p = self.s(x0 + f, x1 - f, y0 + f, y1 - f); n = self.C[p].shape[0]; y = np.arange(n) / PX * self.h / 0.052 % 1; self.C[p] = c * (0.62 + 0.5 * y)[:, None, None]; self.H[p] = h - 0.016 * y[:, None]
            self.box(x0, x1, (y0 + y1) / 2 - 0.035, (y0 + y1) / 2 + 0.035, col=c, h=h)
        fade = noise(*self.C[q].shape[1::-1], 0.9, int(self.r.integers(1e6)), 3.0); self.C[q] *= (1 + 0.05 * fade)[..., None]

    def roller(self, x0, x1, y0, y1, down, col, depth=-0.07):
        """roller shutter let down over a part of the opening"""
        y = y1 - (y1 - y0) * down
        if down <= 0: return
        q = self.box(x0, x1, y, y1, col=np.array(col, float), h=depth, g=0.25, r=0.02); n = self.C[q].shape[0]; t = np.arange(n) / PX * self.h / 0.05 % 1; self.C[q] *= (0.78 + 0.27 * np.sin(t * math.pi))[:, None, None]; self.H[q] += 0.006 * np.sin(t * math.pi)[:, None]
        self.box(x0, x1, y - 0.02, y + 0.02, col=np.array(col) * 0.7)

    def shade(self):
        """light that a flat wall would not show: dark corners round what sticks out, a soft shadow below it"""
        H = self.H; oc = np.clip(gaussian_filter(H, 5) - H, 0, 0.06) / 0.06 * 0.40; sh = np.zeros_like(H)
        for k in (3, 6, 10, 15, 20): d = np.roll(H, k, 0); d[:k] = H[:k]; sh = np.maximum(sh, np.clip(d - H - k * 0.0035, 0, 0.05) / 0.05)
        self.C *= (1 - np.clip(oc + 0.42 * gaussian_filter(sh, 1.2), 0, 0.62))[..., None]


@functools.lru_cache(4)
def plaster(col, seed, on, strong=1.0):
    """tileable plaster of a cell: tone and grain; also its height"""
    n = noise(PX, PX, 1.0, seed) * 0.5 + noise(PX, PX, 0.6, seed + 1) * 0.5; g = noise(PX, PX, 0.15, seed + 2); v = noise(PX, PX, 1.0, seed + 3, 5.0)          # clouds, grain, vertical wash marks
    d = 1 + strong * (0.018 * n + 0.016 * g + 0.018 * v); c = np.array(col, float) * d[..., None]; c = c * (1 + np.array([.010, 0, -.018]) * np.clip(n, -2, 2)[..., None]); p = photo('plaster', PX, PX, (2, 2), 0.6, on)
    return c * p, 0.0012 * g + 0.002 * n


def damp(c, seed, top=0.75, k=1.0):
    """foot of a wall: splash marks, rising damp, a little green. The same at both sides of the cell"""
    y = (1 - np.arange(PX) / PX)[:, None] * c.h; e = noise(PX, 8, 1.1, seed)[0] * 0.08 + noise(PX, 8, 0.4, seed + 1)[0] * 0.02; m = np.clip((top + e[None] - y) / 0.35, 0, 1) * k; m2 = np.clip((0.22 + e[None] - y) / 0.3, 0, 1) * k; dry = (c.H > -0.03)[..., None]
    c.C *= 1 - (0.15 * m[..., None] + m2[..., None] * np.array([0.17, 0.155, 0.19])) * np.where(dry, 1, 0.35); c.C *= (1 + 0.05 * m * noise(PX, PX, 0.7, seed + 2))[..., None]


def _house(k, col, sh, on):
    c = Cell(col, CW, CH, 40 + k); c.C, h0 = plaster(col, 7, on); c.C = c.C.copy(); st = np.array([196, 190, 178.]); white = (228, 226, 218); wood = (112, 78, 52); fr = wood if sum(sh) % 3 == 0 else white; lt = np.clip(np.array(col) * 1.10 + 8, 0, 244)
    if k == 5: c.H += h0; return c
    def win(cu, y0=0.95, y1=2.32, w=0.52, leaves=2, sills=True, tone=1.0, surr=None):
        c.surround(-w, w, y0, y1, surr if surr is not None else lt, 0.10, 0.012); c.window(-w, w, y0, y1, fr, cu, leaves, (y1 - y0) * 0.62 if cu < 0.3 else None, tone=tone)
        if sills: c.sill(-w, w, y0); c.drips(-w, w, y0, 0.55)
        return w, y0, y1
    def leaf(w, y0, y1, **q):
        c.shutter(-w - 0.50, -w - 0.02, y0, y1, sh, **q); c.shutter(w + 0.02, w + 0.50, y0, y1, sh, **q)
    if k == 0: a = win(0.30); leaf(*a)
    elif k == 1: a = win(0.0, tone=0.8); c.shutter(-a[0], 0, a[1], a[2], sh, h=-0.01); c.shutter(a[0] + 0.02, a[0] + 0.50, a[1], a[2], sh)          # one leaf closed
    elif k == 2: a = win(0.0); c.shutter(-a[0], -0.01, a[1], a[2], sh, h=-0.01); c.shutter(0.01, a[0], a[1], a[2], sh, h=-0.01)
    elif k == 3: win(0.46, w=0.50, surr=st)
    elif k == 4: win(0.0, 1.45, 2.15, 0.30, 1, tone=1.1); c.C[c.s(-.3, .3, 1.45, 2.15)] *= 1.25
    elif k == 6: a = win(0.22, 0.04, 2.32, 0.55, sills=False); leaf(*a)
    elif k == 7: a = win(0.0, tone=1.15); leaf(*a)
    elif k == 8: a = win(0.34, 0.95, 2.28); leaf(*a)
    elif k == 9:
        win(0.10, 1.0, 2.2, 0.50, surr=st, tone=0.75)
        for x in np.linspace(-0.44, 0.44, 7): c.box(x - 0.012, x + 0.012, 1.0, 2.2, (46, 46, 46), 0.0, 0.2, 0.0)
        for y in (1.25, 1.6, 1.95): c.box(-0.5, 0.5, y - 0.012, y + 0.012, (46, 46, 46), 0.005, 0.2, 0.0)
    elif k == 10:                    # front door: two panelled leaves, light above
        c.surround(-0.56, 0.56, 0, 2.38, st, 0.17, 0.03); d = np.array(wood) * (1.0 if sum(sh) % 2 else 0.75); c.box(-0.56, 0.56, 0, 2.38, d, -0.16, 0.3, 0.02); c.glass(-0.48, 0.48, 2.02, 2.32, 0, -0.17, 0.8)
        for x in (-0.27, 0.27):
            for y0, y1 in ((0.18, 0.72), (0.84, 1.90)): c.box(x - 0.19, x + 0.19, y0, y1, d * 0.80, -0.18); c.box(x - 0.15, x + 0.15, y0 + 0.04, y1 - 0.04, d * 1.08, -0.165)
        c.box(-0.012, 0.012, 0, 2.0, d * 0.5, -0.17); c.box(0.05, 0.09, 0.98, 1.10, (176, 150, 84), -0.12, 0.9, 0.3); c.box(-0.75, 0.75, 0, 0.12, st * 0.86, 0.05); c.box(0.86, 1.02, 1.45, 1.62, (92, 92, 90), 0.03, 0.5, 0.1); c.box(-0.98, -0.82, 1.85, 2.0, (222, 222, 214), 0.01, 0.5)
    elif k == 11:                    # up-and-over garage door
        c.surround(-1.2, 1.2, 0, 2.15, lt, 0.12, 0.015); d = np.array((166, 160, 146) if sum(sh) % 2 else (120, 84, 58), float); c.box(-1.2, 1.2, 0, 2.15, d, -0.14, 0.3, 0.02)
        q = c.s(-1.2, 1.2, 0.04, 2.1); t = np.arange(c.C[q].shape[1]) / PX * CW / 0.115 % 1; c.C[q] *= np.where(t < 0.1, 0.62, 0.97 + 0.05 * t)[None, :, None]; c.H[q] += np.where(t < 0.1, -0.008, 0)[None]; c.box(-1.2, 1.2, 1.03, 1.07, d * 0.6); c.box(-0.06, 0.06, 0.92, 1.0, (60, 60, 60), -0.11)
        c.C[c.s(-1.2, 1.2, 0, 0.3)] *= np.linspace(1, 0.72, len(c.C[c.s(-1.2, 1.2, 0, 0.3)]))[:, None, None]
    elif k == 13:                    # low storey: two small windows with a grille
        for x in (-0.75, 0.75): c.window(x - 0.36, x + 0.36, 1.25, 1.80, fr, 0, 1, tone=0.8); c.sill(x - 0.36, x + 0.36, 1.25); c.drips(x - 0.36, x + 0.36, 1.25, 0.6, 0.9)
    elif k == 14:                    # shop front without a name: glass, a door, an awning folded over it
        a = (58, 62, 64); c.box(-1.42, 1.42, 0, 2.55, st * 0.93, 0.02); c.glass(-1.32, 0.42, 0.42, 2.12, 0, -0.10, 1.05); c.glass(0.52, 1.32, 0.10, 2.12, 0, -0.10, 0.9); c.C[c.s(-1.2, 0.3, 0.45, 1.05)] = c.C[c.s(-1.2, 0.3, 0.45, 1.05)] * 0.5 + np.array([150, 132, 104]) * 0.5 * c.r.uniform(0.7, 1.2)
        for x in (-1.37, -0.45, 0.47, 1.37): c.box(x - 0.04, x + 0.04, 0.05, 2.15, a, -0.05, 0.5, 0.1)
        for y in (0.38, 2.12): c.box(-1.4, 1.4, y - 0.04, y + 0.04, a, -0.05, 0.5, 0.1)
        c.box(-1.42, 1.42, 2.18, 2.50, np.array(sh) * 1.15, 0.06, 0.2); c.box(-1.42, 1.42, 2.14, 2.20, np.array(sh) * 0.8, 0.09)
    elif k == 15: a = win(0.0, 0.95, 2.28); c.shutter(-a[0], -0.01, a[1], a[2], sh, h=-0.01); c.shutter(0.01, a[0], a[1], a[2], sh, h=-0.01)
    c.H += h0; return c


def _flat(k, col, ro, on):
    c = Cell(col, CW, CH, 70 + k); c.C, h0 = plaster(col, 27, on, 0.9); c.C = c.C.copy(); al = (206, 206, 202); ds = (70, 62, 54); st = np.array([188, 184, 174.])
    if k < 8:                        # floor slab in sight, the same in every upper cell
        c.box(-1.7, 1.7, 0, 0.10, np.array(col) * 0.90, 0.012)
    def win(w, y0, y1, down, cu, leaves, frame=al, sill=True):
        c.box(-w - .02, w + .02, y0, y1 + .02, np.array(col) * 0.8, -0.05); c.window(-w, w, y0, y1, frame, cu, leaves, depth=-0.13); c.roller(-w, w, y0, y1, down, ro)
        if sill: c.sill(-w, w, y0, st); c.drips(-w, w, y0, 0.6)
    if k == 0: win(0.82, 0.98, 2.42, 0.22, 0.24, 2)
    elif k == 1: win(0.82, 0.98, 2.42, 0.62, 0.0, 2)
    elif k == 2: win(0.82, 0.98, 2.42, 1.0, 0.0, 2)
    elif k == 3: win(0.62, 0.98, 2.42, 0.12, 0.40, 2, ds)
    elif k == 4: win(0.34, 1.35, 2.42, 0.30, 0.0, 1)
    elif k == 6: win(0.98, 0.12, 2.42, 0.30, 0.22, 2, sill=False)
    elif k == 7:
        q = c.box(-0.6, 0.6, 0.0, 2.9, (128, 142, 138), -0.05, 0.8, 0.45); h, w = c.C[q].shape[:2]; y, x = np.mgrid[0:h, 0:w]; b = (((x / w * 6) % 1 < 0.1) | ((y / h * 15) % 1 < 0.1)); t = np.random.default_rng(5).uniform(0.8, 1.15, (15, 6))[(y * 15 // h), (x * 6 // w)]; c.C[q] *= np.where(b, 0.72, t)[..., None]
    elif k == 8: win(0.82, 0.98, 2.42, 0.35, 0.2, 2)
    elif k == 9: win(0.82, 0.98, 2.42, 1.0, 0.0, 2)
    elif k == 10:                    # glazed entrance with canopy
        c.box(-1.15, 1.15, 0, 2.5, st * 0.92, 0.015); c.window(-1.0, 1.0, 0.05, 2.3, (92, 80, 66), 0, 3, 2.0, depth=-0.18, tone=0.9); c.box(0.36, 0.40, 0.95, 1.25, (196, 192, 180), -0.1, 1, 0.3); c.box(-1.3, 1.3, 2.48, 2.60, st * 0.8, 0.10); c.box(1.22, 1.42, 1.25, 1.62, (150, 150, 146), 0.02, 0.8, 0.2)
    elif k == 11: d = np.array((150, 154, 152.)); c.box(-1.25, 1.25, 0, 2.2, d, -0.16, 0.35, 0.03); q = c.s(-1.25, 1.25, 0, 2.2); t = np.arange(c.C[q].shape[0]) / PX * CH / 0.11 % 1; c.C[q] *= (0.80 + 0.25 * t)[:, None, None]; c.H[q] += 0.01 * t[:, None]
    elif k == 13:
        for x in (-0.8, 0.8): c.window(x - 0.45, x + 0.45, 1.55, 2.05, al, 0, 1, tone=0.8); c.drips(x - 0.45, x + 0.45, 1.55, 0.5, 0.8)
    elif k == 14:
        a = (150, 152, 152); c.box(-1.55, 1.55, 0, 2.62, st * 0.95, 0.012); c.glass(-1.48, 0.55, 0.30, 2.2, 0, -0.12, 1.05); c.glass(0.62, 1.48, 0.05, 2.2, 0, -0.12, 0.9)
        for x in (-1.5, -0.45, 0.58, 1.5): c.box(x - 0.035, x + 0.035, 0.02, 2.22, a, -0.06, 0.6, 0.15)
        for y in (0.27, 2.2): c.box(-1.5, 1.5, y - 0.035, y + 0.035, a, -0.06, 0.6, 0.15)
        c.box(-1.5, 1.5, 2.24, 2.60, (120, 124, 126), 0.03, 0.4, 0.05)
    elif k == 15: win(0.62, 0.98, 2.42, 0.45, 0.0, 2, ds)
    c.H += h0; return c


def _ware(k, col, dr, on):
    """row 0 metal cladding, 1 concrete panels, 2 barn (rough plaster), 3 boards. Columns: plain, windows, big door, small door"""
    row, kind = divmod(k, 4); c = Cell(col, WW, WH, 90 + k); y = (1 - np.arange(PX) / PX)[:, None] * WH; x = (np.arange(PX) / PX)[None] * WW; gl = lambda *a, **q: c.window(*a, **q); dr = np.array(dr, float)
    if row == 0:
        t = x / (WW / 20) % 1; rib = np.clip(np.minimum(t, 1 - t) * 6 - 0.6, 0, 1); c.C *= (0.84 + 0.18 * rib)[..., None] * (1 + 0.02 * noise(PX, PX, 1.3, 3, 6.0))[..., None]; c.H = 0.03 * rib * np.ones((PX, 1)); c.G[:] = 0.5; c.R[:] = 0.10
        for h in (0.0, 3.6): c.box(-3, 3, h, h + (0.42 if h == 0 else 0.05), np.array((150, 150, 146)) if h == 0 else c.base * 0.7, 0.035, 0.1, 0.0)
        if kind == 1: gl(-2.5, 2.5, 2.65, 3.55, frame=(120, 124, 126), leaves=4, depth=-0.03)
        elif kind == 2:
            c.box(-1.9, 1.9, 0, 3.9, np.array(col) * 0.6, 0.05, 0.3); q = c.box(-1.75, 1.75, 0, 3.8, dr * 1.1, -0.05, 0.4, 0.05); t = np.arange(c.C[q].shape[0]) / PX * WH / 0.62 % 1; c.C[q] *= np.where(t < 0.05, 0.6, 1)[:, None, None]; c.H[q] -= np.where(t < 0.05, 0.01, 0)[:, None]; gl(-1.3, 1.3, 1.75, 2.15, frame=(60, 60, 60), leaves=4, depth=-0.06)
        elif kind == 3: c.box(-1.4, -0.4, 0, 2.15, dr, -0.03, 0.4, 0.05); c.box(-0.58, -0.5, 1.0, 1.05, (200, 200, 196), 0.0, 1, .3); gl(0.4, 1.9, 1.1, 2.3, frame=(120, 124, 126), leaves=2, depth=-0.03)
    elif row == 1:
        c.C[:] = np.array((186, 182, 172.)) * photo('concrete', PX, PX, (2, 2), 0.7, on); c.C *= (1 + 0.035 * noise(PX, PX, 1.3, 9, 5.0))[..., None]
        for j in (0.0, 1.55, 3.1): c.box(-3, 3, j, j + 0.03, np.array((112, 108, 100)), -0.015)
        c.box(-2.5, -2.48, 0, 4.6, (112, 108, 100), -0.015); c.box(2.48, 2.5, 0, 4.6, (112, 108, 100), -0.015)
        if kind == 1: gl(-2.3, 2.3, 2.5, 3.6, frame=(96, 100, 102), leaves=5, depth=-0.08); c.drips(-2.3, 2.3, 2.5, 0.6, 1.4)
        elif kind == 2: q = c.box(-1.8, 1.8, 0, 3.7, dr * 1.15, -0.12, 0.35, 0.04); t = np.arange(c.C[q].shape[0]) / PX * WH / 0.12 % 1; c.C[q] *= (0.78 + 0.28 * t)[:, None, None]; c.H[q] += 0.012 * t[:, None]
        elif kind == 3: c.box(-1.4, -0.4, 0, 2.15, dr, -0.08, 0.4, 0.05); gl(0.3, 2.0, 1.1, 2.3, frame=(96, 100, 102), leaves=2); c.sill(0.3, 2.0, 1.1); c.drips(0.3, 2.0, 1.1)
    elif row == 2:
        c.C, c.H = plaster((188, 170, 146) if sum(col) % 2 else (176, 168, 154), 47, on, 2.6); c.C, c.H = c.C.copy(), c.H.copy(); b = np.clip(noise(PX, PX, 1.2, 48) - 1.15, 0, 1)[..., None]; st = photo('stonewall', PX, PX, (2, 2), 1.0, on); c.C = c.C * (1 - b) + np.array((146, 134, 114)) * st * b; w = (96, 72, 50)
        if kind == 1:
            for a in (-1.25, 1.25): gl(a - 0.4, a + 0.4, 1.5, 2.35, frame=w, leaves=2, tone=0.6); c.surround(a - 0.4, a + 0.4, 1.5, 2.35, (168, 158, 140), 0.12); c.drips(a - .4, a + .4, 1.45, 0.8)
        elif kind in (2, 3):
            a = 1.6 if kind == 2 else 0.6; t1 = 3.4 if kind == 2 else 2.2; c.surround(-a, a, 0, t1, (160, 150, 134), 0.2, 0.02); q = c.box(-a, a, 0, t1, (104, 80, 58), -0.12, 0.15); t = np.arange(c.C[q].shape[1]) / PX * WW / 0.17; sd = np.random.default_rng(3).uniform(0.8, 1.15, 40); c.C[q] *= (np.where(t % 1 < 0.08, 0.5, 1) * sd[t.astype(int) % 40])[None, :, None]; c.box(-0.015, 0.015, 0, t1, (40, 32, 26), -0.13)
    else:
        t = x / 0.2; sd = np.random.default_rng(6).uniform(0.82, 1.14, 25); c.C[:] = np.array((132, 108, 82.)) * (np.where(t % 1 < 0.07, 0.5, 1) * sd[t.astype(int) % 25])[..., None]; c.C *= (1 + 0.09 * noise(PX, PX, 1.0, 12, 9.0))[..., None] * np.clip(0.80 + y / 9, 0, 1.1)[..., None]; c.H = np.where(t % 1 < 0.07, -0.012, 0.0) * np.ones((PX, 1))
        if kind == 1: gl(-0.6, 0.6, 1.2, 2.1, frame=(86, 66, 48), leaves=2, depth=-0.05, tone=0.7); c.surround(-0.6, 0.6, 1.2, 2.1, (112, 90, 68), 0.09, 0.02, True)
        elif kind in (2, 3): a = 1.45 if kind == 2 else 0.5; c.surround(-a, a, 0, 2.2, (98, 78, 58), 0.1, 0.02); c.C[c.s(-a, a, 0, 2.2)] *= 0.82; c.box(-0.012, 0.012, 0, 2.2, (40, 32, 26), -0.02)
    return c


def _church(k, col, st, on):
    """0 plaster, 1 tall arched window, 2 portal with pediment, 3 rose window, 4 opening of the belfry, 5 slit, 6 foot of a wall, 7 side door"""
    c = Cell(col, XW, XH, 120 + k); c.C, h0 = plaster(col, 57, on); c.C = c.C.copy(); st = np.array(st, float); Y, X = np.mgrid[0:PX, 0:PX]; X = (X + .5) / PX * XW - XW / 2; Y = XH - (Y + .5) / PX * XH; wood = np.array((96, 66, 44.))
    def arch(r, y0, y1, ry): return (np.abs(X) <= r) & (Y >= y0) & ((Y <= y1 - ry) | ((X / r) ** 2 + ((Y - y1 + ry) / ry) ** 2 <= 1))
    def fill(m, col_, h, g=0.12, r=0.0): c.C[m] = col_ if np.ndim(col_) < 3 else col_[m]; c.H[m] = h; c.G[m] = g; c.R[m] = r
    def lead(m, n=0.16):
        """leaded glass: small panes of different greys"""
        a, b = np.floor((X + Y) / n).astype(int), np.floor((X - Y) / n).astype(int); t = np.random.default_rng(8).uniform(0.7, 1.25, (64, 64))[a % 64, b % 64]; e = (((X + Y) / n % 1 < 0.12) | ((X - Y) / n % 1 < 0.12)); g = np.array((58, 70, 80.)) * (t * (0.8 + 0.12 * Y))[..., None]; fill(m, np.where(e[..., None], (34, 34, 34), g), -0.12, 0.9, 0.6)
    if k == 1:
        fill(arch(0.86, 0.50, 4.52, 0.68), st, 0.03); m = arch(0.62, 0.62, 4.30, 0.48); lead(m)
        for x in (0.0,): c.C[m & (np.abs(X - x) < 0.025)] = (40, 40, 40)
        for y in (1.6, 2.6, 3.6): c.C[m & (np.abs(Y - y) < 0.022)] = (40, 40, 40)
        c.sill(-0.80, 0.80, 0.56, st * 0.95); c.drips(-0.80, 0.80, 0.56, 0.6, 0.6)
    elif k == 2:
        c.box(-1.45, 1.45, 0, 0.16, st * 0.85, 0.10); c.box(-1.28, 1.28, 0.16, 3.62, st, 0.05); c.box(-1.42, 1.42, 3.40, 3.62, st * 1.04, 0.10)
        t = (Y > 3.62) & (Y < 4.45 - np.abs(X) * 0.56); fill(t, st * 1.03, 0.10); fill((Y > 3.72) & (Y < 4.30 - np.abs(X) * 0.56), st * 0.92, 0.05)
        c.box(-0.90, 0.90, 0.16, 3.22, wood, -0.16, 0.3, 0.02)
        for x in (-0.45, 0.45):
            for a, b in ((0.35, 1.05), (1.18, 2.05), (2.18, 3.05)): c.box(x - 0.34, x + 0.34, a, b, wood * 0.78, -0.185); c.box(x - 0.28, x + 0.28, a + 0.06, b - 0.06, wood * 1.10, -0.165)
        c.box(-0.014, 0.014, 0.16, 3.22, wood * 0.45, -0.18); c.box(0.06, 0.11, 1.35, 1.52, (170, 146, 84), -0.12, 0.9, 0.3)
    elif k == 3:
        r = np.hypot(X, (Y - 2.5) * 1.0); fill(r < 1.42, st, 0.05); fill(r < 1.30, st * 0.93, 0.02); lead(r < 1.10, 0.2); a = np.arctan2(Y - 2.5, X); fill((r < 1.10) & (r > 0.24) & (np.abs(np.sin(a * 4)) * r < 0.055 * 4), st * 0.95, -0.04); fill((r < 0.30) & (r > 0.20), st, -0.02); fill((r < 0.72) & (r > 0.64), st * 0.95, -0.04)
    elif k == 4:
        fill(arch(1.12, 0.55, 4.55, 0.95), st, 0.05); m = arch(0.88, 0.65, 4.32, 0.75); fill(m, np.array((30, 28, 27.)) * (0.7 + 0.25 * Y)[..., None], -0.3, 0.1)
        b = (np.abs(X) < 0.20 + 0.34 * np.clip((3.2 - Y) / 1.2, 0, 1) ** 2) & (Y > 2.0) & (Y < 3.25) & m; fill(b, np.array((104, 92, 62.)) * (0.75 + 0.5 * np.clip(0.4 - X, 0, 1))[..., None], -0.2, 0.7, 0.1); c.box(-0.88, 0.88, 3.25, 3.36, (66, 52, 40), -0.18)
        c.box(-0.88, 0.88, 1.42, 1.52, st, -0.02); q = c.s(-0.88, 0.88, 0.65, 1.42); p = np.abs((X[q] / 0.22) % 1 - 0.5) < 0.27; c.C[q] = np.where(p[..., None], st * 0.9, c.C[q]); c.H[q] = np.where(p, -0.05, -0.3); c.sill(-1.05, 1.05, 0.62, st)
    elif k == 5: c.box(-0.30, 0.30, 1.85, 3.55, st, 0.02); c.box(-0.16, 0.16, 2.0, 3.4, (26, 26, 28), -0.2); c.drips(-0.2, 0.2, 1.85, 0.5)
    elif k == 7: c.surround(-0.55, 0.55, 0, 2.3, st, 0.18, 0.03); c.box(-0.55, 0.55, 0, 2.3, wood, -0.14, 0.3); c.box(-0.012, 0.012, 0, 2.3, wood * 0.5, -0.15); [c.box(x - 0.2, x + 0.2, a, b, wood * 0.82, -0.155) for x in (-0.27, 0.27) for a, b in ((0.2, 1.0), (1.15, 2.1))]
    c.H += h0; return c


def atlas(family, k, what='color', on=True):
    """DXT1 of an atlas: colour, normal map or gloss / reflection map (the last two are the same for every colour of a family)"""
    fn, col, w, h = {'house': (_house, HOUSE, CW, CH), 'flat': (_flat, FLAT, CW, CH), 'ware': (_ware, WARE, WW, WH), 'church': (_church, CHURCH, XW, XH)}[family]; col = {**dict(enumerate(col)), 'green': WARE_GREEN}; rows = 2 if family == 'church' else N; out = np.zeros((rows * PX, N * PX, 3), np.float32)
    for i in range(N * rows):
        c = fn(i, *col[k], on); q = (slice(i // N * PX, i // N * PX + PX), slice(i % N * PX, i % N * PX + PX))
        if what == 'normal': out[q] = normal_map(c.H, PX / w, PX / h)
        elif what == 'maps': out[q] = np.dstack([0.12 + 0.88 * c.G, 0.15 + 0.85 * c.G, c.R]) * 255
        else:
            c.shade()
            if family == 'church':
                if i in (2, 6, 7): damp(c, 67, 0.9, 0.9)
            elif i >= 8 or family == 'ware': damp(c, 60 + (0 if family != 'ware' else i // 4), 0.75 if family != 'ware' else 0.6, 1.0 if family != 'ware' or i // 4 != 0 else 0.6)
            out[q] = c.C
    if what != 'color': f = 2 if what == 'normal' else 4; out = out.reshape(rows * PX // f, f, N * PX // f, f, 3).mean((1, 3))
    return bc1(out)


# ------------------------------------------------------------------ openings of the cells, for the relief of the walls near the road
def _op(x, y0, y1, d, sill=None, sh=None): return dict(o=(-x, x, y0, y1), d=d, sill=sill, sh=sh or [])


def _lv(w, y0, y1, side=(-1, 1)): return [(-w - 0.50, -w - 0.02, y0, y1) if s < 0 else (w + 0.02, w + 0.50, y0, y1) for s in side]


OPEN = {'house': {0: _op(.52, .95, 2.32, .15, .95, _lv(.52, .95, 2.32)), 1: _op(.52, .95, 2.32, .12, .95, _lv(.52, .95, 2.32, (1,))), 2: _op(.52, .95, 2.32, .05, .95), 3: _op(.50, .95, 2.32, .16, .95), 4: _op(.30, 1.45, 2.15, .15, 1.45),
                  6: _op(.55, .04, 2.32, .15, None, _lv(.55, .04, 2.32)), 7: _op(.52, .95, 2.32, .15, .95, _lv(.52, .95, 2.32)), 8: _op(.52, .95, 2.28, .15, .95, _lv(.52, .95, 2.28)), 9: _op(.50, 1.0, 2.2, .13, 1.0),
                  10: _op(.56, 0, 2.38, .18), 11: _op(1.2, 0, 2.15, .16), 14: _op(1.42, 0, 2.14, .12), 15: _op(.52, .95, 2.28, .05, .95)},
        'flat': {0: _op(.82, .98, 2.42, .16, .98), 1: _op(.82, .98, 2.42, .14, .98), 2: _op(.82, .98, 2.42, .10, .98), 3: _op(.62, .98, 2.42, .16, .98), 4: _op(.34, 1.35, 2.42, .14, 1.35), 6: _op(.98, .12, 2.42, .16), 8: _op(.82, .98, 2.42, .15, .98),
                 9: _op(.82, .98, 2.42, .10, .98), 10: _op(1.0, 0, 2.3, .25), 11: _op(1.25, 0, 2.2, .18), 14: _op(1.5, 0, 2.22, .14), 15: _op(.62, .98, 2.42, .14, .98)},
        'ware': {2: _op(1.75, 0, 3.8, .15), 6: _op(1.8, 0, 3.7, .2), 10: _op(1.6, 0, 3.4, .2), 5: _op(2.3, 2.5, 3.6, .14, 2.5)}}
LIT = {'house': (0, 3, 7, 8), 'flat': (0, 3, 8)}          # cells whose glass may have the light on at night


_HASH = np.random.default_rng(1).integers(-2 ** 40, 2 ** 40, 8)


class Quads:
    """rectangles by material; put() of build_buildings gets them in one go"""
    def __init__(self): self.q = {}
    def add(self, key, P, n, uv):
        a = self.q.setdefault(key, ([], [], [])); a[0].append(P); a[1].append(n); a[2].append(uv)
    def box(self, key, o, du, dv, u, y0, y1, d0, d1, uv, faces='futbs'):
        """box on a wall: along du from -u to u, out along dv from d0 to d1; f front, u underside, t top, s sides. uv = (u0, u1, v0 bottom, v1 top) for the front; the other faces take its colour"""
        p = lambda a, y, d: o + du * a + dv * d + np.array([0, y, 0]); c = [(uv[0] * .7 + uv[1] * .3, uv[2] * .5 + uv[3] * .5)] * 2 + [(uv[0] * .3 + uv[1] * .7, uv[2] * .5 + uv[3] * .5)] * 2; up = np.array([0, 1.0, 0])
        if 'f' in faces: self.add(key, [p(-u, y0, d1), p(u, y0, d1), p(u, y1, d1), p(-u, y1, d1)], dv, [(uv[0], uv[2]), (uv[1], uv[2]), (uv[1], uv[3]), (uv[0], uv[3])])
        if 't' in faces: self.add(key, [p(-u, y1, d1), p(u, y1, d1), p(u, y1, d0), p(-u, y1, d0)], up, c)
        if 'u' in faces: self.add(key, [p(-u, y0, d1), p(u, y0, d1), p(u, y0, d0), p(-u, y0, d0)], -up, c)
        if 's' in faces:
            for s in (-1, 1): self.add(key, [p(s * u, y0, d0), p(s * u, y0, d1), p(s * u, y1, d1), p(s * u, y1, d0)], du * s, c)
    def out(self, put):
        for key, (P, N_, U) in self.q.items():
            P, N_, U = np.array(P, float), np.array(N_, float), np.array(U, float); n = len(P); fn = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); I = np.arange(n)[:, None] * 4 + np.where(((fn * N_).sum(1) < 0)[:, None], [[0, 2, 1, 0, 3, 2]], [[0, 1, 2, 0, 2, 3]])
            P, N_, U, I = P.reshape(-1, 3), np.repeat(N_, 4, 0), U.reshape(-1, 2), I.reshape(-1)
            for a in range(0, n, 400):          # corners that are the same are written once
                m = slice(a * 4, a * 4 + 1600); p, q, u = P[m], N_[m], U[m]; r = np.round(np.c_[p * 1000, q * 50, u * 4000]).astype(np.int64); _, i, j = np.unique(r @ _HASH, return_index=True, return_inverse=True); put(key, p[i], q[i], u[i], j.reshape(-1)[I[a * 6:a * 6 + 2400] - a * 4])


def cell_uv(cell, w, h, rows=N):
    """function (x from the middle, y from the floor, in metres of the drawing) -> u, v in the atlas; stays off the neighbours"""
    cx, cy = cell % N, cell // N; m = 2.0 / PX
    return lambda x, y: ((cx + min(max(x / w + 0.5, m), 1 - m)) / N, (cy + min(max(1 - y / h, m), 1 - m)) / rows)


def module(Q, key, fam, cell, o, du, dv, w, y0, y1, near=False, lit=None, small=None):
    """one bay of a storey: o = middle of its foot on the wall line (height 0), du along the wall, dv out of it, w wide.
    near: the opening goes into the wall; sill and open shutters (key small) come out of it. lit: material of a pane with the light on"""
    W, H_ = (WW, WH) if fam == 'ware' else (CW, CH); U = cell_uv(cell, W, H_); sx, sy = max(w / W, 1.0), (y1 - y0) / H_; a = w / 2 / sx; p = lambda x, y, d=0.0: o + du * (x * sx) + dv * d + np.array([0, y0 + y * sy, 0])
    def rect(k_, x0, x1, b, t, d=0.0): Q.add(k_, [p(x0, b, d), p(x1, b, d), p(x1, t, d), p(x0, t, d)], dv, [U(x0, b), U(x1, b), U(x1, t), U(x0, t)])
    g = OPEN.get(fam, {}).get(cell) if near else None
    if g is None or a < g['o'][1] + 0.08: rect(key, -a, a, 0, H_); return
    x0, x1, b, t = g['o']; d = -g['d']; up = np.array([0, 1.0, 0]); O, J = [(-a, 0), (a, 0), (a, H_), (-a, H_)], [(x0, b), (x1, b), (x1, t), (x0, t)]
    for k in range(4):                       # frame around the hole (corners shared: see Quads.out)
        if k or b > 0.02: q = [O[k], O[(k + 1) % 4], J[(k + 1) % 4], J[k]]; Q.add(key, [p(*v) for v in q], dv, [U(*v) for v in q])
    if lit: Q.add(lit, [p(x0, b, d), p(x1, b, d), p(x1, t, d), p(x0, t, d)], dv, [(0, 1), (1, 1), (1, 0), (0, 0)])
    else: rect(key, x0, x1, b, t, d)
    c = [U(x0 - 0.05, (b + t) / 2)] * 4; f = [U(x0 + .1, b - 0.03 if g['sill'] else b + .05)] * 4
    for P, n in (([p(x0, b), p(x0, b, d), p(x0, t, d), p(x0, t)], du), ([p(x1, b), p(x1, b, d), p(x1, t, d), p(x1, t)], -du), ([p(x0, t), p(x1, t), p(x1, t, d), p(x0, t, d)], -up)): Q.add(key, P, n, c)
    if b > 0.02 and not g['sill']: Q.add(key, [p(x0, b), p(x1, b), p(x1, b, d), p(x0, b, d)], up, f)
    if not small: return
    if g['sill']: y = g['sill']; q = [*U(x0, y - .06), *U(x1, y - .015)]; Q.box(small, p(0, 0) - up * y0, du, dv, (x1 + 0.13) * sx, y0 + (y - 0.07) * sy, y0 + y * sy + 0.005, d, 0.075, (q[0], q[2], q[1], q[3]), 'fu' if cell < 8 else 'ft')
    for s0, s1, b0, t0 in g['sh']:
        if s0 < -a or s1 > a: continue
        q = [*U(s0, b0), *U(s1, t0)]; Q.box(small, p((s0 + s1) / 2, 0) - up * y0, du, dv, (s1 - s0) / 2 * sx, y0 + b0 * sy, y0 + t0 * sy, 0.012, 0.055, (q[0], q[2], q[1], q[3]), 'fs')


# ------------------------------------------------------------------ what a building is
_SHED = ('industrial', 'warehouse', 'manufacture', 'greenhouse', 'hangar', 'storage_tank'); _RURAL = ('barn', 'farm_auxiliary', 'stable', 'cowshed', 'sty', 'collapsed', 'ruins'); _BLOCK = ('apartments', 'dormitory', 'hotel', 'school', 'kindergarten', 'university', 'college', 'hospital', 'office', 'public', 'civic', 'government', 'retail', 'supermarket', 'sports_hall', 'sports_centre', 'sport', 'train_station', 'construction', 'parking', 'cinema', 'townhall', 'fire_station')
_HOME = ('house', 'detached', 'residential', 'semidetached_house', 'terrace', 'farm', 'villa', 'bungalow', 'cabin', 'monastery', 'presbytery', 'kiosk')
_WORK = re.compile(r"officin|capannon|magazz|autofficin|carrozz|falegnam|segher|fornac|industri|\bs\.?r\.?l\b|\bs\.?p\.?a\b|\bs\.?n\.?c\b|consorzio agrario|depositi?\b|warehouse|factory|werkstatt|lagerhalle|usine|entrep.t|workshop|mobilific|cantiere", re.I); _GYM = re.compile(r'palestr|palazzetto|^pala[a-z]+$|gymnas|sporthalle', re.I)


def official(B, reg):
    """use of the buildings B = {id: outline} in the regional map, reg = [(code of the use, outline)]: that of the outline each one shares most ground with"""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    if not reg: return {}
    T = cKDTree([p.mean(0) for _, p in reg]); R = [np.hypot(*(p - p.mean(0)).T).max() for _, p in reg]; far = max(R); out = {}
    for k, P in B.items():
        a, b = P.min(0), P.max(0); g = np.stack(np.meshgrid(*[np.linspace(a[i], b[i], 9)[1:-1] for i in (0, 1)]), -1).reshape(-1, 2); g = g[Path(P).contains_points(g)]; c = P.mean(0); n = {}
        if not len(g): continue
        for j in T.query_ball_point(c, min(far, 150.0) + 5):
            if np.hypot(*(T.data[j] - c)) < R[j] + np.hypot(*(P - c).T).max():
                h = int(Path(reg[j][1]).contains_points(g).sum()); n[reg[j][0]] = n.get(reg[j][0], 0) + h
        if n and max(n.values()) > 0.4 * len(g): out[k] = max(n, key=n.get)[:2]
    return out


def uses(B, lands, known={}):
    """family of every building, from what the map says about it, the land it is on, its neighbours, its size and shape.
    B = {id: (tags, outline x z)}, lands = [(landuse, outline)]. Returns {id: (family 'house'|'flat'|'ware'|'open', row of the warehouse cells, why)};
    family 'farm' = a house with a barn at one end, 'box' = garage or store of a house, in masonry"""
    from matplotlib.path import Path
    from scipy.spatial import cKDTree
    ids = list(B); C = np.array([B[k][1].mean(0) for k in ids]).reshape(-1, 2); land = np.array([''] * len(ids), object); size = np.full(len(ids), np.inf); sh = []
    for kind, P in lands:                    # the smallest area around a building counts
        P = np.asarray(P); m = np.where(((C >= P.min(0)) & (C <= P.max(0))).all(1))[0] if len(P) > 2 else []
        if len(m): a = abs(_area(P)); m = m[Path(P).contains_points(C[m]) & (size[m] > a)]; land[m] = kind; size[m] = a
    for k in ids:                            # area, width of the rectangle with the same area and perimeter, share of its own rectangle
        P = B[k][1]; a = abs(_area(P)); p = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum(); w = (p - math.sqrt(max(p * p - 16 * a, 0))) / 4; sh.append((a, w, a / max(_rect_area(P), 1e-6)))
    tb = [B[k][0].get('building') for k in ids]; area = np.array([q[0] for q in sh]); shed = np.array([t in _SHED and t != 'greenhouse' for t in tb], bool); home = np.array([t in _HOME or t in ('yes', 'apartments') and 55 < a < 380 for t, a in zip(tb, area)], bool); T = cKDTree(C) if len(C) else None; out = {}
    for i, k in enumerate(ids):
        t, a, w, fill, l = B[k][0], *sh[i], land[i]; b = tb[i]; near = [j for j in T.query_ball_point(C[i], 75.0) if j != i]; ns, nh = int(shed[near].sum()), int(home[near].sum()); name = ' '.join(str(t.get(q, '')) for q in ('name', 'old_name', 'operator')).strip(); lv = str(t.get('building:levels', '')); lv = float(lv) if re.fullmatch(r'\d+(\.\d+)?', lv) else 0
        work = l in ('industrial', 'commercial', 'retail', 'port', 'railway', 'quarry', 'greenhouse_horticulture', 'construction', 'brownfield', 'depot', 'landfill'); town = l == 'residential' or not work and nh >= 5 and nh > 3 * ns; o = None
        if t.get('man_made') in ('silo', 'storage_tank'): o = 'ware', 1, 'silo'
        elif b in ('roof', 'carport'): o = 'open', 0, 'canopy'
        elif b in _SHED: o = 'ware', 0 if b == 'greenhouse' else -1, 'tag'
        elif b in _RURAL: o = ('ware', 2, 'tag') if b not in ('collapsed', 'ruins') or a < 200 else ('house', 0, 'ruin')
        elif b in ('garage', 'garages'): o = 'box', 0, 'garage'
        elif b in ('hut', 'shed', 'service', 'transformer_tower'): o = ('box', 0, 'small, among houses') if town and a < 70 else ('house', 0, 'big for a hut') if town else ('ware', 3 if a < 90 else 2, 'tag') if b in ('hut', 'shed') else ('box', 0, 'service')
        elif a > 350 and (_GYM.search(t.get('name', '')) or b in ('sports_hall', 'sport') or t.get('leisure') == 'sports_hall' or b == 'yes' and t.get('sport')): o = 'ware', 1, 'sports hall'
        elif b in _HOME: o = 'house', 0, 'tag'
        elif b in _BLOCK: o = 'flat', 0, 'tag'
        elif b == 'commercial': o = ('flat', 0, 'tag') if lv > 1 or w < 13 else ('ware', -1, 'tag')
        elif re.search(r'\bvilla\b', name, re.I) or t.get('historic') in ('manor', 'castle', 'villa'): o = 'house', 0, 'villa'
        elif t.get('man_made') == 'works' or t.get('craft') and a > 250 or (_WORK.search(name) or t.get('shop') in ('car', 'car_repair', 'doityourself', 'trade', 'furniture', 'wholesale', 'agrarian', 'tyres')) and a > 250 and w > 10: o = ('ware', -1, 'name or trade') if lv < 3 else ('flat', 0, 'name or trade')
        elif t.get('amenity') or t.get('office') or t.get('tourism') or t.get('shop') or lv > 1 or re.search(r'\bvilla\b|condomin|palazz|residen|casa\b|scuola|asilo', name, re.I): o = ('flat' if a > 330 and w > 11 or lv >= 4 else 'house'), 0, 'name or trade'
        elif work: o = ('ware', -1, 'industrial land') if a > (320 if ns else 220) and w > 10 else ('box' if a < 45 else 'house', 0, 'small, on industrial land')
        elif a > 300 and w > 11 and ns >= 2 and ns * 2 >= nh and l != 'residential': o = 'ware', -1, 'among sheds'
        elif l != 'residential' and fill > 0.85 and (a > 1500 and w > 26 or a > 900 and w > 20 and nh < 5): o = 'ware', -1, 'big and compact'
        elif a > 380 and not town: o = ('farm', 0, 'long, in the fields') if w < 17 else ('house', 0, 'big, in the fields')
        elif a > 330: o = ('house', 0, 'terraced houses') if w < 13.5 else ('flat', 0, 'big, among houses')
        elif a < 32 and nh: o = 'box', 0, 'small, among houses'
        else: o = 'house', 0, 'plain'
        u = known.get(k)                     # the regional map knows (01 homes, 08 industry, 09 farming): it corrects what was guessed from the size or from a generic tag
        if u == '01' and o[0] in ('ware', 'farm') and o[2] not in ('silo', 'sports hall') and not (b in _SHED and a > 600): o = ('box' if a < 32 and nh else 'flat' if a > 330 and w >= 13.5 else 'house'), 0, 'homes in the regional map'
        elif u == '08' and o[0] in ('house', 'flat') and b == 'yes' and a > 350 and w > 11 and lv < 3 and o[2] != 'name or trade': o = 'ware', -1, 'industry in the regional map'
        elif u == '09' and o[0] == 'flat' and b == 'yes' and o[2] != 'name or trade': o = ('farm', 0, 'farm in the regional map') if w < 17 else ('ware', 2, 'farm in the regional map')
        out[k] = o[0], (0 if hash_(k) % 5 < 2 else 1) if o[1] < 0 else o[1], o[2]
    return out


def hash_(k): return int(k) if str(k).lstrip('-').isdigit() else sum(map(ord, str(k)))


def _area(P): return 0.5 * (np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(np.roll(P[:, 0], -1), P[:, 1]))


def _rect_area(P):
    from scipy.spatial import ConvexHull
    try: h = P[ConvexHull(P).vertices]
    except Exception: return abs(_area(P))
    e = np.roll(h, -1, 0) - h; e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12; u, v = h @ e.T, h @ np.c_[-e[:, 1], e[:, 0]].T; return float((np.ptp(u, axis=0) * np.ptp(v, axis=0)).min())


# ------------------------------------------------------------------ churches
def _clip(P, n, d):
    """part of a polygon where P . n <= d"""
    out = []; s = P @ n - d
    for k in range(len(P)):
        j = (k + 1) % len(P)
        if s[k] <= 0: out.append(P[k])
        if s[k] * s[j] < 0: out.append(P[k] + (P[j] - P[k]) * s[k] / (s[k] - s[j]))
    return np.array(out).reshape(-1, 2)


def _tris(P, step=2.5):
    """triangles that cover a polygon (corners x, z)"""
    from matplotlib.path import Path
    from scipy.spatial import Delaunay
    if len(P) < 3: return np.zeros((0, 3, 2))
    B = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / step) + 1), endpoint=False)[:, None] for a, b in zip(P, np.roll(P, -1, 0))]); B = B[np.unique(np.round(B, 3), axis=0, return_index=True)[1]]
    try: T = B[Delaunay(B).simplices]
    except Exception: return np.zeros((0, 3, 2))
    p, q = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]; ar = np.abs(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]); return T[(ar > 1e-3) & Path(P).contains_points(T.mean(1))]


def church_heights(area, role):
    """(height of the walls, slope of the roof) for the size of a nave or of a smaller part"""
    return float(np.interp(area, [12, 50, 180, 420, 900], [3.0, 4.4, 7.4, 11.4, 13.0] if role == 'nave' else [2.8, 3.6, 5.4, 7.6, 9.0])), 0.50


def nave(poly, c, e, nv, road):
    """how the outline (x, z) splits along its long axis: nave with its axis and half width, apse, and which end is the front.
    road(P) = distance of a point from the nearest road"""
    u, v = (poly - c) @ e, (poly - c) @ nv; L0, L1 = u.min(), u.max(); us = np.linspace(L0, L1, 41)[1:-1]; lo, hi = [], []
    for x in us:
        a, b, va, vb = u, np.roll(u, -1), v, np.roll(v, -1); m = (a - x) * (b - x) < 0; w = va[m] + (vb - va)[m] * ((x - a[m]) / (b - a)[m]); lo.append(w.min() if len(w) else 0); hi.append(w.max() if len(w) else 0)
    lo, hi = np.array(lo), np.array(hi); hb = float(np.median(hi - lo)) / 2; vc = float(np.median(hi + lo)) / 2; narrow = (hi - lo) < 1.5 * hb; cut = [L0, L1]; size = [0.0, 0.0]
    for s in (0, 1):
        q = narrow if s == 0 else narrow[::-1]; n = int(np.argmin(q)) if not q.all() else 0
        if n and (L1 - L0) * n / 40 > 1.2: size[s] = (L1 - L0) * n / 40; cut[s] = L0 + size[s] if s == 0 else L1 - size[s]
    ends = [c + e * L0 + nv * vc, c + e * L1 + nv * vc]; many = [((u < L0 + max(size[0], 1.0)).sum()), ((u > L1 - max(size[1], 1.0)).sum())]
    front = (1 if size[0] > size[1] or size[0] == size[1] and many[0] > many[1] else 0) if size[0] != size[1] or abs(many[0] - many[1]) > 1 else int(road(ends[1]) < road(ends[0])); return hb, vc, cut, front


def _wall(Q, key, a, b, top, y0, cells, base=0.0):
    """wall from a to b (x, z) up to the function top(point) over y0: cells = [(share of the length, [(cell, height or None = up to the top), ...]), ...]; base = height it starts from"""
    L = float(np.linalg.norm(b - a)); t = (b - a) / L; du = np.array([t[0], 0, t[1]]); n = np.array([t[1], 0, -t[0]]); s = 0.0
    P = lambda x, y: np.array([a[0] + t[0] * x, y, a[1] + t[1] * x])
    for share, col in cells:
        s0, s1 = s, s + share * L; s = s1; h0, h1 = top(a + t * (s0 + 1e-3)), top(a + t * (s1 - 1e-3)); y = base
        if max(h0, h1) <= base + 0.02: continue
        for cell, h in col:
            lim = min(h0, h1); full = cell in (1, 2, 3, 4, 5, 7)
            if full: hh = min(h, lim - y)
            else: hh = h
            if full and hh < 0.75 * h: cell, hh, full = 0, None, False          # no room under the roof
            U = cell_uv(cell, XW, XH, 2)
            if hh is not None and y + hh <= lim: Q.add(key, [P(s0, y0 + y), P(s1, y0 + y), P(s1, y0 + y + hh), P(s0, y0 + y + hh)], n, [U(-XW / 2, 0), U(XW / 2, 0), U(XW / 2, XH), U(-XW / 2, XH)]); y += hh; continue
            while y < max(h0, h1) - 0.01:          # plain wall, the last piece follows the roof
                a0, a1 = (min(lim - y, XH),) * 2 if y < lim - 0.01 else (h0 - y, h1 - y); Q.add(key, [P(s0, y0 + y), P(s1, y0 + y), P(s1, y0 + y + a1), P(s0, y0 + y + a0)], n, [U(-XW / 2, 0), U(XW / 2, 0), U(XW / 2, a1), U(-XW / 2, a0)])
                if y >= lim - 0.01: break
                y += a0
            break


def _free(a, b, o, cover, y0):
    """[(from, to, height hidden by a neighbour over y0), ...] along a wall, shares of its length"""
    L = float(np.linalg.norm(b - a)); m = max(2, int(L / 0.25)); f = (np.arange(m) + 0.5) / m; h = cover(a + (b - a) * f[:, None], o) - y0 - 0.15; h = np.where(h > 1, np.round(h, 1), 0.0); cut = np.r_[0, np.where(np.diff(h) != 0)[0] + 1, m]
    r = [[p / m, q / m, h[p]] for p, q in zip(cut[:-1], cut[1:])]; out = []
    for q in r:                              # crumbs go to the stretch before them, with the lower height
        if out and (q[1] - q[0]) * L < 0.4: out[-1][1] = q[1]; out[-1][2] = min(out[-1][2], q[2])
        else: out.append(q)
    return out


def _slab(Q, key, p, q, n, h, d, uv):
    """moulding from p to q (3D, may climb), height h below them, d out of the wall"""
    n = np.asarray(n, float); z = np.array([0, h, 0]); t = q - p; up = np.cross(t, n); up /= np.linalg.norm(up) + 1e-9; up = up if up[1] > 0 else -up
    for P, m in (([p + n * d - z, q + n * d - z, q + n * d, p + n * d], n), ([p + n * d, q + n * d, q, p], up), ([p - z, q - z, q + n * d - z, p + n * d - z], -up)): Q.add(key, P, m, [uv] * 4)


def church(Q, put, key, rkey, poly, y0, role, eave, pitch, c, e, nv, road, ov=0.35, cover=None):
    """nave, smaller part or bell tower over its outline (x, z; walls look out along (dz, -dx)). y0 = height of the floor, e / nv = long and short axis"""
    st = cell_uv(1, XW, XH, 2)(-0.74, 2.0); pl = np.array([0, 1.0, 0]); n = len(poly); nx = np.roll(poly, -1, 0); Ls = np.linalg.norm(nx - poly, axis=1); v3 = lambda q, y: np.array([q[0], y, q[1]])
    free = lambda a, b, o: [(0.0, 1.0, 0.0)] if cover is None else _free(a, b, o, cover, y0)          # stretches of a wall and the height a neighbour hides
    if role == 'tower':
        side = float(np.sqrt(max(np.ptp((poly - c) @ e) * np.ptp((poly - c) @ nv), 1))); bh = min(1.45 * side, eave * 0.24); y = [0, eave * 0.36, eave - bh - 0.5]
        for a, b, L in zip(poly, nx, Ls):
            if L < 0.05: continue
            big = L > 0.6 * side; mid = eave - bh; o2 = np.array([b[1] - a[1], a[0] - b[0]]) / L; h0 = min(max(q[2] for q in free(a, b, o2)), mid - 0.5); m = max(1, int(round((mid - 3.0) / 5.0))); col = [(6, 3.0)] + [(5 if big and k % 2 else 0, (mid - 3.0) / m) for k in range(m)] + [(4 if big else 0, bh)]; _wall(Q, key, a, b, lambda q: eave, y0, [(1.0, col if h0 < 1 else [(0, (mid - h0) / 2)] * 2 + col[-1:])], h0 if h0 >= 1 else 0.0); o = np.array([b[1] - a[1], 0, a[0] - b[0]]) / L
            for h, d in ((3.0, 0.08), (mid, 0.20), (eave + 0.05, 0.32)):
                if h < h0: continue
                t = np.array([b[0] - a[0], 0, b[1] - a[1]]) / L * d; _slab(Q, key, v3(a, y0 + h) - t, v3(b, y0 + h) + t, o, 0.18 + d * 0.4, d, st)
        top = c; r = poly + (poly - c) * 0.06; hr = side * (0.9 if int(abs(c[0]) * 7) % 3 else 0.35)
        for a, b in zip(r, np.roll(r, -1, 0)):          # pyramid
            P = np.array([v3(a, y0 + eave), v3(b, y0 + eave), v3(top, y0 + eave + hr)]); m = np.cross(P[1] - P[0], P[2] - P[0]); m = m / (np.linalg.norm(m) + 1e-9); ok = m[1] > 0; l = np.linalg.norm(b - a); put(rkey, P, [m if ok else -m] * 3, [(0, 0), (l / TILE, 0), (l / 2 / TILE, -math.hypot(hr, side / 2) / TILE)], np.array([0, 1, 2] if ok else [0, 2, 1]))
        o = v3(top, 0); w = (0.5, 0.5, 0.5, 0.5); ex, nz = v3(e, 0), v3(nv, 0); q = (('gutter', False))
        for hw, a, b in ((0.03, -0.2, 1.5), (0.35, 0.95, 1.01)): Q.box(q, o, ex, nz, hw, y0 + eave + hr + a, y0 + eave + hr + b, -0.03, 0.03, w, 'fs'); Q.box(q, o, -ex, -nz, hw, y0 + eave + hr + a, y0 + eave + hr + b, -0.03, 0.03, w, 'f')
        return
    hb, vc, cut, fr = nave(poly, c, e, nv, road); L0, L1 = cut; cut_ = ((poly - c) @ e).min(), ((poly - c) @ e).max(); top = lambda q: eave + (pitch * (hb - abs(t_)) if (t_ := (np.asarray(q) - c) @ nv - vc) is not None and abs(t_) < hb else -min(pitch * (abs(t_) - hb), eave * 0.4)); parts = []
    m0 = _clip(_clip(poly, -e, -(L0 + c @ e)), e, L1 + c @ e) if L1 - L0 > 2 else poly; parts.append((m0, top, True))
    for s in (0, 1):
        q = (((poly - c) @ e).min() < L0 - 0.1, ((poly - c) @ e).max() > L1 + 0.1)[s]
        if q: parts.append((_clip(poly, e if s == 0 else -e, (L0 + c @ e) if s == 0 else -(L1 + c @ e)), lambda p: eave * 0.80, False))
    for P, tp, gable in parts:
        if len(P) < 3: continue
        for a, b in zip(P, np.roll(P, -1, 0)):
            L = float(np.linalg.norm(b - a))
            if L < 0.05: continue
            o = np.array([b[1] - a[1], a[0] - b[0]]) / L; along = o @ e; ua = (a - c) @ e; ub = (b - c) @ e; cutw = abs(along) > 0.99 and (abs(ua - L0) < 0.02 and along < 0 or abs(ua - L1) < 0.02 and along > 0) and abs(ua - ub) < 0.02
            if cutw and not gable: continue          # inside the church
            va, vb = (a - c) @ nv - vc, (b - c) @ nv - vc; o3 = np.array([o[0], 0, o[1]]); isfront = gable and role == 'nave' and along * (1 if fr else -1) > 0.8 and L > 1.1 * hb and min(abs((ua + ub) / 2 - x) for x in ((L1, cut_[1]) if fr else (L0, cut_[0]))) < 0.2 * (L1 - L0)
            fr_ = free(a, b, o); shut = any(q[2] > 1 for q in fr_)
            if isfront and shut and any(q[2] > 1 and q[0] < 0.68 and q[1] > 0.32 for q in fr_): isfront = False
            if shut and not isfront:       # a lower part stands against it: plain wall from there up, windows where there is room
                for x0, x1, h in fr_:
                    p, q = a + (b - a) * x0, a + (b - a) * x1; l = (x1 - x0) * L; H_ = min(tp(p), tp(q)); r_ = H_ - h; k = max(1, int(round(l / 4.4))); hw = min(r_ - 0.9, 4.2) if h > 1 else H_ * 0.62; w = min(1.0, hw * 0.95 * k / l); win = l > 2.4 and hw > 1.7 and abs(along) < 0.8 and role == 'nave'; lo = [(0, 0.45)] if h > 1 else [(6, min(H_ * 0.26, 3.0))]
                    rx = float(np.clip(((0 - va) / (vb - va) - x0) / (x1 - x0), 0, 1)) if abs(vb - va) > 0.3 else 0.0
                    if gable and abs(along) > 0.5 and 0.01 < rx < 0.99: cs = [(rx, lo + [(0, None)]), (1 - rx, lo + [(0, None)])]
                    else: cs = [(1 / k, lo + [(0, None)])] * k if not win else [((1 - w) / 2 / k, lo + [(0, None)]), (w / k, lo + [(1, hw), (0, None)]), ((1 - w) / 2 / k, lo + [(0, None)])] * k
                    _wall(Q, key, p, q, tp, y0, cs, h if h > 1 else 0.0)
            elif isfront:                    # portal in the middle, rose or window over it, pilasters
                f = np.clip(-va / (vb - va), 0.25, 0.75) if abs(vb - va) > 1e-3 else 0.5; wc = min(5.6, 0.46 * L); g = wc / 2 / L; ph = min(wc * 1.22, eave * 0.62); left, right = f - g, 1 - f - g; bs = min(3.0, eave * 0.4); rose = min(wc * 1.15, max(eave + pitch * hb - ph, 0) * 0.62)
                half = lambda up: [(6, bs), (0, None)]; _wall(Q, key, a, b, tp, y0, [(left, half(0)), (g, [(6, bs), (0, None)]), (g, [(6, bs), (0, None)]), (right, half(0))])
                t = (b - a) / L; m_ = a + (b - a) * f; dv = np.array([t[0], 0, t[1]])
                for cell, h0, h1, w in ((2, 0, ph, wc), (3 if hb > 3.2 else 1, ph + 0.25, ph + 0.25 + rose, rose * 0.8 if hb > 3.2 else rose * 0.62)):          # portal and rose window on the wall, a hand in front of it
                    U = cell_uv(cell, XW, XH, 2); cw = w * (0.38 if cell == 2 else 0.375 if cell == 3 else 0.23); hx = {2: 1.47, 3: 1.44, 1: 0.98}[cell]; yb, yt_ = {2: (0, 4.5), 3: (1.05, 3.95), 1: (0.45, 4.55)}[cell]; q = v3(m_, y0 + h0) + o3 * 0.03; hu = hx * w / XW; k = (h1 - h0) / XH
                    if h0 + yt_ * k > tp(m_ + t * hu) - 0.2: continue
                    Q.add(key, [q - dv * hu + pl * yb * k, q + dv * hu + pl * yb * k, q + dv * hu + pl * yt_ * k, q - dv * hu + pl * yt_ * k], o3, [U(-hx, yb), U(hx, yb), U(hx, yt_), U(-hx, yt_)])
                px = [0.035, 0.965] + ([f - g * 1.35, f + g * 1.35] if hb > 3.5 else [])
                for x in px: Q.box(key, v3(a + (b - a) * x, 0), dv, o3, 0.28 if hb > 3.5 else 0.18, y0, y0 + min(eave, tp(a + (b - a) * x)) - 0.05, 0, 0.12, (st[0], st[0], st[1], st[1]), 'fs')
                _slab(Q, key, v3(a, y0 + eave) , v3(b, y0 + eave), o3, 0.32, 0.24, st)
            else:
                k = max(1, int(round(L / 4.4))); lit = L > 2.4 and abs(along) < 0.8 or not gable and L > 1.6; H_ = min(tp(a), tp(b)); bs = min(H_ * 0.26, 3.0); f = [0.5] if abs(along) > 0.5 and va * vb < 0 and gable else None
                if f: x = float(-va / (vb - va)); _wall(Q, key, a, b, tp, y0, [(x, [(6, bs), (0, None)]), (1 - x, [(6, bs), (0, None)])])
                else:
                    w = min(1.0, H_ * 0.62 * 0.95 * k / L); no = [(6, bs), (0, None)]; cs = []          # share of a bay taken by its window or door, so that low walls do not get wide ones
                    for j in range(k): c_ = [(7, min(3.6, H_ * 0.6)), (0, None)] if role != 'nave' and lit and j == 0 and k > 1 else [(6, bs), (1, H_ * 0.62), (0, None)] if lit and (role == 'nave' or H_ > 4) else no; cs += [(1 / k, c_)] if w > 0.97 or c_ is no else [((1 - w) / 2 / k, no), (w / k, c_), ((1 - w) / 2 / k, no)]
                    _wall(Q, key, a, b, tp, y0, cs)
            n_ = 1 if abs(va - vb) < 0.3 or not gable else 0; ps = sorted({0.0, 1.0} | {float(np.clip((x - va) / (vb - va), 0, 1)) for x in (0.0, hb, -hb) if abs(vb - va) > 0.3})
            dn = abs(o @ nv) * pitch * 0.25 if gable else 0.1
            for x0, x1 in zip(ps[:-1], ps[1:]):          # cornice under the roof
                if x1 - x0 > 0.01: _slab(Q, key, v3(a + (b - a) * x0, y0 - dn + tp(a + (b - a) * (x0 + 1e-4))), v3(a + (b - a) * x1, y0 - dn + tp(a + (b - a) * (x1 - 1e-4))), o3, 0.30 if eave > 6 else 0.18, 0.20 if eave > 6 else 0.12, st)
        if gable:
            cw = P.mean(0); ext = _grow(P, ov); r0 = c @ nv + vc; low = lambda t: -min(pitch * (abs(t) - hb), eave * 0.4) if abs(t) > hb else pitch * (hb - abs(t))
            for sg in (1, -1):
                h_ = _clip(ext, -sg * nv, -sg * r0)
                for q, d0 in ((_clip(h_, sg * nv, sg * r0 + hb + ov), 0), (_clip(h_, -sg * nv, -(sg * r0 + hb + ov)), 1)):
                    T = _tris(q)
                    if not len(T): continue
                    v = T.reshape(-1, 2); t = np.abs(v @ nv - r0); hh = eave + pitch * (hb - t); hh = np.maximum(hh, eave * 0.6 - 0.2) if d0 else hh; X = np.c_[v[:, 0], y0 + hh + 0.04, v[:, 1]].reshape(-1, 3, 3); m = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); fl = m[:, 1] < 0; X[fl] = X[fl][:, [0, 2, 1]]; m[fl] *= -1; m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
                    w = X.reshape(-1, 3); uv = np.c_[(w[:, [0, 2]] @ e) / TILE, np.abs(w[:, [0, 2]] @ nv - r0) * math.hypot(1, pitch) / TILE]; put(rkey, w, np.repeat(m, 3, 0), uv, np.arange(len(w)))
            for a, b in zip(ext, np.roll(ext, -1, 0)):          # edge of the roof
                L = np.linalg.norm(b - a)
                if L < 0.05: continue
                o3 = np.array([b[1] - a[1], 0, a[0] - b[0]]) / L; va, vb = a @ nv - r0, b @ nv - r0; ps = sorted({0.0, 1.0} | {float(np.clip(-va / (vb - va), 0, 1)) for _ in (0,) if va * vb < 0})
                for x0, x1 in zip(ps[:-1], ps[1:]):
                    p, q = a + (b - a) * x0, a + (b - a) * x1; hp, hq = (max(eave + pitch * (hb - abs(z @ nv - r0)), eave * 0.6 - 0.2) + 0.05 for z in (p, q))
                    Q.add(('gutter', False), [v3(p, y0 + hp - 0.20), v3(q, y0 + hq - 0.20), v3(q, y0 + hq), v3(p, y0 + hp)], o3, [(0, 0)] * 4); Q.add(('fascia', False), [v3(p, y0 + hp - 0.20), v3(q, y0 + hq - 0.20), v3(q - o3[[0, 2]] * ov, y0 + hq - 0.12), v3(p - o3[[0, 2]] * ov, y0 + hp - 0.12)], -pl, [(0, 0)] * 4)
        else:                    # apse: half a cone against the wall of the nave
            s = L0 if (P @ e).mean() < c @ e + (L0 + L1) / 2 else L1; g = _grow(P, ov); r = P[np.abs((P - c) @ e - s) < 0.05]; m_ = r.mean(0) if len(r) else P.mean(0); hw = float(np.ptp(r @ nv)) / 2 if len(r) else 1.0; ap = v3(m_, y0 + eave * 0.80 + min(0.45 * hw, eave * 0.2 + 0.6 * pitch * hb))
            for a, b in zip(g, np.roll(g, -1, 0)):
                if min(abs((a - c) @ e - s), abs((b - c) @ e - s)) < ov + 0.1 and abs((a - b) @ e) < 0.05: continue
                l = np.linalg.norm(b - a) + 1e-9; q = np.array([v3(a, y0 + eave * 0.80), v3(b, y0 + eave * 0.80), ap]); m = np.cross(q[1] - q[0], q[2] - q[0]); m /= np.linalg.norm(m) + 1e-9; ok = m[1] > 0; put(rkey, q, [m if ok else -m] * 3, [(0, 0), (l / TILE, 0), (l / 2 / TILE, -np.linalg.norm(ap - q[0]) / TILE)], np.array([0, 1, 2] if ok else [0, 2, 1]))
                o3 = np.array([b[1] - a[1], 0, a[0] - b[0]]) / l; f = lambda y, d: [v3(a, y0 + eave * 0.80 + y) - o3 * d, v3(b, y0 + eave * 0.80 + y) - o3 * d]; j, k = f(-0.18, 0), f(0.01, 0); Q.add(('gutter', False), [*j, k[1], k[0]], o3, [(0, 0)] * 4); k = f(-0.10, ov); Q.add(('fascia', False), [*j, k[1], k[0]], -pl, [(0, 0)] * 4)


def _grow(P, d):
    """polygon with every side moved out by d (corners limited)"""
    t = np.roll(P, -1, 0) - P; L = np.linalg.norm(t, axis=1); P = P[L > 0.02]; t = np.roll(P, -1, 0) - P; t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9; o = np.c_[t[:, 1], -t[:, 0]]; m = o + np.roll(o, 1, 0); k = (m * o).sum(1, keepdims=True); return P + m * d / np.maximum(k, 0.7)


# ------------------------------------------------------------------ roofs, walls along the road, metal
TILE = 6.4                           # metres of roof shown by a roof texture
ROOF = [((152, 94, 69), 0.38, 0.12), ((132, 90, 72), 0.55, 0.30), ((162, 110, 82), 0.55, 0.08)]          # tile colour, spread of the tones, moss


def roof(k, what='color', on=True):
    """rows of round tiles, 20 x 40 cm: every tile with its own tone, dark joints, lichen"""
    S = 1024; col, sp, moss = ROOF[k]; nc, nr = 32, 16; r = np.random.default_rng(300 + k); y, x = np.mgrid[0:S, 0:S].astype(np.float32); cx = x / S * nc; ci = cx.astype(int); y = (y + r.integers(-5, 6, nc)[ci] + 1.2 * np.sin(x / S * 2 * np.pi * 3)) % S; ry = y / S * nr; ri = ry.astype(int) % nr; u = cx % 1; v = ry % 1
    arch = np.abs(np.cos((u - 0.5) * np.pi)) ** 0.8; H = 0.06 * arch + 0.018 * v          # the lower end of a tile lies on the next one
    if what == 'normal': return bc1(normal_map(gaussian_filter(H, 0.7, mode='wrap'), S / TILE, S / TILE, 512))
    t = r.normal(size=(nr, nc)); t2 = r.normal(size=(nr, nc)); c = np.array(col, float) * (1 + 0.17 * sp * t[ri, ci] + 0.05 * noise(S, S, 1.3, 310 + k))[..., None]; c = c * (1 + np.array([0.03, -0.01, -0.06]) * t2[ri, ci][..., None] * sp * 2)
    pale = (r.random((nr, nc)) < 0.07 + 0.1 * sp)[ri, ci][..., None]; c = np.where(pale, c * 0.55 + np.array([190, 158, 128]) * 0.45, c)
    sh = (0.42 + 0.58 * arch) * (1 - 0.50 * np.clip(1 - v / 0.13, 0, 1)) * (0.93 + 0.10 * v); c = c * sh[..., None] * (1 + 0.05 * noise(S, S, 0.2, 320 + k))[..., None]
    m = np.clip(noise(S, S, 1.0, 330 + k) * 0.7 + noise(S, S, 0.3, 340 + k) * 0.5 - 1.25 + 1.6 * moss + 0.5 * (1 - arch), 0, 1)[..., None] * 0.65; c = c * (1 - m) + np.array([88, 86, 66]) * (0.6 + 0.4 * sh[..., None]) * m
    return bc1(c)


def roof_flat(what='color', on=True):
    """sheds: ribbed sheets, sun-bleached, with their joints and runs of dirt"""
    S = 1024; y, x = np.mgrid[0:S, 0:S].astype(np.float32); t = x / S * 32 % 1; rib = np.clip(np.minimum(t, 1 - t) * 7 - 1.2, 0, 1); H = 0.035 * (1 - rib) + 0.01 * (y / S * 2 % 1)
    if what == 'normal': return bc1(normal_map(H, S / TILE, S / TILE, 512))
    c = np.array((150, 147, 140.)) * (0.78 + 0.24 * rib)[..., None] * (1 + 0.05 * noise(S, S, 1.4, 351) + 0.05 * noise(S, S, 1.0, 352, 7.0))[..., None]; c *= np.where(y / S * 2 % 1 < 0.012, 0.6, 1)[..., None]; c *= np.random.default_rng(4).uniform(0.94, 1.05, (2, 4))[(y / S * 2).astype(int), (x / S * 4).astype(int)][..., None]
    m = np.clip(noise(S, S, 1.2, 353, 3.0) - 1.0, 0, 1)[..., None] * 0.45; return bc1(c * (1 - m) + np.array((116, 84, 62)) * m)


def road_wall(kind, on=True, what='color'):
    """3 x 3 m of a wall along the road, v = 0 at its top: coping, runs of water, moss, dirt at the foot"""
    S = 1024; y, x = np.mgrid[0:S, 0:S].astype(np.float32) / S * 3; st = kind == 'stone'; slot = 'stonewall' if st else 'concrete'
    if what == 'normal':
        n = textures.normal(slot, (S, S), (2, 2) if st else (1, 1), 1.0 if st else 0.6) if on else None
        if n is None: return None
        if not st: h = np.where((x / 1.5 % 1 < 0.012) | (np.abs(y - 0.14) < 0.012), -0.015, 0.0); n = np.clip(n + (normal_map(h, S / 3, S / 3) - 127.5) * [1, 1, 0], 0, 255)
        return bc1(n.reshape(512, 2, 512, 2, 3).mean((1, 3)))
    p = photo(slot, S, S, (2, 2) if st else (1, 1), 0.95 if st else 1.0, on); c = np.array((134, 129, 118.) if st else (166, 162, 152.)) * p * (1 + 0.05 * noise(S, S, 1.4, 401))[..., None] * np.ones((S, S, 1))
    if st and np.isscalar(p): c *= (1 + 0.12 * noise(S, S, 0.8, 402))[..., None]
    if not st:
        c *= np.where(x / 1.5 % 1 < 0.010, 0.55, 1)[..., None]; c *= (1 - 0.10 * (np.abs(y % 0.5) < 0.008))[..., None]; q = ((x % 0.75 - 0.375) ** 2 + (y % 0.5 - 0.25) ** 2) < 0.012 ** 2; c[q] *= 0.5          # formwork joints and tie holes
    cope = y < (0.13 if st else 0.10); g = photo('concrete', S, S, (2, 2), 0.6, on); c = np.where(cope[..., None], np.array((172, 168, 158.)) * g * np.where(x % 1.0 < 0.012, 0.6, 1)[..., None], c); c *= (1 - 0.45 * np.clip(1 - (y - (0.13 if st else 0.10)) / 0.07, 0, 1) * ~cope)[..., None]
    run = np.clip(noise(S, 8, 0.7, 403)[0] * 0.6 + noise(S, 8, 0.2, 404)[0] * 0.35 + 0.1, 0, 1.6)[None]; ln = np.clip(0.5 + 0.5 * noise(S, 8, 0.8, 405)[0], 0.15, 2)[None]; w = np.clip(run * np.clip(1 - y / ln, 0, 1), 0, 1)[..., None]; c = c * (1 - w * np.array([.40, .38, .42]))
    m = np.clip(noise(S, S, 1.0, 406) * 0.6 + noise(S, S, 0.4, 407) * 0.4 - 0.95 + 0.9 * np.clip(1 - y / 0.35, 0, 1) + 0.5 * np.clip(1 - np.abs(y - (1.25 if st else 1.0)) / 0.3, 0, 1), 0, 1)[..., None] * 0.62; c = c * (1 - m) + np.array((82, 92, 52)) * m * (0.8 + 0.2 * p)
    c *= (1 - 0.16 * np.clip((y - 0.8) / 0.4, 0, 1))[..., None]; return bc1(c)


def plinth(on=True):
    """grey render of house bases, balconies, chimneys: 2 m"""
    S = 512; c = np.array((158, 153, 143.)) * photo('concrete', S, S, (1, 1), 0.8, on) * (1 + 0.06 * noise(S, S, 1.2, 421) + 0.02 * noise(S, S, 0.2, 422) + 0.03 * noise(S, S, 1.0, 423, 5.0))[..., None]; return bc1(c)


def armco():
    """4 m of galvanised rail: spangled zinc, splice with its bolts, dull runs, dust along the lower edge. v follows the section"""
    W, H = 1024, 256; z = np.array((158, 163, 166.)); r = np.random.default_rng(431); g = noise(W, H, 0.5, 431); c = z * (1 + 0.05 * g + 0.05 * noise(W, H, 1.3, 432) + 0.025 * noise(W, H, 1.0, 433, 0.15))[..., None]; v = (np.arange(H) / H)[:, None]; x = np.arange(W)[None] / W * 4
    c *= (1 - 0.16 * np.clip((v - 0.80) / 0.2, 0, 1) - 0.10 * np.exp(-((v - 0.5) / 0.07) ** 2))[..., None] * np.array([1, 0.99, 0.97]); c *= np.where(np.abs(x - 0.16) < 0.006, 0.55, 1)[..., None]; c[:, (x[0] < 0.16)] *= 0.965
    for u in (0.05, 0.11, 0.21, 0.27):
        for w in (0.27, 0.44, 0.58, 0.73):
            d = np.hypot((x - u) / 0.014, (v - w) / 0.032); c *= np.where(d < 1, 0.80, np.where(d < 1.5, 0.90, 1))[..., None]; s = np.clip(1 - np.abs(x - u) / 0.012, 0, 1) * np.clip((v - w) / 0.02, 0, 1) * np.clip(1 - (v - w) / r.uniform(0.05, 0.2), 0, 1); c = c * (1 - 0.35 * s[..., None]) + np.array((122, 84, 58)) * 0.35 * s[..., None]
    return bc1(c)


def panes():
    """room with the light on behind a curtain; by day only a window with pale curtains"""
    S = 256; y, x = np.mgrid[0:S, 0:S] / S; f = 0.9 + 0.1 * np.sin(x * 70 + 2 * np.sin(y * 5)); c = np.array((150, 142, 122.)) * (f * (1.05 - 0.35 * y))[..., None]; gap = np.clip((0.13 - np.abs(x - 0.5)) * 20, 0, 1)[..., None]; c = c * (1 - gap) + np.array((92, 88, 78)) * gap
    fr = (x < .05) | (x > .95) | (y < .04) | (y > .95) | (np.abs(x - .5) < .04); c = np.where(fr[..., None], np.array((120, 116, 108.)), c); return bc1(c)


# section of a W-beam (31 cm high, 8 cm deep): distance towards the road, height over the ground, coordinate along the section
_B = np.array([(0.000, 0.445), (0.012, 0.452), (0.030, 0.478), (0.078, 0.505), (0.083, 0.523), (0.078, 0.541), (0.022, 0.580), (0.018, 0.600), (0.022, 0.620), (0.078, 0.659), (0.083, 0.677), (0.078, 0.695), (0.030, 0.722), (0.012, 0.748), (0.000, 0.755)])


def w_beam(mb, base, out):
    """visible guardrail along the points base (on the ground, n x 3): out = unit vectors towards the road. Rolled ends, slim posts with spacers behind"""
    base = np.asarray(base, float); out = np.asarray(out, float); n = len(base); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(base, axis=0), axis=1))]; t0 = (base[1] - base[0]) / max(L[1], 1e-6); t1 = (base[-1] - base[-2]) / max(L[-1] - L[-2], 1e-6)
    Pp, Nn, Ll = [], [], []
    for a in (75, 50, 25): r = math.radians(a); Pp.append(base[0] - t0 * 0.22 * math.sin(r) - out[0] * 0.22 * (1 - math.cos(r))); Nn.append(out[0] * math.cos(r) - t0 * math.sin(r)); Ll.append(-0.22 * r)
    Pp += list(base); Nn += list(out); Ll += list(L)
    for a in (25, 50, 75): r = math.radians(a); Pp.append(base[-1] + t1 * 0.22 * math.sin(r) - out[-1] * 0.22 * (1 - math.cos(r))); Nn.append(out[-1] * math.cos(r) + t1 * math.sin(r)); Ll.append(L[-1] + 0.22 * r)
    Pp, Nn, Ll = np.array(Pp), np.array(Nn), np.array(Ll); m, k = len(Pp), len(_B); arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(_B, axis=0), axis=1))]; arc /= arc[-1]; tg = np.gradient(_B, axis=0); sn = np.c_[tg[:, 1], -tg[:, 0]]; sn /= np.linalg.norm(sn, axis=1, keepdims=True)
    P = Pp[:, None] + Nn[:, None] * _B[None, :, :1] + np.array([0, 1.0, 0]) * _B[None, :, 1:]; N_ = Nn[:, None] * sn[None, :, :1] + np.array([0, 1.0, 0]) * sn[None, :, 1:]; UV = np.dstack([np.broadcast_to(Ll[:, None] / 4, (m, k)), np.broadcast_to(1 - arc, (m, k))])
    a = np.arange(m - 1)[:, None] * k + np.arange(k - 1)[None]; I = np.stack([a, a + 1, a + k, a + k, a + 1, a + k + 1], -1).reshape(-1, 3); P, N_, UV = P.reshape(-1, 3), N_.reshape(-1, 3), UV.reshape(-1, 2); f = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]); bad = (f * N_[I[:, 0]]).sum(1) < 0; I[bad] = I[bad][:, [0, 2, 1]]
    mb.add(P, N_, UV, I.reshape(-1)); mb.add(P - np.repeat(Nn, k, 0) * 0.004, -N_, UV, I[:, [0, 2, 1]].reshape(-1))
    q = []; z = np.array([0, 1.0, 0])
    for j in range(n):
        o = out[j]; t = np.cross(z, o)
        for d0, d1, w, y0, y1 in ((-0.19, -0.09, 0.03, -0.4, 0.735), (-0.09, 0.012, 0.045, 0.52, 0.68)):          # C post, spacer
            p = lambda a, d, y: base[j] + t * a * w + o * d + z * y
            q += [([p(-1, d1, y0), p(1, d1, y0), p(1, d1, y1), p(-1, d1, y1)], o), ([p(-1, d0, y0), p(1, d0, y0), p(1, d0, y1), p(-1, d0, y1)], -o), ([p(1, d0, y0), p(1, d1, y0), p(1, d1, y1), p(1, d0, y1)], t), ([p(-1, d0, y0), p(-1, d1, y0), p(-1, d1, y1), p(-1, d0, y1)], -t), ([p(-1, d0, y1), p(1, d0, y1), p(1, d1, y1), p(-1, d1, y1)], z)]
    P = np.array([a for a, _ in q]); N_ = np.array([b for _, b in q]); f = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); I = np.arange(len(P))[:, None] * 4 + np.where(((f * N_).sum(1) < 0)[:, None], [[0, 2, 1, 0, 3, 2]], [[0, 1, 2, 0, 2, 3]])
    mb.add(P.reshape(-1, 3), np.repeat(N_, 4, 0), np.tile([(0.42, 0.62), (0.44, 0.62), (0.44, 0.40), (0.42, 0.40)], (len(P), 1)), I.reshape(-1))
