"""Textures of the road and its edges: worn asphalt, repairs, paint, verge, tufts of grass (CC0 photo grain + procedural wear).

Everything is drawn in metres (width x length), so grain, cracks and dirt keep their real size whatever the picture size.
Without the photos (offline) the same pictures come out with a procedural grain."""
import functools
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import fft
from scipy.ndimage import gaussian_filter
import textures

DIRT, DRY, GREEN = np.array([125, 120, 106.0]), np.array([143, 134, 94.0]), np.array([97, 104, 62.0])      # earth and grit, dry grass, grass
PHOTO_M = {'asphalt': 3.0, 'gravel': 1.6, 'grass': 2.7, 'ground': 2.7}                                       # metres covered by one photo


def noise(w, h, W, L, beta, seed, stretch=1.0):
    """seamless noise, mean 0 std 1, w x h pixels over W x L metres; stretch > 1: longer along the road"""
    r = np.random.default_rng(seed); fx, fy = np.fft.rfftfreq(w, W / w).astype(np.float32)[None], (np.fft.fftfreq(h, L / h) * stretch).astype(np.float32)[:, None]; f = fx * fx + fy * fy; f[0, 0] = 1
    f **= -beta / 2; s = np.empty(f.shape, np.complex64); s.real = r.standard_normal(f.shape, np.float32) * f; s.imag = r.standard_normal(f.shape, np.float32) * f; s[0, 0] = 0
    n = fft.irfft2(s, (h, w), workers=4); return (n - n.mean()) / (n.std() + 1e-9)


def grain(slot, w, h, W, L, photo=True, flat=True):
    """detail of a photo around 1 (h, w, 3), repeated a whole number of times over W x L metres"""
    ph = textures.load(slot) if photo else None
    if ph is None: return 1 + 0.16 * noise(w, h, W, L, 0.25, 55)[..., None] * np.ones(3, np.float32)
    t = PHOTO_M[slot]; d = textures.tiled(ph, (w, h), (max(1, round(W / t)), max(1, round(L / t)))); d = d / d.mean((0, 1))
    if flat:                         # the large stains of a photo give the repetition away
        g = gaussian_filter(d.mean(2), (0.12 * h / L, 0.12 * w / W), mode='wrap', truncate=2.5); d = d / g[..., None]
    # two shifted copies in irregular patches: the eye finds no grid
    k = np.clip(noise(w, h, W, L, 1.0, 66) * 2.5 + 0.5, 0, 1)[..., None]; o = np.roll(d, (int(0.37 * t * h / L), int(0.43 * t * w / W)), (0, 1))[:, ::-1]
    return d * k + o * (1 - k)


def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def _strokes(w, h, W, L, n, seed, length, width, along, wander=0.35):
    """thin wandering lines (cracks), 0..1; along: share of them that follow the road"""
    r = np.random.default_rng(seed); im = Image.new('L', (w, h), 0); d = ImageDraw.Draw(im); sx, sy = w / W, h / L
    for _ in range(n):
        a = (np.pi / 2 if r.random() < along else 0) + r.normal() * 0.25; p = np.array([r.uniform(0.03, 0.97) * W, r.uniform(0, L)]); q = [p]
        for _ in range(int(r.uniform(*length) / 0.07)): a += r.normal() * wander; a0 = np.pi / 2 if np.sin(a) > 0.6 else a; a += (a0 - a) * 0.1; p = p + 0.07 * np.array([np.cos(a), np.sin(a)]); q.append(p)
        q = np.array(q) * [sx, sy]; k = max(1, round(r.uniform(*width) * sx))
        for o in (-h, 0, h): d.line([(x, y + o) for x, y in q], fill=int(r.uniform(150, 255)), width=k)
    return gaussian_filter(np.asarray(im, np.float32) / 255, 0.6, mode='wrap')


def asphalt(W=6.6, L=24.0, size=(1024, 4096), base=(107, 105, 101), age=0.4, lines='none', seed=1, photo=True):
    """W x L metres of road from edge to edge. age 0..1: hairline and sealed cracks, bleached binder, broken edges with earth on them"""
    w, h = size; u = ((np.arange(w, dtype=np.float32) + 0.5) / w)[None]; x = u * W; n = lambda b, s, st=1.0: noise(w, h, W, L, b, seed * 100 + s, st)
    lum = 1 + 0.022 * n(1.3, 1, 2.5) + 0.018 * n(0.7, 2)                      # hardly any large stain: from the car they become dark blotches
    lane = np.abs(np.abs(x - W / 2) - W / 4)                                       # distance from the middle of the lane
    lum += (0.045 * np.exp(-((lane - 0.74) / 0.20) ** 2) - 0.035 * np.exp(-(lane / 0.22) ** 2)) * (1 + 0.35 * n(1.0, 3, 6.0))      # wheels polish the stone, oil drips between them
    g = grain('asphalt', w, h, W, L, photo); lum = lum[..., None] * (1 + (g - 1) * (1.05 + 0.3 * age))
    stone = np.random.default_rng(seed).random((h, w)); lum *= (1 + 0.22 * (stone > 0.988) - 0.18 * (stone < 0.012))[..., None]
    img = np.array(base, np.float32) * lum
    seam = np.exp(-((x - W / 2 - 0.05 * n(1.6, 4, 5.0).mean(1, keepdims=True) * 3) / 0.016) ** 2) * smooth(-0.6, 0.5, n(1.0, 5, 8.0)); img *= (1 - 0.24 * seam)[..., None]         # joint between the two passes of the paver
    c = _strokes(w, h, W, L, int(5 + 34 * age), seed + 10, (0.5, 2.6), (0.004, 0.011), 0.55); img *= (1 - 0.55 * c)[..., None]
    c = _strokes(w, h, W, L, max(0, round(4 * age - 1.7)), seed + 20, (1.5, 4.5), (0.035, 0.06), 0.6, 0.18); img = img * (1 - 0.8 * c[..., None]) + np.array([62, 62, 63]) * (1 + 0.05 * n(0.4, 6))[..., None] * 0.8 * c[..., None]
    # edges: earth and grit washed on the asphalt, a few tongues reach further in; the last centimetres have the colour of the verge
    e = np.minimum(x, W - x); far = np.where(x < W / 2, *(noise(w, h, W, L, 1.0, seed * 100 + s, 1.6) for s in (7, 8))); fine = n(0.45, 9)
    reach = 0.10 + 0.10 * age + 0.07 * far; m = smooth(-0.05, 0.05, reach - e + 0.05 * fine) * smooth(0.42, 0.25, e); dust = 0.30 * smooth(0.75, 0.05, e)
    dirt = DIRT * grain('gravel', w, h, W, L, photo); img = img * (1 - dust[..., None]) + (0.55 * img + 0.45 * DIRT) * dust[..., None]
    img = img * (1 - 0.92 * m[..., None]) + dirt * 0.92 * m[..., None]
    if lines != 'none':
        y = ((np.arange(h, dtype=np.float32) + 0.5) / h * L)[:, None] % 12.0; p = ((e > 0.13) & (e < 0.25)) * np.ones((h, 1), np.float32)
        if lines == 'centre': p = np.maximum(p, (np.abs(x - W / 2) < 0.055) & (y < 4.5))
        a = p * paint_wear(w, h, W, L, seed + 3)[0]; a = gaussian_filter(a, 0.6, mode='wrap')[..., None]; img = img * (1 - a) + PAINT * (0.90 + 0.10 * g) * a
    return np.clip(img, 0, 255).astype(np.uint8)


PAINT = np.array([186, 184, 174.0])


def paint_wear(w, h, W, L, seed):
    """how much paint is left (0..1) and its shade: rubbed off on the top of the stones, more in some places"""
    k = noise(w, h, W, L, 0.35, seed) + 0.55 * noise(w, h, W, L, 1.1, seed + 1); return smooth(-1.7, -0.7, k) * 0.94, 1 + 0.045 * noise(w, h, W, L, 0.9, seed + 2) + 0.03 * k


def paint(size=(2048, 256), photo=True):
    """painted lines: 6 m along x 0.5 m across, alpha = where the paint is left"""
    w, h = size; a, s = paint_wear(w, h, 6.0, 0.5, 31); img = PAINT * s[..., None] * (1 - 0.30 * (1 - a[..., None])); return np.dstack([np.clip(img, 0, 255), a * 255]).astype(np.uint8)


def verge(W=1.3, L=8.0, size=(512, 2048), photo=True, wood=False):
    """strip beside the asphalt, from its edge (left) outwards: grit, dry grass with bare earth, then the grass of the meadow"""
    w, h = size; x = ((np.arange(w, dtype=np.float32) + 0.5) / w * W)[None]; n = lambda b, s, st=1.0: noise(w, h, W, L, b, 700 + s, st)
    def ph(slot, amount):            # (wider than the strip: a cut of the photo)
        k = max(1, round(PHOTO_M[slot] / W)); g = grain(slot, w * k, h, W * k, L, photo)[:, :w]; return 1 + (g - 1) * amount
    green, dry = (np.array([88, 86, 58.0]), np.array([106, 99, 74.0])) if wood else (GREEN, DRY)
    gr = ph('grass', 0.95); dirt = DIRT * (0.92 if wood else 1.0) * ph('gravel', 0.95); t = x + 0.10 * n(1.0, 1) + 0.03 * n(0.4, 2)
    a, b = smooth(0.20, 0.36, t), smooth(0.45, 0.95, t + 0.10 * n(1.2, 3)); grass = dry * (1 - b[..., None]) + green * b[..., None]; bare = smooth(0.9, 1.7, n(1.1, 4)) * (1 - 0.7 * smooth(0.7, 1.1, x)); a = a * (1 - 0.8 * bare)
    img = dirt * (1 - a[..., None]) + grass * gr * (1 + 0.05 * n(0.8, 5))[..., None] * a[..., None]; return np.clip(img, 0, 255).astype(np.uint8)


GROUND = {          # colours of the ground: main, second, share of the second, photo of the grain
    'grass': (GREEN, DRY, 0.32, 'grass'), 'lawn': ((90, 104, 56), (112, 114, 70), 0.22, 'lawn'), 'field': ((106, 107, 66), (150, 139, 98), 0.45, 'grass'),
    'forest': ((84, 74, 54), (72, 80, 46), 0.35, 'ground')}
PHOTO_M['lawn'] = 2.7


def ground(kind='grass', side=14.0, size=2048, tint=(1, 1, 1), photo=True):
    return np.clip(_ground(kind, side, size, photo) * np.array(tint, np.float32), 0, 255).astype(np.uint8)


@functools.lru_cache(4)
def _ground(kind, side, size, photo):
    """14 x 14 m of ground: two colours in patches of every size, bare or matted spots, blades from the photo"""
    a, b, share, slot = GROUND[kind]; n = lambda be, s: noise(size, size, side, side, be, 900 + s + 20 * list(GROUND).index(kind)); g = grain(slot, size, size, side, side, photo)
    k = smooth(-0.5, 1.6, 0.55 * n(0.9, 1) + 0.65 * n(0.45, 2)) * share * 1.6; img = np.array(a) * (1 - k[..., None]) + np.array(b) * k[..., None]
    lum = 1 + 0.045 * n(1.0, 3) + 0.05 * n(0.5, 4); img = img * lum[..., None] * (1 + (g - 1) * (0.9 if kind != 'lawn' else 0.8))
    if kind != 'lawn': s = smooth(1.5, 2.3, n(1.0, 5) + 0.35 * n(0.4, 6))[..., None] * 0.55; img = img * (1 - s) + DIRT * (0.86 if kind != 'forest' else 0.6) * g * s
    return img.astype(np.float32)


def ballast(W=4.7, L=6.0, size=(1024, 1024), photo=True):
    """bed of a railway across (its slopes included) x 6 m: grey crushed stone, brown with rust and brake dust near the rails; the sleepers (one every
    60 cm) are painted too, for the distance where the real ones are not drawn"""
    w, h = size; x = np.abs((np.arange(w, dtype=np.float32) + 0.5) / w * W - W / 2)[None]; y = ((np.arange(h, dtype=np.float32) + 0.5) / h * L)[:, None]; n = lambda b, s: noise(w, h, W, L, b, 950 + s)
    g = grain('gravel', w, h, W, L, photo); g = 1 + (g - 1) * 1.7; stone = n(0.15, 1); lum = (1 + 0.05 * n(0.9, 2) + 0.10 * np.clip(stone, -1.6, 1.6))[..., None]
    rust = np.exp(-((x - 0.75) / 0.38) ** 2) * (0.8 + 0.2 * n(0.8, 3)); weed = smooth(1.35, 2.3, x) * smooth(0.2, 1.4, n(0.9, 4)); img = np.array([134, 129, 121.0]) * (1 - 0.55 * rust[..., None]) + np.array([108, 88, 70.0]) * 0.55 * rust[..., None]
    img = (img * (1 - 0.6 * weed[..., None]) + GREEN * 0.6 * weed[..., None]) * g * lum; d = np.abs((y % 0.6) - 0.3); m = ((d < 0.12) & (x < 1.2)) * 1.0; m = gaussian_filter(m, 0.7, mode='wrap')[..., None]; img = img * (1 - 0.18 * ((d < 0.16) & (x < 1.24)))[..., None]
    return np.clip(img * (1 - m) + np.array([143, 138, 128]) * (1 + 0.05 * n(0.6, 5))[..., None] * m, 0, 255).astype(np.uint8)


def pavement(W=1.5, L=2.0, size=(256, 512), photo=True):
    """across: stone kerb (first 14 cm), then asphalt or concrete of a village pavement; joints of the kerb every metre"""
    w, h = size; x = ((np.arange(w, dtype=np.float32) + 0.5) / w * W)[None]; y = ((np.arange(h, dtype=np.float32) + 0.5) / h * L)[:, None]; n = lambda b, s: noise(w, h, W, L, b, 980 + s)
    g = 1 + (grain('asphalt', w, h, W, L, photo) - 1) * 0.8; img = np.array([133, 129, 122.0]) * g * (1 + 0.05 * n(0.7, 1))[..., None]; k = (x < 0.14) * np.ones((h, 1)); img = np.where(k[..., None] > 0, np.array([163, 160, 153]) * (1 + 0.04 * n(0.3, 2))[..., None], img)
    j = ((np.abs(x - 0.145) < 0.007) | ((x < 0.14) & (np.abs(y % 1.0 - 0.5) < 0.006))) * 1.0; img *= (1 - 0.4 * gaussian_filter(j, 0.6, mode='wrap'))[..., None]; return np.clip(img, 0, 255).astype(np.uint8)


def rail():
    """columns: running surface, rusty side, black groove beside the rail in a level crossing"""
    n = noise(128, 256, 0.3, 2.0, 0.6, 970)[..., None]; img = np.empty((256, 128, 3), np.float32); img[:, :32] = np.array([138, 138, 137]) * (1 + 0.04 * n[:, :32]); img[:, 32:96] = np.array([104, 74, 54]) * (1 + 0.10 * n[:, 32:96]); img[:, 96:] = 30
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ repairs laid on the course (one picture, alpha tested)
DECALS = {'patch0': (0, 0, 512, 768), 'patch1': (512, 0, 1024, 768), 'trench': (0, 768, 1024, 896), 'seal0': (0, 896, 1024, 1024), 'manhole': (0, 1024, 192, 1216), 'drain': (192, 1024, 384, 1216), 'seal1': (384, 1024, 1024, 1216)}
DECAL_SIZE = (1024, 1216 + 64)


def decals(photo=True):
    """dark and faded patches (2 x 3 m), a trench across the road (4 x 0.5 m), sealed cracks (4 x 0.5 m), a manhole cover, a drain grate"""
    w, h = DECAL_SIZE; img = np.full((h, w, 4), 0, np.float32); img[..., :3] = 80
    def put(k, c, a): x0, y0, x1, y1 = DECALS[k]; img[y0:y1, x0:x1, :3] = c; img[y0:y1, x0:x1, 3] = a * 255
    for k, (W, L), col, s in (('patch0', (2, 3), (82, 82, 83), 1), ('patch1', (2, 3), (96, 95, 92), 2), ('trench', (4, .5), (84, 84, 84), 3)):
        x0, y0, x1, y1 = DECALS[k]; pw, ph_ = x1 - x0, y1 - y0; x, y = np.meshgrid((np.arange(pw) + .5) / pw * W, (np.arange(ph_) + .5) / ph_ * L); e = np.minimum.reduce([x, W - x, y, L - y])
        e = e + 0.010 * noise(pw, ph_, W, L, 1.0, s) - 0.035; g = grain('asphalt', pw, ph_, W, L, photo); c = np.array(col) * (1 + (g - 1) * 1.2) * (1 + 0.035 * noise(pw, ph_, W, L, 1.0, s + 5))[..., None]
        seal = np.exp(-((e - 0.022) / 0.016) ** 2) * smooth(-1.4, -0.2, noise(pw, ph_, W, L, 1.0, s + 9)); put(k, c * (1 - 0.30 * seal[..., None]), (e > 0) * 1.0)
    for k, s in (('seal0', 5), ('seal1', 6)):                       # bitumen poured on a crack: smooth, dark, never straight
        x0, y0, x1, y1 = DECALS[k]; pw, ph_ = x1 - x0, y1 - y0; X = (np.arange(pw) + .5) / pw; c = 0.5 + 0.055 * noise(pw, 8, 4, 1, 1.7, s)[0] * np.sin(np.pi * X) ** 0.5; y = ((np.arange(ph_) + .5) / ph_)[:, None]
        half = (0.050 + 0.012 * noise(pw, 8, 4, 1, 0.9, s + 3)[1]) * np.minimum(np.minimum(X, 1 - X) * 14, 1); put(k, np.array([79, 79, 79]) * (1 + 0.05 * noise(pw, ph_, 4, .5, 0.6, s))[..., None], (np.abs(y - c) < half) * 1.0)
    q = 192; x, y = np.meshgrid(np.linspace(-1, 1, q), np.linspace(-1, 1, q)); r = np.hypot(x, y); nz = noise(q, q, .7, .7, 0.6, 12)
    m = 104 + 8 * nz - 26 * ((np.sin(x * 26) > 0.3) & (np.sin(y * 26) > 0.3) & (r < 0.72)); m = np.where((r > 0.78) & (r < 0.83), 48, np.where(r > 0.83, 118 + 6 * nz, m)); put('manhole', m[..., None] * np.array([1.0, 0.97, 0.93]), (r < 0.97) * 1.0)
    m = 98 + 7 * nz; m = np.where((np.abs(x) < 0.78) & (np.abs(y) < 0.78) & (np.sin(x * 22) > -0.1), 30, m); put('drain', m[..., None] * np.array([1.0, 0.98, 0.95]), (np.maximum(abs(x), abs(y)) < 0.96) * 1.0)
    return np.clip(img, 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ tufts: 8 pictures of 0.8 x 0.4 m (2 columns, 4 rows)
def tufts(kind='grass', cell=(512, 256)):
    """kind 'grass': blades of the meadow (hidden where GrassFX draws its own); 'weeds': dry stalks, seed heads, broad leaves, small flowers"""
    S = 2; cw, ch = cell; r = np.random.default_rng(5 if kind == 'grass' else 6); out = Image.new('RGBA', (cw * 2, ch * 4)); px = cw * S / 0.8
    for k in range(8):
        im = Image.new('RGBA', (cw * S, ch * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); weeds = kind == 'weeds'; dry = k % 4 == 3 if not weeds else k in (0, 1, 4, 5)
        base = np.array([134, 128, 82.0]) if dry else np.array([100, 108, 60.0]); n = (70 if dry else 95) if weeds else 210; items = []
        for _ in range(n):
            u = np.clip(r.normal(0, 0.30 if weeds else 0.36), -0.92, 0.92); hgt = r.uniform(0.3, 1.0) ** 0.8 * (1 - 0.55 * u * u) * (0.97 if weeds else 0.80); lean = r.normal(0, 0.30) + u * 0.30; items.append((hgt, u, lean))
        for hgt, u, lean in sorted(items, reverse=True):          # tall ones behind
            x0 = (0.5 + u / 2 * 0.86) * cw * S; H = hgt * ch * S * 0.96; t = np.linspace(0, 1, 9); x = x0 + lean * H * (0.35 * t + 0.65 * t ** 2.2); y = ch * S - H * (t - 0.12 * abs(lean) * t ** 3); wd = px * r.uniform(0.0022, 0.0046) * (0.75 if dry else 1)
            hw = wd * (1 - t ** 2.0) + 0.35 * S; c = base * r.uniform(0.78, 1.18) * (1 + r.normal(0, 0.05, 3)); c = c + ((np.array([92, 102, 54]) if dry else np.array([140, 128, 80])) - c) * r.uniform(0, 0.6)
            for j in range(8): q = c * (0.76 + 0.36 * (t[j] * hgt) ** 0.6); d.polygon([(x[j] - hw[j], y[j]), (x[j] + hw[j], y[j]), (x[j + 1] + hw[j + 1], y[j + 1]), (x[j + 1] - hw[j + 1], y[j + 1])], fill=(*np.clip(q, 0, 255).astype(int), 255))
            if weeds and dry and hgt > 0.55:                        # seed head
                for j in range(9): a = r.normal(0, 1, 2) * [0.004 * px, 0.012 * px]; z = 0.0026 * px * r.uniform(.7, 1.3); d.ellipse([x[-1] + a[0] - z, y[-1] + a[1] - z * 1.8, x[-1] + a[0] + z, y[-1] + a[1] + z * 1.8], fill=(*np.clip(np.array([158, 142, 100]) * r.uniform(.8, 1.12), 0, 255).astype(int), 255))
        if weeds and not dry:                                       # broad leaves low down, a few flowers
            for _ in range(34):
                a = r.uniform(-1.2, 1.2); ln = px * r.uniform(0.05, 0.13); x0 = cw * S * r.uniform(0.25, 0.75); y0 = ch * S - px * r.uniform(0, 0.10); dx, dy = np.sin(a) * ln, -np.cos(a) * ln; nx, ny = -dy * 0.20, dx * 0.20; c = np.array([82, 100, 48]) * r.uniform(0.70, 1.2)
                d.polygon([(x0, y0), (x0 + dx * .5 + nx, y0 + dy * .5 + ny), (x0 + dx, y0 + dy), (x0 + dx * .5 - nx, y0 + dy * .5 - ny)], fill=(*np.clip(c, 0, 255).astype(int), 255)); d.line([(x0, y0), (x0 + dx, y0 + dy)], fill=(*np.clip(c * 1.2, 0, 255).astype(int), 255), width=S)
            for _ in range(r.integers(4, 9)):
                x0, y0 = cw * S * r.uniform(0.2, 0.8), ch * S * r.uniform(0.12, 0.6); z = px * 0.007; c = (214, 208, 190) if k in (2, 6) else (206, 178, 66); d.line([(x0, y0), (x0 + r.normal() * 8 * S, ch * S)], fill=(92, 104, 56, 255), width=S)
                for j in range(5): a = j * 1.257; d.ellipse([x0 + np.cos(a) * z - z * .75, y0 + np.sin(a) * z * .6 - z * .6, x0 + np.cos(a) * z + z * .75, y0 + np.sin(a) * z * .6 + z * .6], fill=(*c, 255))
        a = np.asarray(im, np.float32); al = a[..., 3:] / 255; c = a[..., :3] * al; big = gaussian_filter(c, (9 * S, 9 * S, 0), truncate=2.0) / np.maximum(gaussian_filter(al, (9 * S, 9 * S, 0)), 1e-3); far = gaussian_filter(al, (9 * S, 9 * S, 0)) > 1e-3
        c = np.where(al > 0.5, a[..., :3], np.where(far, big, base * 0.8)); a = np.dstack([c, a[..., 3]]).astype(np.uint8)        # colour goes on under the transparent part: no dark rim
        m = np.stack([np.asarray(Image.fromarray(a[..., j]).resize((cw, ch), Image.BOX)) for j in range(4)], -1); out.paste(Image.fromarray(m, 'RGBA'), (k % 2 * cw, k // 2 * ch))
    return np.asarray(out)
