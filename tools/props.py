"""People, parked cars and race equipment: one picture (atlas) drawn by code and the light geometry of every object.
Only shapes: where they stand is decided in life.py (villages, car parks) and race.py (event). Generic, no real make."""
import math, functools
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from scipy.ndimage import gaussian_filter
import dds
from street import _font

W, H = 2048, 2048
CELL = {}                                       # name -> (x, y, w, h) in the atlas
PW, PH, PM = 128, 320, 2.1                       # cell of a person: 0.84 x 2.1 m
SKIN = ((224, 178, 150), (206, 156, 124), (232, 190, 166), (150, 104, 78), (214, 168, 140))
# height, width, skin, hair, hair style, top, sort of top, legs, sort of legs, pose, extra
FOLK = [(1.78, 1.00, 0, (52, 38, 30), 'short', (44, 62, 92), 'jacket', (58, 66, 84), 'long', 'crossed', ''),
        (1.80, 1.02, 1, (30, 24, 22), 'short', (176, 44, 40), 'shirt', (72, 74, 80), 'long', 'up', 'cap'),
        (1.67, 0.88, 2, (112, 70, 40), 'long', (222, 214, 200), 'shirt', (46, 58, 88), 'long', 'phone', ''),
        (1.75, 1.05, 4, (86, 80, 76), 'short', (92, 104, 66), 'jacket', (108, 96, 78), 'long', 'pockets', 'cap'),
        (1.64, 0.90, 0, (40, 30, 28), 'long', (150, 58, 88), 'jacket', (36, 38, 44), 'long', 'down', 'bag'),
        (1.76, 1.00, 3, (22, 20, 20), 'short', (228, 226, 220), 'shirt', (50, 52, 58), 'long', 'clap', ''),
        (1.28, 0.84, 2, (140, 98, 56), 'short', (232, 170, 40), 'shirt', (60, 78, 116), 'short', 'up1', 'cap'),
        (1.73, 1.12, 1, (206, 204, 200), 'short', (106, 122, 142), 'shirt', (124, 112, 92), 'long', 'hips', ''),
        (1.82, 0.98, 0, (72, 50, 34), 'short', (34, 92, 82), 'hood', (84, 84, 88), 'long', 'point', ''),
        (1.66, 0.88, 4, (58, 40, 32), 'tail', (74, 108, 152), 'jacket', (150, 138, 122), 'skirt', 'walk', 'bag'),
        (1.77, 1.00, 1, (44, 36, 32), 'short', (118, 82, 54), 'jacket', (52, 58, 74), 'long', 'walk', 'pack'),
        (1.62, 1.04, 2, (214, 210, 204), 'long', (128, 60, 60), 'jacket', (68, 62, 66), 'skirt', 'pockets', '')]
STAFF = [(1.78, 1.02, 1, (46, 36, 30), 'short', (250, 122, 20), 'vest', (52, 56, 66), 'long', 'flag', 'cap'),
         (1.70, 0.94, 0, (96, 62, 40), 'tail', (236, 226, 40), 'vest', (48, 50, 58), 'long', 'radio', ''),
         (1.76, 1.08, 4, (168, 164, 160), 'short', (250, 122, 20), 'vest', (66, 66, 72), 'long', 'hips', 'cap'),
         (1.80, 1.00, 2, (60, 44, 34), 'short', (236, 226, 40), 'vest', (40, 44, 54), 'long', 'pockets', 'cap')]
FANS, MARSHALS = range(12), range(12, 16)
TOWN, WALKERS = (0, 2, 3, 4, 6, 7, 8, 11), (9, 10)             # those seen in a village: standing, walking
ALLP = FOLK + STAFF
for _i in range(16):
    for _b in range(2): CELL['p%d%s' % (_i, 'b' * _b)] = (_i * PW, _b * PH, PW, PH)
SWATCH = {'white': (226, 226, 220), 'red': (184, 26, 26), 'dark': (34, 36, 40), 'zinc': (150, 154, 156), 'yellow': (238, 206, 30), 'orange': (240, 120, 24), 'wood': (150, 116, 76), 'glass': (30, 38, 46), 'under': (16, 16, 18), 'green': (44, 104, 62)}
for _i, _n in enumerate(SWATCH): CELL[_n] = (1728 + _i % 5 * 64, 640 + _i // 5 * 64, 64, 64)
CELL.update(bale=(1728, 768, 192, 96), bale_end=(1920, 768, 128, 96), tyres=(1728, 864, 128, 128), tyre_top=(1856, 864, 128, 128), concrete=(1728, 992, 256, 128), plastic_r=(1728, 1120, 128, 128),
            plastic_w=(1856, 1120, 128, 128), tape=(1728, 1248, 256, 32), fence=(1728, 1280, 320, 160), post=(1728, 1440, 128, 128), windscreen=(1856, 1440, 192, 128), flag=(1728, 1568, 128, 32), light=(1856, 1568, 192, 32), van_t=(0, 1856, 512, 64), rescue_t=(512, 1856, 512, 64))


def _soft(rgb, seed, k=10):
    """noise of two sizes over a flat colour picture"""
    h, w = rgb.shape[:2]; r = np.random.default_rng(seed); n = gaussian_filter(r.random((h, w)), 1.2) * 3 + gaussian_filter(r.random((h, w)), 14) * 28
    return np.clip(rgb + ((n - n.mean()) * k * 3)[..., None], 0, 255)


# ---------------------------------------------------------------- people
def person(spec, back=False):
    """one figure seen from the front or from behind; every limb is a soft-edged solid lit from the upper left"""
    ht, wd, sk, hair, style, top, kind, legs, lk, pose, extra = spec; q = 3; w, h = PW * q, PH * q; px = h / PM; f = ht / 1.76; g = f * (0.75 + 0.25 * wd); skin = SKIN[sk]
    C = np.zeros((h, w, 3), np.float32); A = np.zeros((h, w), np.float32); mir = -1 if back else 1
    X = lambda x: w / 2 + x * mir * px; Y = lambda y: h - 3 - y * px

    def part(draw, col, deep=0.030, fold=0.0):
        im = Image.new('L', (w, h), 0); draw(ImageDraw.Draw(im)); bb = im.getbbox()
        if not bb: return
        e_ = int(deep * px * 3 + 8); y0, y1, x0, x1 = max(bb[1] - e_, 0), bb[3] + e_, max(bb[0] - e_, 0), bb[2] + e_; o = (slice(y0, y1), slice(x0, x1)); m = np.asarray(im, np.float32)[o] / 255          # only the piece it covers
        b = gaussian_filter(m, deep * px, truncate=3); gy, gx = np.gradient(b); s = 1 + np.clip((gx * 0.75 + gy * 1.0) * deep * px * 1.25, -0.42, 0.30)          # (the light comes from above, on the left)
        if fold: s += fold * (gaussian_filter(np.random.default_rng(int(sum(col)) + len(pose)).random(m.shape, np.float32), (px * 0.020, px * 0.009)) - 0.5) * 9
        e = gaussian_filter(m, 0.012 * px)[..., None] * (1 - m[..., None]) * 0.5; C[o] = C[o] * (1 - e) * (1 - m[..., None]) + np.asarray(col, np.float32) * s[..., None] * m[..., None]; A[o] = np.maximum(A[o], m)

    def limb(pts, rad):          # chain of joints with a radius at each
        def d(D):
            for (x0, y0), (x1, y1), r0, r1 in zip(pts, pts[1:], rad, rad[1:]):
                a, b = np.array([X(x0), Y(y0)]), np.array([X(x1), Y(y1)]); v = b - a; n = np.array([-v[1], v[0]]) / (np.linalg.norm(v) + 1e-6)
                D.polygon([tuple(p) for p in (a + n * r0 * px, b + n * r1 * px, b - n * r1 * px, a - n * r0 * px)], fill=255)
                for p, r in ((a, r0), (b, r1)): D.ellipse([p[0] - r * px, p[1] - r * px, p[0] + r * px, p[1] + r * px], fill=255)
        return d
    poly = lambda P: (lambda D: D.polygon([(X(a * g), Y(b * f)) for a, b in P], fill=255))
    ell = lambda x, y, a, b: (lambda D: D.ellipse([min(X(x - a), X(x + a)), Y(y + b), max(X(x - a), X(x + a)), Y(y - b)], fill=255))
    P = lambda L: [(a * g, b * f) for a, b in L]; R = lambda *r: [v * g for v in r]
    dark = lambda c, k: tuple(v * k for v in c); shoe = (44, 40, 40) if sum(top) % 2 else (196, 194, 190)
    step = pose == 'walk'; cloth = skin if lk in ('skirt', 'short') else legs
    for s in (1, -1):          # legs, the one behind first
        kx, fx, fy = (0.095, 0.10, 0.05) if not step else ((0.10, 0.13, 0.05) if s < 0 else (0.07, 0.055, 0.16)); c = dark(cloth, 0.72) if step and s > 0 else cloth
        part(limb(P([(fx * s, fy + 0.02), (fx * s + 0.018 * s, fy - 0.012)]), R(0.040, 0.044)), dark(shoe, 0.85 if back else 1), 0.02)
        part(limb(P([(0.085 * s, 0.88), (kx * s, 0.49), (fx * s, fy + 0.05)]), R(0.088, 0.062 if lk == 'long' else 0.052, 0.052 if lk == 'long' else 0.036)), c, 0.032, 0.05 if cloth is legs else 0)
    if lk == 'short': [part(limb(P([(0.085 * s, 0.88), (0.10 * s, 0.56)]), R(0.092, 0.085)), legs, 0.03, 0.05) for s in (1, -1)]
    if lk == 'skirt': part(poly([(-0.155, 0.98), (0.155, 0.98), (0.215, 0.48), (-0.215, 0.48)]), legs, 0.05, 0.06)
    sleeve = dark(top, 0.93) if kind != 'vest' else (70, 78, 92); bare = kind == 'shirt'; hand = skin; sh = 0.192
    arms = {'down': ((.265, 1.13, .262, .86), (.265, 1.13, .262, .86)), 'pockets': ((.29, 1.14, .185, .95), (.29, 1.14, .185, .95)), 'hips': ((.35, 1.17, .175, 1.00), (.35, 1.17, .175, 1.00)), 'up': ((.33, 1.55, .27, 1.82), (.33, 1.52, .30, 1.80)),
            'up1': ((.33, 1.55, .27, 1.82), (.265, 1.13, .262, .86)), 'phone': ((.255, 1.14, .06, 1.38), (.265, 1.13, .262, .86)), 'clap': ((.27, 1.15, .035, 1.24), (.27, 1.15, .035, 1.21)), 'point': ((.35, 1.33, .385, 1.46), (.28, 1.14, .18, .95)),
            'crossed': ((.265, 1.16, -.13, 1.17), (.265, 1.15, -.12, 1.225)), 'walk': ((.27, 1.14, .23, .90), (.265, 1.13, .30, .90)), 'flag': ((.30, 1.17, .30, 1.36), (.265, 1.13, .262, .86)), 'radio': ((.29, 1.17, .115, 1.47), (.29, 1.14, .185, .95))}[pose]

    def arm(s, a):
        ex, ey, hx, hy = a; part(limb(P([(sh * s, 1.40), (ex * s, ey)]), R(0.050, 0.044)), sleeve, 0.026, 0.06)
        low = P([(ex * s, ey), (hx * s, hy)]); part(limb(low, R(0.043, 0.034)), skin if bare else sleeve, 0.022, 0 if bare else 0.05)
        if pose != 'pockets' and not (pose == 'radio' and s < 0): part(ell(hx * s * g, hy * f, 0.040 * g, 0.048 * g), hand, 0.018)
    front = pose in ('crossed', 'phone', 'clap', 'radio') and not back; side = [(s, arms[k]) for k, s in enumerate((1, -1))]
    if not front: [arm(*a) for a in side]
    hy = 1.645 * f; r = 0.083 * (0.55 + 0.45 * f) * 1.06; hv = r * 1.32
    if style in ('long', 'tail') and not back: part(ell(0, hy + 0.005, r * 1.18, hv * 1.12), dark(hair, 0.8), 0.03); style == 'long' and part(poly([(-0.10, 1.64), (0.10, 1.64), (0.112, 1.43), (-0.112, 1.43)]), dark(hair, 0.8), 0.03)
    part(limb(P([(0, 1.40), (0, 1.54)]), R(0.060, 0.052)), dark(skin, 0.86), 0.02)
    hem = 0.86 if kind in ('jacket', 'hood', 'vest') else 0.93; wv = 0.155 if style in ('long', 'tail') else 0.168
    part(poly([(-0.075, 1.475), (0.075, 1.475), (0.175, 1.45), (0.232, 1.385), (0.205, 1.22), (wv, 1.05), (0.178, hem), (-0.178, hem), (-wv, 1.05), (-0.205, 1.22), (-0.232, 1.385), (-0.175, 1.45)]), top, 0.055, 0.055)
    if kind == 'jacket' and not back: part(poly([(-0.006, 1.46), (0.006, 1.46), (0.006, hem), (-0.006, hem)]), dark(top, 0.5), 0.004); part(poly([(-0.06, 1.48), (0.06, 1.48), (0, 1.36)]), (206, 202, 194) if sum(top) % 3 else dark(top, 0.6), 0.02)
    if kind == 'hood': part(ell(0, 1.485 * f, 0.105 * g, 0.045 * f), dark(top, 0.86), 0.02)
    if kind == 'vest':
        for y in (1.02, 1.17): part(poly([(-0.178, y), (0.178, y), (0.182, y + 0.045), (-0.182, y + 0.045)]), (222, 226, 226), 0.05)
        for s in (1, -1): part(poly([(0.09 * s, 1.47), (0.13 * s, 1.465), (0.13 * s, 1.21), (0.09 * s, 1.21)]), (222, 226, 226), 0.03)
    if extra == 'pack': part((lambda D: D.rounded_rectangle([X(0) - 0.15 * g * px, Y(1.43 * f), X(0) + 0.15 * g * px, Y(1.00 * f)], 0.05 * px, fill=255)), (52, 70, 58), 0.05, 0.05) if back else [part(limb(P([(0.12 * s, 1.45), (0.135 * s, 1.12)]), R(0.017, 0.017)), (44, 60, 50), 0.01) for s in (1, -1)]
    if extra == 'bag': part(limb(P([(-0.10, 1.45), (0.21, 0.98)]), R(0.011, 0.011)), (60, 40, 30), 0.008); part(poly([(0.13, 1.00), (0.31, 1.00), (0.30, 0.80), (0.14, 0.80)]), (92, 58, 40), 0.03)
    if front: [arm(*a) for a in side]
    # head
    [part(ell(r * 1.0 * s, hy - 0.005, 0.014, 0.024), dark(skin, 0.9), 0.01) for s in (1, -1)]
    part(ell(0, hy, r, hv), skin, 0.045)
    if back:
        part(ell(0, hy + 0.012, r * 1.05, hv * (0.98 if style == 'short' else 1.08)), hair, 0.04, 0.10); style == 'long' and part(poly([(-0.10, 1.66), (0.10, 1.66), (0.115, 1.42), (-0.115, 1.42)]), hair, 0.04, 0.10)
        if style == 'tail': part(limb(P([(0, 1.67), (0.01, 1.46)]), R(0.032, 0.020)), hair, 0.02, 0.1)
    else:
        for s in (1, -1):
            part(ell(0.031 * s, hy + 0.012, 0.0115, 0.0075), (48, 38, 34), 0.004); part(ell(0.031 * s, hy + 0.032, 0.017, 0.0045), dark(hair, 0.8) if sum(hair) < 500 else (150, 140, 130), 0.004)
        part(ell(0, hy - 0.016, 0.0115, 0.020), dark(skin, 0.95), 0.010); part(ell(0, hy - 0.055, 0.023, 0.0065), (164, 88, 80), 0.005)
        # hair: a cap over the forehead, lower at the sides
        part(lambda D: (D.pieslice([X(0) - r * 1.07 * px, Y(hy + hv * 1.10), X(0) + r * 1.07 * px, Y(hy - hv * 0.72)], 180, 360, fill=255), D.ellipse([X(0) - r * 0.80 * px, Y(hy + hv * 0.52), X(0) + r * 0.80 * px, Y(hy - hv * 0.5)], fill=0)), hair, 0.03, 0.08)
    if extra == 'cap':
        cc = dark(top, 0.62) if kind != 'vest' else (238, 238, 232); part(lambda D: D.pieslice([X(0) - r * 1.13 * px, Y(hy + hv * 1.16), X(0) + r * 1.13 * px, Y(hy - hv * 0.30)], 180, 360, fill=255), cc, 0.03)
        if not back: part(ell(0, hy + hv * 0.43, r * 1.16, 0.017), dark(cc, 0.7), 0.01)
    if pose == 'phone' and not back: part(poly([(0.025, 1.36), (0.105, 1.36), (0.105, 1.475), (0.025, 1.475)]), (26, 26, 30), 0.01)
    if pose == 'radio': part(limb(P([(0.115, 1.42), (0.12, 1.55), (0.122, 1.66)]), R(0.024, 0.022, 0.005)), (28, 28, 30), 0.01)
    if pose == 'flag':          # a rolled yellow flag held upright
        part(limb(P([(0.30, 0.95), (0.30, 1.92)]), R(0.009, 0.009)), (120, 96, 70), 0.008); part(poly([(0.30, 1.90), (0.33, 1.90), (0.405, 1.66), (0.375, 1.44), (0.335, 1.40), (0.30, 1.42)]), (244, 208, 20), 0.03, 0.14)
        part(ell(0.30 * g, 1.36 * f, 0.040 * g, 0.048 * g), hand, 0.018)
    sm = lambda a: np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).resize((PW, PH), Image.BOX)).astype(np.float32); C, A = sm(C), sm(A * 255)[..., None] / 255
    fill = gaussian_filter(C, (5, 5, 0)) / np.maximum(gaussian_filter(A, (5, 5, 0)), 1e-3)          # colour goes on past the edge: no dark halo in the small sizes
    return np.dstack([np.clip(C + fill * (1 - A), 0, 255), A * 255]).astype(np.uint8)


# ---------------------------------------------------------------- cars
PAINT = {'white': (222, 224, 222), 'silver': (164, 168, 172), 'grey': (88, 92, 98), 'black': (30, 32, 36), 'red': (158, 26, 30), 'blue': (34, 62, 116), 'light': (112, 146, 176), 'sand': (164, 150, 124)}
# length, half width, height, belt line; top line of the side from the tail to the nose (x, y), glass between (rear screen, front screen) points; wheels; doors
BODY = {'city': (3.58, 0.80, 1.49, 0.93, [(0, .86), (.05, 1.02), (.30, 1.40), (.75, 1.49), (1.90, 1.46), (2.72, .98), (3.38, .80), (3.58, .60)], (0.58, 2.98), 3),
        'hatch': (4.05, 0.87, 1.45, 0.94, [(0, .84), (.06, 1.00), (.42, 1.36), (.95, 1.45), (2.15, 1.42), (3.02, .98), (3.84, .80), (4.05, .58)], (0.72, 3.26), 5),
        'estate': (4.52, 0.88, 1.47, 0.95, [(0, .86), (.05, 1.04), (.36, 1.42), (.95, 1.47), (2.45, 1.44), (3.40, .98), (4.28, .80), (4.52, .58)], (0.78, 3.66), 5),
        'suv': (4.32, 0.91, 1.67, 1.07, [(0, .98), (.05, 1.14), (.34, 1.58), (.95, 1.67), (2.30, 1.64), (3.10, 1.12), (4.12, .97), (4.32, .72)], (0.80, 3.48), 5),
        'hatch_b': (4.03, 0.85, 1.49, 0.95, [(0, .82), (.03, 1.02), (.36, 1.42), (.92, 1.49), (1.92, 1.46), (3.04, .99), (3.80, .80), (4.03, .55)], (0.74, 3.24), 3),
        'van': (5.60, 1.00, 2.55, 1.28, [(0, 2.40), (.04, 2.50), (.30, 2.55), (2.40, 2.55), (3.85, 2.48), (4.62, 1.40), (5.42, 1.08), (5.60, .80)], (0.95, 4.72), 0),
        'rescue': (4.72, 0.95, 1.86, 1.12, [(0, 1.60), (.05, 1.70), (.22, 1.82), (.95, 1.86), (2.50, 1.83), (3.28, 1.18), (4.50, 1.04), (4.72, .76)], (0.88, 3.80), 5)}
CARS = [('city', 'white'), ('city', 'red'), ('city', 'light'), ('hatch', 'silver'), ('hatch', 'grey'), ('hatch', 'blue'), ('estate', 'black'), ('estate', 'silver'), ('suv', 'white'), ('suv', 'sand'), ('hatch_b', 'grey'), ('hatch_b', 'red')]
COMMON, RARE = range(10), (10, 11)
SW, SH, EW = 512, 160, 176                       # side, and the two ends beside it
for _i in range(len(CARS)):
    _x, _y = _i % 2 * 864, 640 + _i // 2 * SH; CELL['c%d' % _i] = (_x, _y, SW, SH); CELL['c%df' % _i] = (_x + SW, _y, EW, SH); CELL['c%dr' % _i] = (_x + SW + EW, _y, EW, SH)
for _i, _n in enumerate(('van', 'rescue')):
    _x, _y = _i * 1024, 1600; CELL[_n] = (_x, _y, 640, 256); CELL[_n + 'f'] = (_x + 640, _y, 192, 256); CELL[_n + 'r'] = (_x + 832, _y, 192, 256)


def _car(body, col, view, size, livery=None):
    """side (nose to the right), front or rear of a car, from the ground to its top; under the sills only the wheels are solid"""
    L, hw, ht, belt, top, wh, doors = BODY[body]; q = 4; w, h = size[0] * q, size[1] * q; span = L if view == 's' else 2 * hw; sx, sy = w / span, h / ht
    im = Image.new('RGBA', (w, h), tuple(col) + (255,)); D = ImageDraw.Draw(im); P = lambda L_: [(a * sx, h - b * sy) for a, b in L_]
    pol = lambda c, L_: D.polygon(P(L_), fill=tuple(int(v) for v in c) + (255,)); dk = tuple(int(v * 0.55) for v in col); lt = tuple(min(255, int(v * 1.18 + 14)) for v in col)
    box = lambda c, x0, y0, x1, y1: pol(c, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]); line = lambda c, L_, t: D.line(P(L_), fill=tuple(c) + (255,), width=max(1, int(t * sx)), joint='curve')
    ell = lambda c, x, y, a, b: D.ellipse([(x - a) * sx, h - (y + b) * sy, (x + a) * sx, h - (y - b) * sy], fill=tuple(c) + (255,))
    b_ = hw * 2; glass, trim, lamp, red = (28, 35, 42), (24, 25, 28), (214, 222, 226), (150, 18, 20); van = body in ('van', 'rescue')
    ay = np.linspace(1, 0, h)[:, None] * ht; sh = np.interp(ay, [0, .25, .5, belt * .86, belt, ht], [.62, .74, .92, 1.10, 1.0, .96])
    if view == 's':
        R = 0.315 if not van else 0.35; topy = lambda x: np.interp(x, [p[0] for p in top], [p[1] for p in top]); win0, win1 = [p[0] for p in top][1] + .20, next(p[0] for p in top[4:] if p[1] < belt + .1)
        for x in wh: ell(dk, x, R, R * 1.24, R * 1.24)
        if livery:
            box(livery[0], 0, belt * .62, L, belt * .86); line((255, 255, 255), [(0, belt * .60), (L, belt * .60)], .025)
            n = 11
            for k in range(n): pol(livery[1], [(k * L / n, belt * .40), ((k + .5) * L / n, belt * .40), ((k + .8) * L / n, belt * .56), ((k + .3) * L / n, belt * .56)])
        # windows: from the tail to the foot of the windscreen, with their pillars
        lo = belt + .035; rise = .07 if body == 'hatch_b' else .03; s0, s1 = win0 + .12, win1 - .20
        if body != 'van':
            xs = np.linspace(s0, s1, 24); hi = np.minimum(topy(xs) - .085, ht - .10); base = lo + rise * (1 - (xs - s0) / (s1 - s0)); k = hi > base + .03; pol(glass, [(x, y) for x, y in zip(xs[k], hi[k])] + [(x, y) for x, y in zip(xs[k][::-1], base[k][::-1])])
            mid = {3: (1.28,), 5: (1.10, 1.98)}[doors]; mid = [m * L / 4.05 for m in mid]
            for m in mid: pol(col if doors == 3 else trim, [(m - .035, lo - .02), (m + .035, lo - .02), (m + .02, ht - .05), (m - .05, ht - .05)])
            for x in ((mid[0], 2.86 * L / 4.05) if doors == 3 else (mid[1], 2.88 * L / 4.05)): line(dk, [(x, .30), (x + .02, lo)], .012)
            if doors == 5: line(dk, [(mid[0] + .15, .52), (mid[0] - .02, lo)], .012)
            for m in (mid[:1] if doors == 3 else mid): box(dk, m + .10, lo - .13, m + .27, lo - .095)
        else:
            pol(glass, [(3.10, 1.40), (4.42, 1.40), (3.92, 2.20), (3.10, 2.20)]); box(glass, 1.7, 1.55, 2.7, 2.12)
            for x in (1.55, 2.95, 4.40): line(dk, [(x, .35), (x, 2.40)], .014)
        line(dk, [(.1, belt - .10), (L - .5, belt - .16)], .014); box(trim, .02, .20, L - .02, .27); box(dk, 0, .34, .10, .36)
        if body == 'hatch_b':          # tall lamp beside the rear window, long swept-back front lamp
            pol(red, [(.02, .86), (.17, .90), (.30, 1.22), (.17, 1.20), (.03, 1.02)]); pol(lamp, [(L - .20, .60), (L - .10, .66), (L - .50, .82), (L - .66, .83), (L - .42, .68)])
        elif not van: pol(red, [(0, .74), (.20, .78), (.20, .90), (0, .92)]); pol(lamp, [(L - .10, .58), (L - .10, .70), (L - .42, .78), (L - .34, .62)])
        else: box(red, 0, .75, .07, 1.05); pol(lamp, [(L - .12, .68), (L - .12, .86), (L - .42, .95), (L - .36, .74)])
    else:
        lampy = .70 if not van else .84; fr = view == 'f'
        if fr:
            box(dk, 0, .60 * lampy / .7, b_, .605 * lampy / .7)
            if body == 'hatch_b':          # thin upper slot, wide mouth under it, lamps that climb along the wings
                box(trim, b_ * .36, .625, b_ * .64, .66); pol(trim, [(b_ * .24, .50), (b_ * .76, .50), (b_ * .68, .30), (b_ * .32, .30)])
                for s in (0, 1): pol(lamp, [(abs(s * b_ - x), y) for x, y in ((.06, .82), (.17, .80), (.40, .63), (.36, .57), (.18, .60), (.05, .72))]); ell((236, 238, 238), abs(s * b_ - .27), .635, .045, .045)
            else:
                box(trim, b_ * .30, lampy - .07, b_ * .70, lampy + .04); box(trim, b_ * .18, .28, b_ * .82, .40)
                for s in (0, 1): pol(lamp, [(abs(s * b_ - x), y) for x, y in ((.04, lampy + .06), (.42, lampy + .02), (.38, lampy - .08), (.06, lampy - .07))])
        else:
            if body == 'hatch_b': [pol(red, [(abs(s * b_ - x), y) for x, y in ((.02, .84), (.15, .84), (.12, 1.02), (.02, 1.02))]) for s in (0, 1)]
            else: [box(red, abs(s * b_ - .03), lampy, abs(s * b_ - (.25 if not van else .16)), lampy + (.16 if not van else .34)) for s in (0, 1)]
            box(dk, 0, .52, b_, .53); box(trim, b_ * .15, .24, b_ * .85, .32)
            if body == 'van':
                line(dk, [(b_ / 2, .5), (b_ / 2, 2.4)], .012); [box(glass, b_ * a, 1.55, b_ * (a + .30), 2.12) for a in (.14, .56)]
        if livery: box(livery[0], 0, belt * .72, b_, belt * .84)
        box((226, 228, 226), b_ / 2 - .26, .40, b_ / 2 + .26, .50); [box((90, 92, 96), b_ / 2 - .17 + k * .055, .425, b_ / 2 - .14 + k * .055, .475) for k in range(7) if k != 3]
    a = np.asarray(im).astype(np.float32); a[..., :3] *= sh[..., None]; im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); D = ImageDraw.Draw(im)
    under = Image.new('L', (w, h), 255); U = ImageDraw.Draw(under); U.rectangle([0, h - .21 * sy, w, h], fill=0)          # nothing below the sills but the wheels
    if view == 's':
        for x in wh:
            ell((20, 20, 22), x, R, R, R); U.ellipse([(x - R) * sx, h - 2 * R * sy, (x + R) * sx, h], fill=255); ell((150, 153, 156), x, R, R * .66, R * .66)
            for k in range(5): t = k * 2 * math.pi / 5 + x; pol((52, 54, 58), [(x + R * .60 * math.cos(t + d) * (1 if d else .25), R + R * .60 * math.sin(t + d) * (1 if d else .25)) for d in (0, -.30, .30)])
            ell((120, 122, 126), x, R, R * .15, R * .15)
    else:
        for x in (.05, b_ - .25): box((20, 20, 22), x, 0, x + .20, .24); U.rectangle([x * sx, h - .24 * sy, (x + .20) * sx, h], fill=255)
    im.putalpha(under); return np.asarray(im.resize(size, Image.BOX))


# ---------------------------------------------------------------- the picture
@functools.lru_cache(1)
def atlas():
    A = np.zeros((H, W, 4), np.uint8); r = np.random.default_rng(3)

    def put(n, a):
        x, y, w, h = CELL[n]; a = np.asarray(a)
        if a.shape[2] == 3: a = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])
        A[y:y + h, x:x + w] = np.clip(a[:h, :w], 0, 255).astype(np.uint8)
    for i, s in enumerate(ALLP): put('p%d' % i, person(s)); put('p%db' % i, person(s, True))
    for i, (b, c) in enumerate(CARS):
        for v, k, z in (('s', '', (SW, SH)), ('f', 'f', (EW, SH)), ('r', 'r', (EW, SH))): put('c%d%s' % (i, k), _car(b, PAINT[c], v, z))
    for b, c, liv in (('van', (232, 232, 228), ((226, 98, 20), (236, 206, 40))), ('rescue', (196, 30, 28), ((236, 206, 40), (240, 240, 236)))):
        for v, k, z in (('s', '', (640, 256)), ('f', 'f', (192, 256)), ('r', 'r', (192, 256))): put(b + k, _car(b, c, v, z, liv))
    flat = lambda c, h, w: np.tile(np.asarray(c, np.float32), (h, w, 1))
    for i, (n, c) in enumerate(SWATCH.items()): put(n, _soft(flat(c, 64, 64), i, 4))
    for n, (w, h) in (('bale', (192, 96)), ('bale_end', (128, 96))):          # straw: short stalks lying in every direction, two strings
        im = Image.new('RGB', (w * 3, h * 3), (150, 120, 62)); D = ImageDraw.Draw(im)
        for k in range(w * h // 5):
            x, y, l, t = r.random() * w * 3, r.random() * h * 3, r.uniform(8, 34), r.normal(0, .35) if n == 'bale' else r.uniform(0, math.pi); c = r.uniform(.62, 1.22); D.line([x, y, x + l * math.cos(t), y + l * math.sin(t)], fill=tuple(int(v * c) for v in (196, 164, 92)), width=2)
        for v in ((.28, .72) if n == 'bale' else ()): D.line([0, v * h * 3, w * 3, v * h * 3], fill=(196, 92, 40), width=4)
        a = np.asarray(im.resize((w, h), Image.BOX)).astype(np.float32); e = np.minimum(np.linspace(0, 1, h), np.linspace(1, 0, h))[:, None, None]; put(n, a * (0.62 + 0.38 * np.clip(e * 9, 0, 1)))
    im = Image.new('RGB', (256, 256), (30, 30, 32)); D = ImageDraw.Draw(im)
    for k in range(5): y = k * 51; D.rectangle([0, y + 4, 256, y + 47], fill=(74, 74, 76)); D.rectangle([0, y + 18, 256, y + 33], fill=(60, 60, 62)); [D.line([x, y + 5, x + 5, y + 17], fill=(28, 28, 30), width=3) for x in range(0, 256, 11)]
    a = np.asarray(im.resize((128, 128), Image.BOX)).astype(np.float32); put('tyres', a * (0.72 + 0.4 * np.sin(np.linspace(0, math.pi, 128)))[None, :, None])
    im = Image.new('RGBA', (512, 512), (46, 46, 48, 0)); D = ImageDraw.Draw(im); D.ellipse([4, 4, 508, 508], fill=(44, 44, 46, 255)); D.ellipse([36, 36, 476, 476], fill=(56, 56, 58, 255)); D.ellipse([132, 132, 380, 380], fill=(12, 12, 13, 255)); put('tyre_top', np.asarray(im.resize((128, 128), Image.BOX)))
    a = _soft(flat((168, 165, 158), 128, 256), 40, 14); a[:, :3] *= .55; a[-10:] *= .82; put('concrete', a)
    for n, c in (('plastic_r', (196, 32, 30)), ('plastic_w', (232, 232, 228))): a = _soft(flat(c, 128, 128), 41, 5); a[:, :3] *= .6; a[:, -3:] *= .6; a[56:60] *= .82; put(n, a)
    a = flat((236, 236, 232), 32, 256); x = (np.arange(256)[None] + np.arange(32)[:, None]) // 32 % 2 == 0; a[x] = (204, 24, 26); put('tape', a)
    im = Image.new('RGBA', (1280, 640), (150, 154, 158, 0)); D = ImageDraw.Draw(im); z = (168, 172, 176, 255); D.rounded_rectangle([14, 14, 1266, 560], 60, outline=z, width=24)
    for x in range(80, 1240, 72): D.line([x, 24, x, 550], fill=(150, 154, 158, 255), width=11)
    for x in (180, 1100): D.line([x, 550, x, 640], fill=z, width=26)
    put('fence', np.asarray(im.resize((320, 160), Image.BOX)))
    a = _soft(flat((240, 128, 26), 128, 128), 43, 4); im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)); D = ImageDraw.Draw(im); D.rectangle([6, 6, 121, 121], outline=(255, 255, 255), width=5); D.text((64, 46), 'POSTO', font=_font(27), fill=(255, 255, 255), anchor='mm'); D.text((64, 86), 'SOS', font=_font(38), fill=(255, 255, 255), anchor='mm'); put('post', np.asarray(im))
    a = np.linspace(1.5, .75, 128)[:, None, None] * flat((40, 50, 58), 128, 192); a[:7] = a[-7:] = 20; a[:, :7] = a[:, -7:] = 20; put('windscreen', a)
    for n, t, c in (('van_t', 'AMBULANZA', (190, 30, 30)), ('rescue_t', 'SOCCORSO', (255, 255, 255))): im = Image.new('RGBA', (512, 64), c + (0,)); ImageDraw.Draw(im).text((256, 32), t, font=_font(66), fill=c + (255,), anchor='mm'); put(n, im)
    put('light', flat((40, 92, 200), 32, 192)); put('flag', _soft(flat((244, 210, 20), 32, 128), 44, 6)); return A


def texture():
    tiles = [(x / W, y / H, (x + w) / W, (y + h) / H) for n, (x, y, w, h) in CELL.items() if n[0] == 'p' and n[1:2].isdigit() or n == 'fence']; return dds.encode(atlas(), alpha_coverage=0.4, tiles=tiles)


# ---------------------------------------------------------------- geometry
UP = np.array([0, 1.0, 0])


def uv(cell, u, v):
    """u to the right, v downwards, 0-1 inside the cell"""
    x, y, w, h = CELL[cell]; m = 1.0 if w > 64 else 12.0; return np.c_[(x + m + np.asarray(u, float) * (w - 2 * m)) / W, (y + m + np.asarray(v, float) * (h - 2 * m)) / H]


class Soup:
    """triangles of one mesh; every triangle turned to the side its normal looks at"""
    def __init__(self): self.P, self.N, self.U, self.I, self.n = [], [], [], [], 0

    def add(self, P, N, U, I):
        P = np.asarray(P, float); N = np.broadcast_to(np.asarray(N, float), P.shape).copy(); I = np.asarray(I).reshape(-1, 3).copy(); fn = np.cross(P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]])
        bad = (fn * N[I].sum(1)).sum(1) < 0; I[bad] = I[bad][:, [0, 2, 1]]; self.P.append(P); self.N.append(N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)); self.U.append(np.asarray(U, float)); self.I.append(I + self.n); self.n += len(P)

    def quad(self, P4, n, cell, u=(0, 1, 1, 0), v=(1, 1, 0, 0), light=None):
        """corners: lower left, lower right, upper right, upper left (light: normal used for the shading only)"""
        P4 = np.asarray(P4, float); I = np.array([[0, 1, 2], [0, 2, 3]]); fn = np.cross(P4[1] - P4[0], P4[2] - P4[0])
        if fn @ np.asarray(n, float) < 0: I = I[:, [0, 2, 1]]
        self.P.append(P4); self.N.append(np.tile(np.asarray(n if light is None else light, float) / np.linalg.norm(n if light is None else light), (4, 1))); self.U.append(uv(cell, u, v)); self.I.append(I + self.n); self.n += 4

    def box(self, B, p, sz, cell, y0=0.0, top=None, end=None):
        """box of size (across, up, along) standing at p; B = rows right, up, forward"""
        r, u, f = B; w, h, l = sz[0] / 2, sz[1], sz[2] / 2; a, b = np.asarray(p, float) + u * y0, u * h
        for n, s, d, c in ((f, r * w, l, end or cell), (-f, r * w, l, end or cell), (r, f * l, w, cell), (-r, f * l, w, cell)): c0 = a + n * d; self.quad([c0 - s, c0 + s, c0 + s + b, c0 - s + b], n, c)
        c0 = a + b; self.quad([c0 - f * l - r * w, c0 + f * l - r * w, c0 + f * l + r * w, c0 - f * l + r * w], u, top or cell)

    def tube(self, a, b, rad, cell, k=5, lid=None):
        a, b = np.asarray(a, float), np.asarray(b, float); ax = (b - a) / np.linalg.norm(b - a); s = np.cross(ax, [1.0, 0, 0] if abs(ax[0]) < .9 else [0, 0, 1.0]); s /= np.linalg.norm(s); t = np.cross(ax, s); an = np.arange(k + 1) * 2 * math.pi / k; d = np.cos(an)[:, None] * s + np.sin(an)[:, None] * t
        j = np.arange(k); self.add(np.r_[a + d * rad, b + d * rad], np.r_[d, d], uv(cell, np.tile(np.arange(k + 1) / k, 2), np.repeat([1, 0], k + 1)), np.c_[j, j + 1, j + k + 2, j, j + k + 2, j + k + 1])
        if lid: self.quad([b - s * rad - t * rad, b + s * rad - t * rad, b + s * rad + t * rad, b - s * rad + t * rad], ax, lid)

    def person(self, p, f, k, h=1.0):
        """cut-out picture standing at p and looking towards f (its back on the other side): 4 triangles"""
        r = np.cross(UP, f); w, t = PW / PH * PM / 2 * h, PM * h; p = np.asarray(p, float) - UP * 0.02 * h
        for s, c in ((1, 'p%d' % k), (-1, 'p%db' % k)): q = r * w * s; p_ = p; p = p + f * .008 * s; self.quad([p - q, p + q, p + q + UP * t, p - q + UP * t], f * s, c, light=f * s * .55 + UP * .75); p = p_

    def car(self, B, p, body, cell):
        """parked car: side pictures up to the belt line, leaning windows and roof, two ends. About 90 triangles"""
        L, hw, ht, belt, top, _, _ = BODY[body]; r, u, f = B; q = np.array(top); x = np.r_[q[:, 0]]; y = q[:, 1]; n = len(x); van = body == 'van'
        nar = np.interp(x, [0, .10, .45, L - .75, L - .15, L], [.90, .96, 1, 1, .93, .78]); wb = hw * nar; yb = np.minimum(y, belt); wt = wb - (0.055 if van else 0.30) * np.clip((y - belt) / (ht - belt), 0, 1) - .012
        at = lambda x_, w_, y_: np.asarray(p, float) + f * (np.asarray(x_) - L / 2)[:, None] + r * np.asarray(w_)[:, None] + u * np.asarray(y_)[:, None]; j = np.arange(n - 1); T = np.c_[j, j + 1, j + n + 1, j, j + n + 1, j + n]
        for s in (1, -1):
            U = lambda y_: uv(cell, x / L, 1 - np.asarray(y_) / ht); out = np.gradient(wb, x)[:, None] * -f + r * s
            self.add(np.r_[at(x, wb * s, 0 * x), at(x, wb * s, yb)], np.r_[out, out + u * .25], np.r_[U(0 * x), U(yb)], T)
            k = np.where(y > belt + .02)[0]; k = np.arange(max(k[0] - 1, 0), min(k[-1] + 2, n)); m = len(k); i = np.arange(m - 1); o = out[k] + u * .45
            self.add(np.r_[at(x[k], wb[k] * s, yb[k]), at(x[k], wt[k] * s, y[k])], np.r_[o, o], np.r_[U(yb)[k], U(y)[k]], np.c_[i, i + 1, i + m + 1, i, i + m + 1, i + m])
        pu = uv(cell, [.5], [1 - min(belt * .965, ht) / ht])[0]
        for i in range(n - 1):
            P = np.r_[at(x[[i, i + 1]], [wt[i], wt[i + 1]], y[[i, i + 1]]), at(x[[i + 1, i]], [-wt[i + 1], -wt[i]], y[[i + 1, i]])]; d = P[1] - P[0]; nn = np.cross(d, -r); nn *= np.sign(nn @ u + 1e-9)
            scr = abs(y[i + 1] - y[i]) > .30 and max(y[i], y[i + 1]) > belt + .2 and not (van and i < 3)
            if scr: vv = [1, 0, 0, 1] if y[i + 1] > y[i] else [0, 1, 1, 0]; self.add(P, nn, uv('windscreen', [0, 0, 1, 1], vv), [0, 1, 2, 0, 2, 3])
            else: self.add(P, nn, np.tile(pu, (4, 1)), [0, 1, 2, 0, 2, 3])
        for i, s, c in ((0, -1, 'r'), (n - 1, 1, 'f')):
            t, lo = y[i], .2; self.add(at(x[[i] * 4], np.array([-1, 1, 1, -1]) * wb[i], [lo, lo, t, t]), f * s + u * .1, uv(cell + c, [0, 1, 1, 0], [1 - lo / ht, 1 - lo / ht, 1 - t / ht, 1 - t / ht]), [0, 1, 2, 0, 2, 3])
        self.quad(at([.1, L - .1, L - .1, .1], np.array([-1, -1, 1, 1]) * hw * .9, [.2] * 4), -u, 'under')
        if cell + '_t' in CELL:          # the words, readable on both sides
            for s in (1, -1): c = at([1.75 if van else 1.95], [hw * s * (1.004 if van else .97)], [2.30 if van else 1.05])[0] + r * s * .02; a = -f * s * (.62 if van else .5); b = u * (.09 if van else .065); self.quad([c - a - b, c + a - b, c + a + b, c - a + b], r * s, cell + '_t')
        if van or body == 'rescue': self.box(B, np.asarray(p, float) + f * ((3.4 if van else 2.3) - L / 2) + u * (ht - .04), (1.2, .13, .26), 'light')

    def arrays(self): return np.concatenate(self.P), np.concatenate(self.N), np.concatenate(self.U), np.concatenate(self.I).reshape(-1).astype(np.int64)


def basis(f, n=UP):
    """rows right, up, forward of something that looks towards f and stands on ground with normal n"""
    n = np.asarray(n, float) / np.linalg.norm(n); f = np.asarray(f, float); f = f - n * (f @ n); f /= np.linalg.norm(f); return np.array([np.cross(n, f), n, f])
