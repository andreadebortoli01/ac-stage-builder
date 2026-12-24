"""pictures of the project page, taken again from the finished tracks with the renderer of tools/cover.py (used by site/build.py --shots).
A camera is [km, up, back, ahead, side]: at that km of the stage (from the start), `up` metres above the road, `back` metres before the point,
looking at the road `ahead` metres after it, `side` road half-widths off the middle (+ right, - left); an open world wants [x, y, z, heading, pitch]."""
import sys, os, json
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import cover

INK, YEL = (21, 24, 27), (255, 210, 30); THINGS = ('plinth', 'line', 'armco', 'facade', 'gutter', 'roof', 'railing', 'rustic', 'jersey', 'sign', 'banner', 'arrow', 'street', 'wall', 'house', 'pole')


def camera(d, c):
    if abs(c[0]) > 60 or abs(c[2]) > 300: return cover.camera(c)
    km, up, back, ahead, side = c; S, X, Z, Y, HW = (d[k] for k in ('S', 'CX', 'CZ', 'H', 'HW')); s0 = S[int(d['I_START'])] + km * 1000
    i, q, j = (min(int(np.searchsorted(S, s)), len(S) - 2) for s in (s0, s0 - back, s0 + ahead)); q = max(q, 1); t = np.array([X[q + 1] - X[q - 1], Z[q + 1] - Z[q - 1]]); t /= np.hypot(*t); o = side * HW[q]
    e = np.array([X[q] + t[1] * o, max(Y[q], Y[i]) + up, Z[q] - t[0] * o]); f = np.array([X[j], Y[j] + (1.2 if up < 10 else 4 + up * 0.35), Z[j]]) - e; f /= np.linalg.norm(f); f[1] = np.clip(f[1], -0.4, 0.16)
    return e, f / np.linalg.norm(f)


def drawing(sc, sid, d, cam, size, fov=58.0):
    """what the program starts from, seen by the same camera: contour lines of the relief, roads, plans of the houses. Trees and walls are left out"""
    ss = 2; W, H = size[0] * ss, size[1] * ss; eye, f = cam; r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f); g = 1 / np.tan(np.radians(fov) / 2); g2 = g * W / H
    V = sc.V; sc.V = [v for v in V if v[4] in (1, 4, 5, 6) and not v[2]['at'] and not v[2]['name'].startswith(THINGS)]; fb = sc.c.framebuffer([sc.c.texture((W, H), 2, dtype='f4')], sc.c.depth_renderbuffer((W, H)))
    sc._use(cam, (W, H)); fb.use(); fb.clear(0.0, 1e6, 0, 0); sc._draw(True); sc.V = V
    D = np.frombuffer(fb.read(components=2, dtype='f4'), 'f4').reshape(H, W, 2)[::-1, :, 1].copy(); [b.release() for b in (*fb.color_attachments, fb.depth_attachment, fb)]
    px, py = (np.arange(W) + .5) / W * 2 - 1, 1 - (np.arange(H) + .5) / H * 2; ray = f + px[None, :, None] / g * r + py[:, None, None] / g2 * u; Y = eye[1] + ray[..., 1] / np.linalg.norm(ray, axis=-1) * D; land = D < 1e5
    A = np.zeros((H, W), np.float32); gy, gx = np.gradient(Y); G = np.hypot(gx, gy) + 1e-6
    for step, w, lo, hi, a in ((10, 1.5, 0, 2500, .34), (50, 2.4, 0, 9000, .62), (200, 2.2, 6000, 60000, .5)):          # an isoline is as wide on the picture wherever it is
        m = np.abs((Y / step + .5) % 1 - .5) * step / G; fade = np.clip(step / G / 9 - .35, 0, 1); A = np.maximum(A, np.clip(w - m, 0, 1) * a * fade * ((D >= lo) & (D < hi)))
    A[~land] = 0; edge = land & (np.abs(np.roll(D, 2, 0) - D) > .12 * D + 5); A[edge] = np.maximum(A[edge], .55)
    im = np.array(INK, np.float32) + (np.array([255, 255, 255], np.float32) - INK) * A[..., None]; im = Image.fromarray(im.astype(np.uint8)); dr = ImageDraw.Draw(im)
    qa = json.load(open(os.path.join(cover.ROOT, 'build', 'tracks', sid + '_qa.json'))); P = cover.solids(sc.k)[0]; kd = cover.cKDTree(P[:, [0, 2]]); hgt = lambda q: P[kd.query(q)[1], 1] + .3

    def put(q, y):          # -> pixels and distance, None behind the camera
        v = np.c_[q[:, 0], y, q[:, 1]] - eye; z = v @ f; ok = z > 1; z = np.maximum(z, 1); x, y_ = (v @ r / z * g + 1) / 2 * W, (1 - v @ u / z * g2) / 2 * H; dist = np.linalg.norm(v, axis=1)
        i, j = np.clip(x.astype(int), 0, W - 1), np.clip(y_.astype(int), 0, H - 1); return np.c_[x, y_], ok & (D[j, i] > dist * .97 - 3) & (np.abs(x - W / 2) < W) & (np.abs(y_ - H / 2) < H), dist

    def road(q, y, half, col, least):
        t = np.gradient(q, axis=0); t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]; n = np.c_[t[:, 1], -t[:, 0]] * half; a, k1, di = put(q + n, y); b, k2, _ = put(q - n, y); c, k3, _ = put(q, y)
        for i in range(len(q) - 1):
            if (k1[i] or k2[i] or k3[i]) and (k1[i + 1] or k2[i + 1] or k3[i + 1]) and di[i] < 4500:
                dr.polygon([tuple(p) for p in (a[i], a[i + 1], b[i + 1], b[i])], fill=col); dr.line([tuple(c[i]), tuple(c[i + 1])], fill=col, width=least)
    fine = lambda q: np.c_[tuple(np.interp(np.arange(0, L[-1], 4), L, q[:, k]) for k in (0, 1))] if (L := np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))])[-1] > 8 else q
    for b in qa['buildings']:
        q = np.array(b['outline']); p, ok, di = put(q, (M := np.c_[q - q.mean(0), np.ones(len(q))]) @ np.linalg.lstsq(M, hgt(q), rcond=1e-3)[0])          # its plan lies on the slope
        if ok.mean() > .4 and di.min() < 3500: dr.polygon([tuple(v) for v in p], fill=(205, 211, 214), outline=INK)
    for s in qa['side_roads']:
        q = np.array(s['q'])
        if len(q) > 1: q = fine(q); road(q, hgt(q), s['wdt'] / 2, (255, 255, 255), 2)
    q = np.c_[d['CX'], d['CZ']]; road(q, d['H'] + .3, d['HW'].mean(), YEL, 6)
    return im.resize(size, Image.LANCZOS)


def take(sid, jobs):
    """jobs: [(camera, size, 'photo' or 'data'), ...] -> pictures, in the same order"""
    base = os.path.join(cover.ROOT, 'build', 'tracks', sid); d = dict(np.load(base + '_centerline.npz')); sc = cover.Scene(sid); seed = (sum(map(ord, sid)) % 97) / 97.0
    for c, size, kind in jobs: cam = camera(d, c); yield drawing(sc, sid, d, cam, size) if kind == 'data' else sc.shot(cam, cover.sun_for(cam[1]), size, seed=seed)
    sc.c.release()
