"""Rebuilds assets/tree_atlas.webp + .json: photographs of the CC0 3D-scanned trees of polyhaven.com (one sprite per tree).
Only needed to change the trees - the atlas is part of the repository. Needs a GPU and `pip install moderngl`; downloads
about 1 GB.      usage: python tools/make_tree_atlas.py <download folder>"""
import os, sys, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests
from PIL import Image, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import APP
UA = {'User-Agent': 'ac-track-builder/1.0'}
KIND = {   # model -> kind used by build_trees()
    'fir_tree_01': 'conifer', 'fir_sapling_medium': 'conifer', 'pine_sapling_medium': 'pine',
    'tree_small_02': 'broad', 'island_tree_01': 'broad', 'island_tree_02': 'broad', 'island_tree_03': 'broad', 'jacaranda_tree': 'broad',
    'searsia_burchellii': 'bush', 'searsia_lucida': 'bush', 'shrub_02': 'bush'}
W, H, CELL = 4096, 4096, 980


def download(k, root):
    d = os.path.join(root, k); j = requests.get('https://api.polyhaven.com/files/' + k, headers=UA, timeout=60).json()
    g = j['gltf']['1k']['gltf']; jobs = [(g['url'], os.path.join(d, k + '.gltf'))]
    for n, v in g['include'].items():
        if '..' in n or os.path.isabs(n): raise ValueError(n)
        jobs.append((v['url'], os.path.join(d, n)))
    for name, v in j.items():                  # the opacity of the leaves is not in the glTF
        if 'alpha' in name.lower():
            u = v['1k'].get('png') or v['1k'].get('jpg'); jobs.append((u['url'], os.path.join(d, 'alpha', os.path.basename(u['url']))))
    for u, p in jobs:
        if os.path.exists(p): continue
        os.makedirs(os.path.dirname(p), exist_ok=True); r = requests.get(u, headers=UA, timeout=900); r.raise_for_status()
        with open(p + '.part', 'wb') as f: f.write(r.content)
        os.replace(p + '.part', p)
    return d


def load(d, k):
    """[(node name, [(pos, nrm, uv, idx, diffuse path, alpha path)])]"""
    j = json.load(open(os.path.join(d, k + '.gltf'))); B = [np.memmap(os.path.join(d, b['uri']), np.uint8, 'r') for b in j['buffers']]
    T = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}; N = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}

    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; o = v.get('byteOffset', 0) + a.get('byteOffset', 0); t = T[a['componentType']]; n = N[a['type']]
        return np.frombuffer(B[v['buffer']][o:o + a['count'] * n * np.dtype(t).itemsize].tobytes(), t).reshape(a['count'], n)
    alph = [os.path.join(d, 'alpha', f) for f in sorted(os.listdir(os.path.join(d, 'alpha')))] if os.path.isdir(os.path.join(d, 'alpha')) else []
    out = []
    for nd in j['nodes']:
        if 'mesh' not in nd: continue
        parts = []
        for p in j['meshes'][nd['mesh']]['primitives']:
            m = j['materials'][p['material']]; a = p['attributes']; bt = m['pbrMetallicRoughness']['baseColorTexture']
            key = next((q for q in ['TEXCOORD_%d' % bt.get('texCoord', 0)] + sorted(a) if q in a and q.startswith('TEXCOORD')), None)
            uv = acc(a[key]).astype('f4') if key else np.zeros((j['accessors'][a['POSITION']]['count'], 2), 'f4')
            tt = bt.get('extensions', {}).get('KHR_texture_transform')
            if tt: uv = uv * tt.get('scale', [1, 1]) + tt.get('offset', [0, 0])
            dif = j['images'][j['textures'][bt['index']]['source']]['uri']; al = None
            if m.get('alphaMode') in ('BLEND', 'MASK') and alph:
                stem = os.path.basename(dif).split('_diff')[0]
                al = next((f for f in alph if os.path.basename(f).startswith(stem + '_alpha')), alph[0] if len(alph) == 1 else None)
                if al is None: print('  no opacity map for', m['name'], [os.path.basename(f) for f in alph])
            sc = np.array(nd.get('scale', [1, 1, 1]), 'f4')
            parts.append((acc(a['POSITION']) * sc, acc(a['NORMAL']), uv.astype('f4'), acc(p['indices']).ravel().astype('u4'), os.path.join(d, dif), al))
        out.append((nd['name'], parts))
    return out


def renderer():
    import moderngl
    c = moderngl.create_standalone_context(); c.enable(moderngl.DEPTH_TEST)
    pr = c.program(vertex_shader='''#version 330
uniform vec4 box; uniform float yaw; uniform float rad; in vec3 p; in vec3 n; in vec2 t; out vec3 N; out vec2 T; out vec3 P;
vec3 r(vec3 v){return vec3(v.x*cos(yaw)+v.z*sin(yaw),v.y,-v.x*sin(yaw)+v.z*cos(yaw));}
void main(){vec3 q=r(p);N=r(n);T=t;P=q;gl_Position=vec4((q.x-box.x)/box.z,(q.y-box.y)/box.w,-q.z/(rad*1.5),1);}''', fragment_shader='''#version 330
uniform sampler2D s; uniform sampler2D al; uniform float cut; uniform float rad; uniform vec4 box; in vec3 N; in vec2 T; in vec3 P; out vec4 o;
void main(){ if(cut>0. && texture(al,T).r<cut) discard; vec3 n=normalize(N); if(n.z<0.) n=-n;
 float h=clamp((P.y-box.y)/box.w*.5+.5,0.,1.), out_=clamp(length(vec2(P.x-box.x,P.z))/rad,0.,1.);
 float occ=mix(.42,1.,smoothstep(0.,.85,max(out_,h*.75)))*mix(.7,1.,smoothstep(-.8,.7,P.z/rad));
 float l=.62+.30*max(n.y,0.)+.34*max(dot(n,normalize(vec3(.4,.6,.7))),0.);
 o=vec4(pow(texture(s,T).rgb,vec3(.92))*l*occ,1.);}''')
    tx = {}

    def tex(p, mode):
        if p not in tx:
            im = Image.open(p).convert('RGB'); tx[p] = c.texture(im.size, 3, im.tobytes(), alignment=1); tx[p].build_mipmaps(); tx[p].anisotropy = 8.0
            tx[p].filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        return tx[p]
    SS = 3

    def shot(parts, yaw):
        A = np.concatenate([q[0] for q in parts]); y0, y1 = A[:, 1].min(), A[:, 1].max(); R = np.array([[np.cos(yaw), np.sin(yaw)]])
        x = A[:, 0] * R[0, 0] + A[:, 2] * R[0, 1]; cx, hw = (x.min() + x.max()) / 2, (x.max() - x.min()) / 2 * 1.02
        y0 = max(y0, -0.05 * (y1 - y0)); hh = (y1 - y0) / 2 * 1.01; h = CELL; w = max(16, int(round(CELL * hw / hh))); s_ = min(1.0, 1250 / w); w, h = int(w * s_), int(h * s_)
        f = c.framebuffer([c.texture((w * SS, h * SS), 4)], c.depth_renderbuffer((w * SS, h * SS))); f.use(); f.clear(0, 0, 0, 0)
        pr['box'].value = (cx, (y0 + y1) / 2, hw, hh); pr['yaw'].value = yaw; pr['rad'].value = float(np.hypot(A[:, 0], A[:, 2]).max()); pr['s'].value = 0; pr['al'].value = 1
        for p, n, t, i, dif, al in parts:
            tex(dif, 0).use(0); pr['cut'].value = 0.0
            if al: tex(al, 0).use(1); pr['cut'].value = 0.35
            vb = c.buffer(np.hstack([p, n, t]).astype('f4').tobytes()); ib = c.buffer(i.tobytes()); va = c.vertex_array(pr, [(vb, '3f 3f 2f', 'p', 'n', 't')], ib)
            va.render(); va.release(); vb.release(); ib.release()
        a = np.frombuffer(f.read(components=4), np.uint8).reshape(h * SS, w * SS, 4)[::-1].astype(np.float32); f.release()
        a = a.reshape(h, SS, w, SS, 4).sum((1, 3)); n_ = a[..., 3:] / 255
        return np.dstack([a[..., :3] / np.maximum(n_, 1), np.clip(n_ / SS ** 2 * 255, 0, 255)]).astype(np.uint8)
    return shot


def main(root):
    with ThreadPoolExecutor(3) as ex: dirs = dict(zip(KIND, ex.map(lambda k: download(k, root), KIND)))
    shot = renderer(); S = []
    for k, kind in KIND.items():
        nodes = load(dirs[k], k); print(k, [n for n, _ in nodes], flush=True)
        for n, parts in nodes[:4]:
            for yaw in ((0.0, 1.9) if len(nodes) < 3 and kind != 'bush' else (0.0,)):
                S.append(dict(kind=kind, src=n, img=shot(parts, yaw), hm=float(max(q[0][:, 1].max() for q in parts))))
        del nodes
    d = os.path.join(root, 'sprites'); os.makedirs(d, exist_ok=True)
    for i, s in enumerate(S): Image.fromarray(s['img']).save(os.path.join(d, '%02d_%s_%s.png' % (i, s['kind'], s['src'])))
    pack(d)


# sprite number -> (cut of the bare trunk as a fraction of the height, mean brightness of the foliage)
CHOICE = {0: (0.10, 74), 1: (0.10, 74), 3: (0, 70), 4: (0, 70), 5: (0, 74), 6: (0, 72), 7: (0, 76), 8: (0, 72),
          9: (0.30, 92), 10: (0.24, 90), 11: (0.13, 96), 12: (0.15, 92), 13: (0.20, 98), 14: (0.20, 92), 17: (0.12, 86), 18: (0.10, 90),
          19: (0, 88), 20: (0, 88), 22: (0, 96), 23: (0, 96), 24: (0, 94), 25: (0, 96)}


def needles(v, tone, much=1.0):
    """the scanned conifers have grey-brown needles: the same light and shade in the green of a living tree, the bark stays as it is (v: RGB 0-1)"""
    l = v @ np.array([0.3, 0.59, 0.11], np.float32); w = np.clip((l - 0.10) / 0.10, 0, 1) * np.clip((1.13 - v[..., 0] / np.maximum(v[..., 1], 0.02)) / 0.09, 0, 1) * much
    return v * (1 - w[..., None]) + np.clip(l[..., None] * np.array(tone, np.float32), 0, 1) * w[..., None]


def finish(im, kind, src, cut, lum):
    """trunk in the middle (the sprite is used on crossed planes), denser crown for broadleaved trees, even brightness"""
    im = im.crop((0, 0, im.width, int(im.height * (1 - cut)))); a = np.asarray(im)[..., 3]
    xs = np.where(a[int(im.height * 0.95):] > 128)[1]; cx = int(np.median(xs)) if len(xs) else im.width // 2
    hw = min(max(cx, im.width - cx), int(im.width * 0.62)); o = Image.new('RGBA', (2 * hw, im.height)); o.paste(im, (hw - cx, 0))
    if kind == 'broad':
        m = o.transpose(Image.FLIP_LEFT_RIGHT); b = np.asarray(m).copy(); yy = np.arange(b.shape[0])[:, None] / b.shape[0]; xx = np.arange(b.shape[1])[None, :] / b.shape[1]
        edge = 0.56 + 0.05 * np.sin(xx * 23) + 0.035 * np.sin(xx * 61 + 1) + 0.03 * np.sin(xx * 140 + 2) + 0.025 * np.random.default_rng(1).normal(size=b.shape[:2])
        b[yy > edge - 0.55 * np.maximum(np.abs(xx - 0.5) - 0.3, 0), 3] = 0; b[..., :3] = b[..., :3] * 0.72
        o = Image.alpha_composite(Image.fromarray(b), o)
    v = np.asarray(o).astype(np.float32); f = v[..., 3] > 200; f[int(im.height * 0.7):] = False
    tint = {'island': (0.80, 1.0, 1.0), 'tree_s': (1.05, 1.0, 0.72), 'jacara': (0.90, 1.0, 0.95)}.get(src[:6], (1, 1, 1))     # greens of a European wood
    leaf = np.clip((v[..., 1] / np.maximum((v[..., 0] + v[..., 2]) / 2, 1) - 1.05) / 0.2, 0, 1)[..., None]                       # not on the bark
    v[..., :3] *= 1 + (np.array(tint, np.float32) - 1) * leaf
    v[..., :3] = np.clip(v[..., :3] * (lum / max(v[..., :3][f].mean(), 1)), 0, 255)
    if kind == 'pine': v[..., :3] = needles(v[..., :3] / 255, (0.90, 1.10, 0.66)) * 255
    if kind == 'conifer': v[..., :3] = needles(v[..., :3] / 255, (0.88, 1.10, 0.62), 0.45) * 255
    return Image.fromarray(v.astype(np.uint8))


# broadleaved trees of an Italian wood. The scanned models with an open licence are tropical (wide, flat crowns), so only their
# leaves are used: hundreds of cut-outs of the real foliage put together on the shape of our trees.
# name: (width / height, height of the lowest leaves, height of the widest point, squareness of the crown, clumps, clump size,
#        leaf colour, colour variation, trunk width, bark colour)
SPECIES = {
    'castagno_a': (0.74, 0.13, 0.50, 2.3, 150, 0.150, (82, 96, 45), 0.10, 0.036, (92, 82, 70)), 'castagno_b': (0.84, 0.16, 0.46, 2.4, 170, 0.140, (88, 100, 48), 0.10, 0.040, (92, 82, 70)),
    'quercia_a': (0.92, 0.20, 0.52, 2.2, 160, 0.135, (74, 86, 44), 0.12, 0.042, (84, 76, 66)), 'quercia_b': (0.80, 0.18, 0.55, 2.1, 140, 0.145, (78, 88, 42), 0.12, 0.038, (84, 76, 66)),
    'faggio_a': (0.62, 0.14, 0.48, 2.1, 150, 0.130, (66, 86, 40), 0.08, 0.030, (120, 118, 110)), 'faggio_b': (0.56, 0.22, 0.52, 2.0, 130, 0.130, (70, 90, 42), 0.08, 0.028, (120, 118, 110)),
    'frassino': (0.58, 0.24, 0.56, 1.9, 105, 0.125, (86, 104, 52), 0.10, 0.026, (110, 106, 96)), 'betulla': (0.44, 0.20, 0.50, 1.8, 95, 0.110, (102, 114, 58), 0.10, 0.018, (196, 194, 186))}


def _leaves(src):
    """square cut-outs of dense foliage (no branches): [float rgb + alpha]"""
    out = []; rg = np.random.default_rng(5); n = 230
    for im in src:
        a = np.asarray(im).astype(np.float32)
        if a.shape[0] < n * 2: continue
        for _ in range(700):
            y, x = rg.integers(0, int(a.shape[0] * 0.62) - n), rg.integers(0, a.shape[1] - n); q = a[y:y + n, x:x + n]; m = q[..., 3] > 128
            if m.mean() < 0.72: continue
            green = q[..., 1] > 1.10 * np.maximum(q[..., 0] * 0.97, q[..., 2])
            if (green & m).sum() < 0.86 * m.sum(): continue
            q = q.copy(); q[~green, 3] = 0; out.append(q)
            if len(out) % 26 == 0: break
    return out


def _crown_at(sp, t):
    """half width of the crown (1 = the widest) at the height t (0 lowest leaves, 1 top)"""
    w = sp[2]; u = np.where(t < w, (w - t) / w, (t - w) / (1 - w)); return np.maximum(1 - np.abs(u) ** sp[3], 0) ** (1 / 1.9)


def crown(name, leaves, seed, h=960, top=False):
    """one tree (or, top=True, its crown seen from above)"""
    sp = SPECIES[name]; rg = np.random.default_rng(seed); w = h if top else int(h * sp[0]); RGB = np.zeros((h, w, 3), np.float32); A = np.zeros((h, w), np.float32); yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    col = np.array(sp[6], np.float32); cb = h * (1 - sp[1])                       # y of the lowest leaves

    def put(img, al, x0, y0):
        ih, iw = al.shape; a0, b0 = max(0, -y0), max(0, -x0); a1, b1 = min(ih, h - y0), min(iw, w - x0)
        if a1 <= a0 or b1 <= b0: return
        S = (slice(y0 + a0, y0 + a1), slice(x0 + b0, x0 + b1)); q = al[a0:a1, b0:b1]; RGB[S] = RGB[S] * (1 - q[..., None]) + img[a0:a1, b0:b1] * q[..., None]; A[S] = np.maximum(A[S], q)
    if not top:                    # trunk and main branches
        def limb(x0, y0, x1, y1, r0, r1, dark):
            t = np.clip(((xx - x0) * (x1 - x0) + (yy - y0) * (y1 - y0)) / ((x1 - x0) ** 2 + (y1 - y0) ** 2), 0, 1); bend = np.sin(t * 5 + x0) * r0 * 0.35
            d = np.hypot(xx - (x0 + (x1 - x0) * t) - bend, yy - (y0 + (y1 - y0) * t)); r = r0 + (r1 - r0) * t; m = np.clip(r - d + 0.5, 0, 1); side = (xx - x0 - (x1 - x0) * t - bend) / np.maximum(r, 1)
            grain = 1 + 0.16 * np.sin(xx * 0.9 + 3 * np.sin(yy * 0.05)) + 0.10 * rg.normal(size=(h, w)); c = np.array(sp[9], np.float32) * (dark * (0.80 - 0.22 * np.abs(side)) * grain)[..., None]
            if name == 'betulla': c = np.where((np.sin(yy * 0.21 + 2 * np.sin(xx * 0.3)) > 0.86)[..., None], c * 0.3, c)
            RGB[:] = RGB * (1 - m[..., None]) + c * m[..., None]; A[:] = np.maximum(A, m)
        r = sp[8] * h; limb(w / 2, h + 4, w / 2 + rg.uniform(-0.03, 0.03) * w, h * 0.42, r / 2 * 1.35, r * 0.22, 1.0)
        for _ in range(9):
            y = rg.uniform(h * 0.42, cb + 0.02 * h); s_ = rg.choice([-1, 1]); limb(w / 2, y, w / 2 + s_ * rg.uniform(0.15, 0.36) * w, y - rg.uniform(0.10, 0.26) * h, r * 0.26, r * 0.07, 0.8)
    # clumps from the back to the front; within the same layer the higher ones in front (they catch the light)
    n = sp[4]; C = []
    while len(C) < n:
        x, y, z = rg.uniform(-1, 1, 3)
        if top:
            if x * x + y * y < 0.90: C.append((x * 0.80 * w / 2 + w / 2, y * 0.80 * h / 2 + h / 2, np.sqrt(max(0.92 - x * x - y * y, 0)) + 0.15 * z, 1.0))
            continue
        t = (y + 1) / 2; k = float(_crown_at(sp, np.array(t)))
        if x * x + z * z > k * k or (x * x + z * z < (0.45 * k) ** 2 and rg.random() < 0.6): continue
        C.append((w / 2 + x * w / 2 * (1 - sp[5] * 0.8), cb - t * (cb - sp[5] * h * 0.42) - sp[5] * h * 0.16, z, t))
    C.sort(key=lambda c: c[2] + (0 if top else 0.25 * (1 - c[3]))); zz = np.array([c[2] for c in C]); lo, hi = zz.min(), zz.max()
    for x, y, z, t in C:
        q = leaves[rg.integers(len(leaves))]
        if rg.random() < 0.5: q = q[:, ::-1]
        if top: q = np.rot90(q, rg.integers(4))
        d = int(sp[5] * h * rg.uniform(0.85, 1.35)); im = Image.fromarray(np.clip(q, 0, 255).astype(np.uint8)).resize((int(d * 1.08), d), Image.LANCZOS); q = np.asarray(im).astype(np.float32); ih, iw = q.shape[:2]
        v, u = np.mgrid[-1:1:ih * 1j, -1:1:iw * 1j]; an = np.arctan2(v, u); ph = rg.uniform(0, 6.28, 3)
        rim = 0.80 + 0.10 * np.sin(3 * an + ph[0]) + 0.08 * np.sin(5 * an + ph[1]) + 0.06 * np.sin(9 * an + ph[2]); rr = np.hypot(u, v); spr = np.asarray(Image.fromarray(rg.normal(size=(ih // 7 + 2, iw // 7 + 2)).astype(np.float32)).resize((iw, ih), Image.BICUBIC)); al = q[..., 3] / 255 * np.clip((rim - rr + 0.13 * spr) * ih / 5, 0, 1)      # ragged by whole sprigs
        lum = q[..., :3] @ np.array([0.3, 0.59, 0.11], np.float32); f = q[..., 3] > 128; lum = lum / max(lum[f].mean() if f.any() else 1, 1)
        f_ = (z - lo) / (hi - lo + 1e-6); depth = 0.52 + 0.48 * f_; light = (1.0 - 0.46 * v - 0.16 * rr ** 2) * (0.78 + 0.30 * t) if not top else 1.02 - 0.42 * rr ** 2
        tone = col * (1 + rg.normal(0, sp[7]) * np.array([0.55, 0.10, -0.35])) * rg.uniform(0.90, 1.12); base = q[..., :3] / np.maximum(lum[..., None] * max(q[f][:, :3].mean() if f.any() else 1, 1), 1) * col.mean()
        put(np.clip((0.88 * tone + 0.12 * base) * (lum ** 1.15 * depth * light * 1.22)[..., None], 0, 255), al.astype(np.float32), int(x - iw / 2), int(y - ih / 2))
    return Image.fromarray(np.dstack([np.clip(RGB, 0, 255), A * 255]).astype(np.uint8))


def pack(d):
    """atlas from the chosen sprites"""
    S = []
    for f in sorted(os.listdir(d)):
        n, kind, src = f[:-4].split('_', 2)
        if int(n) in CHOICE: S.append((kind, src, finish(Image.open(os.path.join(d, f)).convert('RGBA'), kind, src, *CHOICE[int(n)])))
    compose(S)


def compose(S):
    """[(kind, name, picture)]: the scanned broadleaved trees give way to the crowns made with their leaves, then everything on one
    sheet at the largest scale at which it fits"""
    L = _leaves([i for k, _, i in S if k == 'broad']); S = [s for s in S if s[0] != 'broad']; print(len(L), 'pieces of foliage')
    jobs = [('broad', n, i, False) for i, n in enumerate(SPECIES)] + [('top', n, 50 + i, True) for i, n in enumerate(('castagno_a', 'faggio_a'))]
    with ThreadPoolExecutor(5) as ex: S += [(k, n, im) for (k, n, _, _), im in zip(jobs, ex.map(lambda j: crown(j[1], L, j[2], 620 if j[3] else 960, j[3]), jobs))]
    for scale in np.arange(1.0, 0.3, -0.02):
        x = y = rh = 0; pos = []
        sz = [(int(i.width * k), int(i.height * k)) for kd, _, i in S for k in [scale * (0.42 if kd == 'bush' else 1.0)]]
        for q in sorted(range(len(S)), key=lambda q: -sz[q][1]):
            w, h = sz[q]
            if x + w + 16 > W: x = 0; y += rh + 16; rh = 0
            pos.append((q, x + 8, y + 8, w, h)); x += w + 16; rh = max(rh, h)
        if y + rh + 16 <= H: break
    A = Image.new('RGBA', (W, H)); out = []
    for q, x, y, w, h in pos:
        kind, src, im = S[q]; A.paste(im.resize((w, h), Image.LANCZOS), (x, y))
        out.append(dict(kind=kind, src=src, asp=round(w / h, 4), uv=[x / W, y / H, (x + w) / W, (y + h) / H]))
    # leaf colour under the transparent pixels: no dark halo in the mipmaps
    s = A.convert('RGBa').resize((W // 8, H // 8), Image.BOX).filter(ImageFilter.GaussianBlur(3)); s = np.asarray(s).astype(np.float32)
    bg = Image.fromarray(np.clip(s[..., :3] * 255 / np.maximum(s[..., 3:], 1), 0, 255).astype(np.uint8)).resize((W, H), Image.BILINEAR)
    al = A.getchannel('A'); bg.paste(A.convert('RGB'), mask=al.point(lambda v: 255 if v > 60 else 0)); bg.putalpha(al)
    o = os.path.join(APP, 'assets'); os.makedirs(o, exist_ok=True); bg.save(os.path.join(o, 'tree_atlas.webp'), quality=88, method=4, exact=True, alpha_quality=100)
    with open(os.path.join(o, 'tree_atlas.json'), 'w') as f: json.dump(out, f, indent=1)
    print(len(out), 'sprites, scale %.2f' % scale)


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--sprites': pack(sys.argv[2])          # sprites already made
    else: main(sys.argv[1])
