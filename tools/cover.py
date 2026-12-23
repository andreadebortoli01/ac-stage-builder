"""Cover picture of a stage: a real shot of the finished 3D model (sun, shadows, sky, haze) with name, numbers, outline and profile.
usage: python tools/cover.py <id> [--shots N]     (N > 0: also N plain pictures, build/tracks/<id>_photo_<k>.jpg)

The camera is chosen by itself: many positions along the course are drawn small, the one with road, mountains, houses and some sky
wins. Needs OpenGL 3.3 (moderngl); without it the stage keeps the drawn preview made by the builder."""
import sys, os, io, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from paths import WORK as ROOT
import kn5

W, H = 1022, 575
HAZE = (0.70, 0.79, 0.90)
VS = '''#version 330
uniform mat4 M; uniform mat4 L0; uniform mat4 L1; uniform vec3 eye; in vec3 p; in vec3 n; in vec2 t; out vec3 N; out vec2 T; out vec3 P; out vec4 S0; out vec4 S1;
void main(){ gl_Position = M * vec4(p, 1); N = n; T = t; P = p - eye; S0 = L0 * vec4(p, 1); S1 = L1 * vec4(p, 1); }'''
FS = '''#version 330
uniform sampler2D s; uniform sampler2DShadow d0; uniform sampler2DShadow d1; uniform float at, amb, dif, spec, tree; uniform vec3 sun, haze; uniform vec2 id;
in vec3 N; in vec2 T; in vec3 P; in vec4 S0; in vec4 S1; out vec4 o;
float sh(sampler2DShadow m, vec4 q, float b){ vec3 c = q.xyz * .5 + .5; if(any(lessThan(c.xy, vec2(.002))) || any(greaterThan(c.xy, vec2(.998))) || c.z > 1.) return -1.;
  float r = 0., e = 1.3 / float(textureSize(m, 0).x); for(int i = -1; i < 2; i++) for(int j = -1; j < 2; j++) r += texture(m, vec3(c.xy + vec2(i, j) * e, c.z - b)); return r / 9.; }
void main(){
  vec4 x = texture(s, T); if(x.a < at) discard; float D = length(P); gl_FragDepth = log2(D + 1.) / 17.;
  if(id.x > 0.){ o = vec4(id.x, D, 0, 1); return; }
  vec3 V = -P / D, n = normalize(N); if(dot(n, V) < 0. && tree < .5) n = -n; float l = dot(n, sun); l = tree > .5 ? .45 + .35 * l : max(l, 0.);
  float k = sh(d0, S0, .0006); if(k < 0.) k = sh(d1, S1, .0016); if(k < 0.) k = 1.; if(tree > .5) k = mix(.35, 1., k);
  vec3 c = pow(x.rgb, vec3(2.2)), sky = mix(vec3(.30, .27, .22), vec3(.42, .55, .78), n.y * .5 + .5);
  vec3 q = c * (sky * amb * 2.1 + vec3(1.32, 1.16, .92) * dif * 4.2 * l * k);
  if(spec > 0.){ vec3 h = normalize(sun + V); q += vec3(1., .92, .8) * spec * .5 * k * pow(max(dot(n, h), 0.), 24.); }
  if(tree > .5) q += c * vec3(1., .95, .45) * .55 * k * pow(max(dot(-V, sun), 0.), 3.);
  float f = 1. - exp(-D / 21000. - max(D - 400., 0.) / 60000.); float g = pow(max(dot(-V, sun), 0.), 6.);
  o = vec4(mix(q, pow(haze, vec3(2.2)) * 1.05 + vec3(.30, .22, .10) * g, f), 1); }'''
SKY_V = '#version 330\nin vec2 p; out vec2 q; void main(){ q = p; gl_Position = vec4(p, 0, 1); }'
SKY_F = '''#version 330
uniform mat3 R; uniform vec2 f; uniform vec3 sun, haze; uniform float seed; in vec2 q; out vec4 o;
float h(vec2 p){ uvec2 q = uvec2(ivec2(p) + 65536); uint n = q.x * 374761393u + q.y * 668265263u + uint(seed * 9973.); n = (n ^ (n >> 13)) * 1274126177u; return float((n ^ (n >> 16)) & 65535u) / 65535.; }
float v(vec2 p){ vec2 i = floor(p), u = fract(p); u = u * u * (3. - 2. * u); return mix(mix(h(i), h(i + vec2(1, 0)), u.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), u.x), u.y); }
float fbm(vec2 p){ float a = 0., w = .5; for(int i = 0; i < 6; i++){ a += w * v(p); p = mat2(1.6, 1.2, -1.2, 1.6) * p; w *= .5; } return a; }
void main(){ vec3 d = normalize(R * vec3(q * f, -1)); float y = max(d.y, 0.), g = max(dot(d, sun), 0.);
  vec3 c = mix(pow(haze, vec3(2.2)) * 1.12, vec3(.075, .20, .52), 1. - exp(-y * 4.2)); c += vec3(1., .75, .42) * (.22 * pow(g, 6.) + .5 * pow(g, 90.));
  if(d.y > .015){ vec2 p = d.xz / (d.y + .10) * 1.15; float n = fbm(p + 3.), m = fbm(p * 1.02 + sun.xz * .12 + 3.); float a = smoothstep(.50, .74, n) * smoothstep(.015, .16, d.y);
    vec3 k = mix(vec3(.55, .60, .70), vec3(1.12, 1.06, .98), clamp(.62 + (n - m) * 5., 0., 1.)); c = mix(c, k, a * .82); }
  o = vec4(c, 1); }'''


def klass(name):
    if name in ('road_plain', 'road_apex', 'road_centre', 'road_edge', 'line'): return 1
    if name.startswith(('tree', 'vine', 'conifer')): return 2
    if name.startswith(('facade', 'rustic', 'roof', 'plinth')): return 3
    if name.startswith('far'): return 4
    if name.startswith('road'): return 6
    return 5


class Scene:
    def __init__(self, sid):
        import moderngl
        self.gl = moderngl; self.c = c = moderngl.create_standalone_context(); c.enable(moderngl.DEPTH_TEST)
        k = kn5.read(os.path.join(ROOT, 'build', 'tracks', sid, sid + '.kn5'), with_tex=True, with_geo=True); self.k = k; tex = dict(k['tex'])
        self.pr = c.program(vertex_shader=VS, fragment_shader=FS)
        self.dp = c.program(vertex_shader='#version 330\nuniform mat4 M; in vec3 p; in vec2 t; out vec2 T; void main(){ gl_Position = M * vec4(p, 1); T = t; }',
                            fragment_shader='#version 330\nuniform sampler2D s; uniform float at; in vec2 T; void main(){ if(at > 0. && texture(s, T).a < at) discard; }')
        self.sk = c.program(vertex_shader=SKY_V, fragment_shader=SKY_F); q = c.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], 'f4').tobytes())
        self.sky = c.vertex_array(self.sk, [(q, '2f', 'p')]); B = {}

        def walk(n):
            if 'v' in n:
                m = k['mats'][n['mat']]; hid = n['name'].startswith('AC_') or 'AIFIX' in n['name'] or (n['name'].startswith('1WALL') and not n['name'].startswith('1WALL_HOUSE'))
                if 'txDiffuse' in m['tex'] and not m['blend'] and not hid: B.setdefault(n['mat'], []).append((n['v'][:, :8], n['idx']))
            for q_ in n['ch']: walk(q_)
        walk(k['root']); self.V = []; T = {}
        for mi, L in B.items():
            m = k['mats'][mi]; o = 0; I = []
            for v, i in L: I.append(i.astype(np.uint32) + o); o += len(v)
            vb = c.buffer(np.concatenate([v for v, _ in L]).astype('f4').tobytes()); ib = c.buffer(np.concatenate(I).tobytes()); n = m['tex']['txDiffuse']
            if n not in T:
                im = Image.open(io.BytesIO(tex[n])).convert('RGBA'); t = T[n] = c.texture(im.size, 4, im.tobytes()); t.build_mipmaps()
                t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = 16.0
            self.V.append((c.vertex_array(self.pr, [(vb, '3f 3f 2f', 'p', 'n', 't')], ib), c.vertex_array(self.dp, [(vb, '3f 12x 2f', 'p', 't')], ib), m, T[n], klass(m['name'])))
        self.shadow = []
        for _ in range(2):
            t = c.depth_texture((4096, 4096)); t.compare_func = '<='; t.filter = (moderngl.LINEAR, moderngl.LINEAR); self.shadow.append((t, c.framebuffer(depth_attachment=t)))
        self.small = c.framebuffer([c.texture((256, 144), 2, dtype='f4')], c.depth_renderbuffer((256, 144)))

    def _use(self, cam, size, fov=58.0):
        eye, f = cam; r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, f); a = size[0] / size[1]; g = 1 / math.tan(math.radians(fov) / 2)
        R = np.eye(4); R[0, :3], R[1, :3], R[2, :3] = r, u, -f; R[:3, 3] = -R[:3, :3] @ eye; near, far = 0.25, 70000.0
        P = np.zeros((4, 4)); P[0, 0] = g; P[1, 1] = g * a; P[2, 2] = (far + near) / (near - far); P[2, 3] = 2 * far * near / (near - far); P[3, 2] = -1
        self.pr['M'].write((P @ R).T.astype('f4').tobytes()); self.pr['eye'].value = tuple(eye)
        self.sk['R'].write(np.stack([r, u, -f]).astype('f4').tobytes()); self.sk['f'].value = (1 / g, 1 / (g * a))

    def _draw(self, ids=False):
        for va, _, m, t, kl in self.V:
            p = m['props']; tr = m['shader'].startswith('ksTree'); t.use(0); v = dict(at=0.35 if m['at'] else 0.0, amb=p.get('ksAmbient', 0.4), dif=p.get('ksDiffuse', 0.4), spec=p.get('ksSpecular', 0.0) if kl in (1, 6) else 0.0, tree=float(tr))
            for a, b in v.items():
                if a in self.pr: self.pr[a].value = b
            self.pr['id'].value = (float(kl) if ids else 0.0, 0.0); va.render()

    def look(self, cam):
        """small picture: class and distance of every pixel"""
        self._use(cam, (256, 144)); self.small.use(); self.small.clear(0.0, 1e6, 0, 0); self._draw(True)
        a = np.frombuffer(self.small.read(components=2, dtype='f4'), 'f4').reshape(144, 256, 2)[::-1]; return a[..., 0], a[..., 1]

    def shot(self, cam, sun, size=(W, H), ss=2, seed=0.0):
        c = self.c; eye, f = cam; s = np.asarray(sun, float); s /= np.linalg.norm(s); fl = f * [1, 0, 1]; fl /= np.linalg.norm(fl)
        for (t, fb), rad, nm in zip(self.shadow, (75.0, 1100.0), ('L0', 'L1')):
            ce = eye + fl * rad * 0.85; r = np.cross(s, [0, 1, 0]); r /= np.linalg.norm(r); u = np.cross(r, s); D = 2500.0
            R = np.eye(4); R[0, :3], R[1, :3], R[2, :3] = r / rad, u / rad, -s / D; R[:3, 3] = -R[:3, :3] @ ce
            fb.use(); fb.clear(depth=1.0); self.dp['M'].write(R.T.astype('f4').tobytes()); self.pr[nm].write(R.T.astype('f4').tobytes())
            for _, va, m, tx, kl in self.V:
                if m['name'] == 'line': continue
                tx.use(0); self.dp['at'].value = 0.35 if m['at'] else 0.0; va.render()
        sz = (size[0] * ss, size[1] * ss); fb = c.framebuffer([c.renderbuffer(sz, 4, samples=4, dtype='f2')], c.depth_renderbuffer(sz, samples=4)); rs = c.framebuffer([c.renderbuffer(sz, 4, dtype='f2')])
        self._use(cam, sz); fb.use(); fb.clear(0, 0, 0, 1)
        for p in (self.pr, self.sk): p['sun'].value = tuple(s); p['haze'].value = HAZE
        self.sk['seed'].value = seed; c.disable(self.gl.DEPTH_TEST); self.sky.render(self.gl.TRIANGLE_STRIP); c.enable(self.gl.DEPTH_TEST)
        self.pr['s'].value = 0; self.pr['d0'].value = 1; self.pr['d1'].value = 2; self.shadow[0][0].use(1); self.shadow[1][0].use(2); self._draw(); c.copy_framebuffer(rs, fb)
        a = np.frombuffer(rs.read(components=3, dtype='f2'), 'f2').reshape(sz[1], sz[0], 3)[::-1].astype(np.float32); fb.release(); rs.release()
        a = a.reshape(size[1], ss, size[0], ss, 3).mean((1, 3)); a = np.nan_to_num(np.clip(a, 0, 30)); y = a @ np.array([0.25, 0.65, 0.10], np.float32)
        a *= np.clip(0.21 / max(np.exp(np.log(y + 1e-3).mean()), 0.05), 0.6, 2.0) ** 0.8               # exposure, then a film curve
        a = np.clip(a * (2.51 * a * 0.62 + 0.03) / (a * 0.62 * (2.43 * a * 0.62 + 0.59) + 0.14) * 0.62, 0, 1) ** (1 / 2.2)
        g = a.mean(-1, keepdims=True); a = np.clip(g + (a - g) * 0.84, 0, 1); return Image.fromarray((a * 255 + 0.5).astype(np.uint8)).filter(ImageFilter.UnsharpMask(1.2, 45, 1))


def candidates(d):
    """camera positions along the course: from the road side, from a drone behind the car, over the bends"""
    S, X, Z, Y, HW = d['S'], d['CX'], d['CZ'], d['H'], d['HW']; a, b = int(d['I_START']), int(d['I_FINISH']); st = float(np.median(np.diff(S))); K = d['KAPPA'] if 'KAPPA' in d else np.zeros(len(S)); out = []
    for i in np.unique(np.linspace(a, b - 12, 46).astype(int)):
        for hgt, back, ahead, off in ((1.5, 0, 45, 0.55), (4.5, 0, 60, -1.35), (14.0, 20, 60, 0.0), (32.0, 45, 90, 1.5)):
            j = min(i + int(ahead / st), len(S) - 1); q = max(i - int(back / st), 0); t = np.array([X[min(q + 1, len(S) - 1)] - X[q], Z[min(q + 1, len(S) - 1)] - Z[q]]); t /= max(np.hypot(*t), 1e-6)
            o = off * HW[q]; eye = np.array([X[q] + t[1] * o, max(Y[q], Y[i]) + hgt, Z[q] - t[0] * o]); at = np.array([X[j], Y[j] + (1.2 if hgt < 10 else 4.0 + hgt * 0.35), Z[j]]); f = at - eye
            if np.hypot(f[0], f[2]) < 8: continue
            f /= np.linalg.norm(f); f[1] = np.clip(f[1], -0.34, 0.16); f /= np.linalg.norm(f); m = slice(i, j + 1); out.append(((eye, f), S[i], hgt, float(np.abs(K[m]).max())))
    return out


def score(kl, dist, hgt, bend):
    n = kl.size; fr = lambda m: m.sum() / n; sky = fr(kl == 0); road = fr(kl == 1); near = fr((dist < 5) & (kl != 1) & (kl > 0)); mnt = fr((dist > 1200) & (kl > 0)); tr = fr(kl == 2); ho = fr(kl == 3)
    r = kl == 1; far = np.percentile(dist[r], 96) if r.sum() > 50 else 0; ground = fr(np.isin(kl, (4, 5)) & (dist < 1200))
    return (1.0 - min(abs(sky - 0.27) / 0.27, 1.5) + 1.3 * min(mnt / 0.16, 1) + 1.3 * min(road / 0.13, 1) + 0.7 * min(far / 220, 1) + 0.4 * min(tr / 0.2, 1) + 0.45 * min(ho / 0.05, 1) + 0.4 * min(bend / 0.05, 1)
            - 6 * near - 2.0 * max(ground - 0.45, 0) - 2.0 * max(tr - 0.5, 0) - 3.0 * max(road - 0.38, 0) - 2.5 * max(ho - 0.3, 0) - (1.5 if road < 0.02 else 0))


def sun_for(f):
    """behind the camera, over one shoulder: about 60 deg from the view axis, 38 deg high, on the southern half of the sky"""
    az = math.atan2(f[0], -f[2]); best = None                            # azimuth from north, clockwise (Z points south)
    for s in (118, -118, 95, -95, 140, -140, 70, -70):
        a = az + math.radians(s); sc = -math.cos(a) - abs(abs(s) - 118) / 200
        if best is None or sc > best[0]: best = (sc, a)
    a, e = best[1], math.radians(37); return np.array([math.sin(a) * math.cos(e), math.sin(e), -math.cos(a) * math.cos(e)])


def font(size, *names):
    for n in names + ('arialbd.ttf', 'DejaVuSans-Bold.ttf'):
        try: return ImageFont.truetype(n, size)
        except OSError: pass
    return ImageFont.load_default()


def fit(d, text, width, size, *names):
    while size > 14 and d.textlength(text, font=font(size, *names)) > width: size -= 2
    return font(size, *names)


def compose(photo, ui, d, circuit=False):
    """title, numbers, outline and height profile over the photo"""
    q = 2; w, h = photo.width * q, photo.height * q; im = photo.resize((w, h), Image.LANCZOS).convert('RGB'); a = np.asarray(im).astype(np.float32)
    y = np.linspace(0, 1, h)[:, None]; x = np.linspace(0, 1, w)[None, :]; dark = np.clip((y - 0.52) / 0.48, 0, 1) ** 1.3 * 0.86; dark = np.maximum(dark, np.clip(1 - np.hypot((x - 1) * 1.5, y * 1.7) / 0.62, 0, 1) * 0.42)
    a = a * (1 - dark[..., None]) + np.array([12, 15, 20], np.float32) * dark[..., None]; im = Image.fromarray(a.astype(np.uint8)); lay = Image.new('RGBA', (w, h), (0, 0, 0, 0)); g = ImageDraw.Draw(lay)
    i0, i1 = int(d['I_START']), int(d['I_FINISH']) + 1; X, Z, Y, S = (np.asarray(d[k])[i0:i1] for k in ('CX', 'CZ', 'H', 'S')); S = S - S[0]; yel = (250, 200, 0, 255); m = 34 * q
    # profile along the bottom edge
    lo, hi = Y.min(), Y.max(); px = S / S[-1] * w; py = h - 10 * q - (Y - lo) / max(hi - lo, 30) * 62 * q
    if not circuit: g.polygon([(0, h)] + list(zip(px, py)) + [(w, h)], fill=(250, 200, 0, 46)); g.line(list(zip(px, py)), fill=(250, 200, 0, 220), width=2 * q, joint='curve')
    # outline, top right
    bw, bh = 176 * q, 150 * q; k = min(bw / max(np.ptp(X), 1), bh / max(np.ptp(Z), 1)); ox, oy = w - m - np.ptp(X) * k, 30 * q; P = list(zip(ox + (X - X.min()) * k, oy + (Z - Z.min()) * k))
    g.line(P, fill=(0, 0, 0, 120), width=8 * q, joint='curve'); g.line(P, fill=(255, 255, 255, 255), width=4 * q, joint='curve')
    for p, c in ((P[0], (60, 215, 90, 255)), (P[-1], (235, 60, 50, 255)))[:1 if circuit else 2]: g.ellipse([p[0] - 6 * q, p[1] - 6 * q, p[0] + 6 * q, p[1] + 6 * q], fill=c, outline=(255, 255, 255, 255), width=q)
    # title and numbers
    name = ui['name']; f1 = fit(g, name, w - 2 * m, 50 * q, 'seguibl.ttf', 'arialbd.ttf'); f2 = font(20 * q, 'seguisb.ttf', 'arial.ttf'); f3 = font(23 * q, 'segoeuib.ttf', 'arialbd.ttf'); base = h - 92 * q
    up = float(np.maximum(np.diff(Y), 0).sum()); num = ['%.2f km' % (S[-1] / 1000)] + ([] if circuit else ['+%.0f m' % up, 'quota %.0f\u2013%.0f m' % (lo, hi)]); xx = m
    g.rectangle([m, base - 84 * q, m + 46 * q, base - 79 * q], fill=yel); g.text((m, base - 14 * q), name, font=f1, fill=(255, 255, 255, 255), anchor='ls')
    for t in [z.replace('.', ',') for z in num]:
        g.text((xx, base + 22 * q), t, font=f3, fill=yel, anchor='ls'); xx += g.textlength(t, font=f3) + 20 * q
    if ui.get('city'): g.text((xx, base + 22 * q), ui['city'], font=f2, fill=(222, 228, 234, 255), anchor='ls')
    sh = Image.new('RGBA', (w, h), (0, 0, 0, 0)); sh.putalpha(lay.getchannel('A').filter(ImageFilter.GaussianBlur(5 * q)).point(lambda v: int(v * 0.55)))
    im = im.convert('RGBA'); im.alpha_composite(sh); im.alpha_composite(lay); return im.convert('RGB').resize(photo.size, Image.LANCZOS)


def main(sid, shots=0):
    base = os.path.join(ROOT, 'build', 'tracks', sid); d = dict(np.load(base + '_centerline.npz')); ui = json.load(open(os.path.join(base, 'ui', 'ui_track.json'), encoding='utf8')); sc = Scene(sid); C = []
    for cam, s, hgt, bend in candidates(d): kl, di = sc.look(cam); C.append((score(kl, di, hgt, bend), s, cam))
    C.sort(key=lambda c: -c[0]); best = C[0]; seed = (sum(map(ord, sid)) % 97) / 97.0
    photo = sc.shot(best[2], sun_for(best[2][1]), seed=seed); compose(photo, ui, d, ui.get('run') == 'circuit').save(os.path.join(base, 'ui', 'preview.png'))
    print('cover: best of %d views, km %.2f, score %.2f' % (len(C), (best[1] - d['S'][int(d['I_START'])]) / 1000, best[0])); used = []
    for c in C:
        if len(used) >= shots: break
        if any(abs(c[1] - u) < 350 for u in used): continue
        used.append(c[1]); sc.shot(c[2], sun_for(c[2][1]), (1600, 900), seed=seed).save('%s_photo_%d.jpg' % (base, len(used)), quality=90)


if __name__ == '__main__':
    try: main(sys.argv[1], int(sys.argv[sys.argv.index('--shots') + 1]) if '--shots' in sys.argv else 0)
    except Exception as e: print('cover: no 3D picture on this PC (%s), the drawn preview stays' % str(e).replace('Error', '').strip())
