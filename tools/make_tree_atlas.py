"""Rebuilds assets/tree_atlas.webp + .json and assets/vine_row.webp: trees, shrubs, leafy boughs and vine rows of the Italian hills
and Alps, grown in 3D by this program (trunk, limbs, twigs, every single leaf) and drawn with the light of the whole sky, so the
crowns have depth and a dark inside. Nothing is downloaded. Only needed to change the trees - the pictures are part of the
repository. Needs a GPU and `pip install moderngl`.      usage: python tools/make_tree_atlas.py [folder for the single pictures]"""
import os, sys, json, math
import numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import APP
W, H, GOLD = 4096, 4096, 2.39996
UP = np.array([0.0, 1.0, 0.0])
WOOD, LEAF, NEEDLES, VINE, TUFT = range(5)


def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Plant:
    """wood = tapered pieces of branch, leaves = flat pieces (centre, long and short half axis, colour, kind)"""
    def __init__(s, seed): s.rg = np.random.default_rng(seed); s.w = []; s.c = []; s.u = []; s.v = []; s.col = []; s.k = []

    def line(s, P, r0, r1, col):
        r = np.linspace(r0, r1, len(P))
        for a in range(len(P) - 1): s.w.append((*P[a], *P[a + 1], r[a], r[a + 1], *col))

    def path(s, p, d, L, n=6, bend=0.0, wander=0.12):
        """a branch from p towards d; bend > 0 turns up, < 0 hangs"""
        out = [np.array(p, float)]; d = unit(np.array(d, float))
        for _ in range(n): d = unit(d + UP * bend / n + s.rg.normal(0, wander, 3) / math.sqrt(n)); out.append(out[-1] + d * L / n)
        return np.array(out)

    def leaves(s, C, U, V, col, k): s.c.append(C); s.u.append(U); s.v.append(V); s.col.append(col); s.k.append(np.full(len(C), k))

    def foliage(s, P, n, spread, size, col, var, flat=0.6, kind=LEAF):
        """n leaves around the twig P; flat: 1 = level like a beech, 0 = any direction"""
        rg = s.rg; t = rg.random(n) ** 0.7 * (len(P) - 1); i = np.minimum(t.astype(int), len(P) - 2); C = P[i] + (P[i + 1] - P[i]) * (t - i)[:, None] + rg.normal(0, spread, (n, 3)) * [1, 0.6, 1]
        N = unit(rg.normal(0, 1, (n, 3)) * (1 - flat) + UP * flat + rg.normal(0, 0.25, (n, 3))); U = unit(np.cross(N, rg.normal(0, 1, (n, 3)))); Vv = np.cross(N, U); q = size * rg.uniform(0.7, 1.25, n)[:, None]
        tone = np.array(col) * (1 + rg.normal(0, var, (n, 1)) * [1.0, 0.8, 0.5]) * rg.uniform(0.82, 1.14); s.leaves(C - UP * size * 0.4, U * q, Vv * q * (0.62 if kind == LEAF else 1.0), tone, kind)


def at(P, t):
    t = np.clip(t, 0, 1) * (len(P) - 1); i = min(int(t), len(P) - 2); return P[i] + (P[i + 1] - P[i]) * (t - i), unit(P[i + 1] - P[i])


# broadleaved: height, first leaves, widest point (parts of the height), half width (m), limbs, leaf half length, colour (linear light),
# colour variation, levelness of the leaves, bark, density
SPECIES = {
    'castagno': dict(h=15, lo=0.07, wide=0.42, r=4.6, limbs=46, leaf=0.072, col=(0.070, 0.112, 0.026), var=0.16, flat=0.45, bark=(0.085, 0.070, 0.055), n=1.0),
    'quercia': dict(h=14, lo=0.10, wide=0.50, r=4.9, limbs=44, leaf=0.060, col=(0.060, 0.092, 0.027), var=0.16, flat=0.30, bark=(0.070, 0.062, 0.052), n=1.15),
    'faggio': dict(h=17, lo=0.06, wide=0.40, r=4.4, limbs=52, leaf=0.055, col=(0.056, 0.104, 0.024), var=0.12, flat=0.75, bark=(0.105, 0.100, 0.088), n=1.35),
    'carpino': dict(h=13, lo=0.05, wide=0.45, r=3.5, limbs=48, leaf=0.055, col=(0.066, 0.110, 0.028), var=0.14, flat=0.60, bark=(0.110, 0.105, 0.095), n=1.15),
    'frassino': dict(h=17, lo=0.16, wide=0.58, r=3.9, limbs=38, leaf=0.060, col=(0.072, 0.114, 0.032), var=0.12, flat=0.40, bark=(0.115, 0.108, 0.095), n=0.95),
    'betulla': dict(h=14, lo=0.14, wide=0.45, r=2.7, limbs=42, leaf=0.044, col=(0.084, 0.124, 0.034), var=0.14, flat=0.25, bark=(0.42, 0.41, 0.38), n=1.3)}


def broad(name, seed, wood=False):
    """a tree at the edge of a wood (leaves almost to the ground) or, wood=True, one inside it: tall trunk, crown at the top"""
    sp = SPECIES[name]; s = Plant(seed); rg = s.rg; h = sp['h'] * (1.18 if wood else 1.0); lo = 0.42 if wood else sp['lo']; wide = 0.68 if wood else sp['wide']; R = sp['r'] * (0.80 if wood else 1.0)
    T = s.path((0, -0.3, 0), (rg.normal(0, 0.02), 1, rg.normal(0, 0.02)), h * 0.90, 14, 0.0, 0.07); r0 = h * 0.0105; s.line(T, r0 * 1.25, 0.02, sp['bark']); ph = rg.uniform(0, 6.28, 4); twig = np.minimum(sp['bark'], 0.10)

    def prof(t):
        u = (wide - t) / (wide - lo + 0.06) if t < wide else (t - wide) / (1.10 - wide); return max(1 - abs(u) ** 2.6, 0) ** 0.55
    nl = int(sp['limbs'] * (0.75 if wood else 1.0))
    if wood:                              # dead stubs on the trunk
        for k in range(9): p, _ = at(T, rg.uniform(0.12, 0.45)); a = rg.uniform(0, 6.28); s.line(s.path(p, (math.cos(a), 0.2, math.sin(a)), rg.uniform(0.4, 1.6), 4), 0.02, 0.006, np.array(sp['bark']) * 0.7)
    for k in range(nl):
        t = lo + (0.95 - lo) * ((k + 0.5) / nl) ** 1.12; a = k * GOLD + rg.normal(0, 0.3); p, _ = at(T, max(t * 0.93, 0.10)); up = 0.15 + 1.5 * max(t - 0.15, 0) + rg.normal(0, 0.1)
        L = R * max(prof(min(t + 0.10, 0.97)), 0.25) * (1 + 0.16 * math.sin(2 * a + ph[0]) + 0.12 * math.sin(3 * a + 5 * t + ph[1])) * rg.uniform(0.82, 1.12); B = s.path(p, (math.cos(a), up, math.sin(a)), L * 1.05, 8, 0.25, 0.22); s.line(B, r0 * 0.42 * (1 - 0.6 * t), 0.012, twig)
        n2 = max(int(L / 0.32), 4)
        for j in range(n2):
            q = 0.22 + 0.78 * (j + 0.5) / n2; p2, d2 = at(B, q); side = unit(np.cross(d2, UP)) * (1 if j % 2 else -1); l2 = (0.42 * L * (1 - q) + 0.65) * rg.uniform(0.7, 1.2)
            C = s.path(p2, d2 * 0.7 + side * rg.uniform(0.5, 1.0) + UP * rg.normal(0.12, 0.28), l2, 5, 0.05, 0.25); s.line(C, 0.014, 0.004, twig)
            n3 = max(int(l2 / 0.30), 2)
            for i in range(n3):
                p3, d3 = at(C, 0.25 + 0.75 * (i + 0.7) / n3); D = s.path(p3, d3 + rg.normal(0, 0.7, 3) * [1, 0.45, 1], rg.uniform(0.35, 0.65), 3, -0.15); s.foliage(D, int(44 * sp['n']), 0.165, sp['leaf'], sp['col'], sp['var'], sp['flat'])
    return s


def shrub(seed, h=3.0, r=1.7, col=(0.066, 0.112, 0.030), leaf=0.055, stems=16, flat=0.45, tall=False):
    """hazel, dogwood, bramble: many stems from the ground, leaves down to the grass. tall: a young tree"""
    s = Plant(seed); rg = s.rg; bark = (0.085, 0.072, 0.055)
    if tall: T = s.path((0, -0.1, 0), (0, 1, 0), h * 0.92, 8, 0, 0.12); s.line(T, 0.045, 0.008, bark)
    for k in range(stems):
        a = k * GOLD + rg.normal(0, 0.3); f = (k + 0.5) / stems
        if tall: p, _ = at(T, 0.06 + 0.92 * f); B = s.path(p, (math.cos(a), 0.45 + 0.7 * f, math.sin(a)), r * (1.1 - 0.75 * f) * rg.uniform(0.75, 1.15), 6, 0.2, 0.2)
        else: L = h * (1.05 - 0.45 * f) * rg.uniform(0.75, 1.1); g = (0.15 + 1.15 * f) * r / h * 1.7; B = s.path((0.25 * r * math.cos(a) * f, -0.05, 0.25 * r * math.sin(a) * f), (math.cos(a) * g, 1, math.sin(a) * g), L, 8, -0.55 * f, 0.25)
        s.line(B, 0.022, 0.005, bark); L = np.linalg.norm(np.diff(B, axis=0), axis=1).sum(); n2 = max(int(L / 0.12), 4)
        for j in range(n2):
            q = 0.06 + 0.94 * (j + 0.5) / n2; p2, d2 = at(B, q); an = rg.uniform(0, 6.28); C = s.path(p2, d2 * 0.4 + np.array([math.cos(an), rg.normal(0.1, 0.3), math.sin(an)]), rg.uniform(0.25, 0.60) * (1.15 - 0.5 * q), 4, -0.1); s.line(C, 0.006, 0.002, bark); s.foliage(C, 64, 0.10, leaf * 0.66, col, 0.14, flat)
    return s


def spray(name, seed):
    """a leafy bough seen from outside, for the crowns near the road"""
    sp = SPECIES[name]; s = Plant(seed); rg = s.rg
    for k in range(15):
        a = k * GOLD; B = s.path((0, 0, 0), (math.cos(a), math.sin(a) * 0.85 + 0.12, 0.45), rg.uniform(0.7, 1.45), 6, 0.05, 0.25); s.line(B, 0.02, 0.005, sp['bark'])
        for j in range(8):
            p, d = at(B, 0.1 + 0.9 * (j + 0.5) / 8); C = s.path(p, d * 0.6 + rg.normal(0, 0.8, 3), rg.uniform(0.35, 0.65), 4); s.line(C, 0.008, 0.003, sp['bark']); s.foliage(C, int(46 * sp['n']), 0.13, sp['leaf'], sp['col'], sp['var'], sp['flat'])
    return s


def bough(s, p, a, el, L, col, bark, droop, step=0.13):
    """branch of a spruce: twigs on both sides, hanging, all covered with needles"""
    rg = s.rg; B = s.path(p, (math.cos(a), el, math.sin(a)), L, 7, droop, 0.10); s.line(B, 0.012 + 0.010 * L, 0.005, bark); n = max(int(L / step), 4); CC = []; UU = []; tone = np.array(col) * rg.uniform(0.80, 1.15) * (1 + rg.normal(0, 0.05) * np.array([1.2, 0, -1]))
    for j in range(n):
        q = 0.10 + 0.90 * (j + 0.5) / n; p2, d2 = at(B, q); side = unit(np.cross(d2, UP)) * (1 if j % 2 else -1); l2 = (0.36 * L * (1 - q) ** 0.8 + 0.16) * rg.uniform(0.75, 1.2); C = s.path(p2, d2 * 0.75 + side + UP * rg.uniform(-0.45, -0.05), l2, 4, -0.35, 0.12); m = max(int(l2 / 0.085), 2)
        for i in range(m):
            p3, d3 = at(C, (i + 0.5) / m); CC.append(p3); UU.append(d3 * 0.11)
            if l2 > 0.3:
                for g in (-1, 1): e = unit(d3 + unit(np.cross(d3, UP)) * g * 0.9 + UP * rg.uniform(-0.5, 0.05)); CC.append(p3 + e * 0.09); UU.append(e * 0.11 * rg.uniform(0.7, 1.2))
    CC, UU = np.array(CC), np.array(UU); N = unit(UP + rg.normal(0, 0.45, CC.shape)); V = unit(np.cross(N, UU)) * 0.034; s.leaves(CC, UU, V, tone * (1 + rg.normal(0, 0.10, (len(CC), 1))), NEEDLES)


def spruce(seed, h=19.0, r=3.1, lo=0.03, col=(0.038, 0.058, 0.020), wood=False):
    s = Plant(seed); rg = s.rg; bark = (0.075, 0.060, 0.050); T = s.path((0, -0.3, 0), (0, 1, 0), h + 0.3, 14, 0, 0.03); s.line(T, h * 0.0125, 0.012, bark); lo = 0.40 if wood else lo; y = lo * h; k = 0
    if wood:
        for _ in range(26): p, _d = at(T, rg.uniform(0.10, 0.42)); a = rg.uniform(0, 6.28); s.line(s.path(p, (math.cos(a), -0.15, math.sin(a)), rg.uniform(0.4, 1.5), 4), 0.013, 0.004, np.array(bark) * 0.75)
    while y < h * 0.985:
        t = y / h; u = (t - lo) / (1 - lo); L = r * (1 - u) ** 0.80 * min(1, 0.72 + 1.6 * u) + 0.14; p, _ = at(T, (y + 0.3) / (h + 0.3))
        for b in range(5 if t < 0.9 else 4): bough(s, p + UP * rg.normal(0, 0.08), k * GOLD + rg.normal(0, 0.15), -0.18 + 0.95 * u ** 1.6 + rg.normal(0, 0.07), L * rg.uniform(0.72, 1.12), col, bark, 0.32 if t > 0.5 else 0.42); k += 1
        y += (0.52 - 0.28 * u) * h / 19
    return s


def pine(seed, h=15.0, r=2.9, lo=0.42, col=(0.050, 0.072, 0.026)):
    s = Plant(seed); rg = s.rg; T = s.path((0, -0.3, 0), (0, 1, 0), h * 0.97, 12, 0, 0.10)
    for a in range(12): s.w.append((*T[a], *T[a + 1], h * 0.0100 * (1 - 0.075 * a), h * 0.0100 * (1 - 0.075 * (a + 1)), *((0.075, 0.062, 0.053) if a < 5 else (0.120, 0.075, 0.045))))
    for k in range(56):
        t = lo + (0.97 - lo) * (k + 0.5) / 56; u = (t - lo) / (1 - lo); a = k * GOLD; p, _ = at(T, t); L = r * (1 - abs(2 * u - 0.75) ** 2.2 * 0.62) * rg.uniform(0.6, 1.12); B = s.path(p, (math.cos(a), 0.1 + 0.8 * u, math.sin(a)), L, 6, 0.35, 0.28); s.line(B, 0.034 * (1.2 - u), 0.008, (0.12, 0.075, 0.05)); n = max(int(L / 0.22), 4)
        for j in range(n):
            q = 0.35 + 0.65 * (j + 0.5) / n; p2, d2 = at(B, q); C = s.path(p2, d2 * 0.5 + rg.normal(0, 0.8, 3) + UP * 0.35, rg.uniform(0.3, 0.7), 3, 0.3); s.line(C, 0.010, 0.005, (0.10, 0.07, 0.05)); s.foliage(C, 40, 0.15, 0.105, col, 0.10, 0.2, TUFT)
    return s


def vine_row(seed=3):
    """6 m of a trained vineyard row (repeats): stems every 0.85 m, canes on wires, a gap here and there"""
    s = Plant(seed); rg = s.rg; bark = (0.060, 0.045, 0.032); wire = (0.09, 0.09, 0.088)
    for y in (0.80, 1.20, 1.55, 1.85): s.w.append((-3.2, y, 0, 3.2, y, 0, 0.0035, 0.0035, *wire))
    s.w.append((-2.9, -0.1, 0, -2.9, 2.08, 0, 0.040, 0.036, 0.095, 0.082, 0.066))                                       # chestnut post
    for k in range(7):
        x = -2.55 + k * 0.857 + rg.normal(0, 0.06); T = s.path((x, -0.08, 0), (rg.normal(0, 0.12), 1, rg.normal(0, 0.1)), 0.86, 9, 0, 0.35); s.line(T, 0.030, 0.021, bark); m = 13 if k != 4 else 7
        for g in (-1, 1): s.line(s.path(T[-1], (g, 0.12, 0), 0.42, 5, -0.1, 0.1), 0.016, 0.010, bark)
        for j in range(m):
            C = s.path(T[-1] + [(-0.5 + j / (m - 1)) * 0.92, 0.03, rg.normal(0, 0.04)], (rg.normal(0, 0.22), 1, rg.normal(0, 0.20)), rg.uniform(0.75, 1.22), 7, 0.0, 0.25); s.line(C, 0.006, 0.003, (0.10, 0.085, 0.04)); s.foliage(C, 42, 0.10, 0.062, (0.066, 0.106, 0.026), 0.15, 0.15, VINE)
            if rg.random() < 0.55: D = s.path(C[2], (rg.normal(0, 0.5), -0.3, rg.choice([-1, 1])), 0.45, 5, -0.8); s.foliage(D, 22, 0.08, 0.060, (0.060, 0.098, 0.026), 0.15, 0.2, VINE)
    return s


VS = '''#version 330
uniform mat3 R; uniform vec4 box; uniform vec2 zr; in vec3 p; in vec3 n; in vec2 t; in vec4 c; out vec3 P; out vec3 N; out vec2 T; out vec4 C;
void main(){ vec3 q = R * p; P = p; N = n; T = t; C = c; gl_Position = vec4((q.x - box.x) / box.z, (q.y - box.y) / box.w, -(q.z - zr.x) / zr.y, 1); }'''
CUT = '''
bool cut(vec2 T, float k){ if(k < .5) return false; float u = T.x * .5 + .5, a = abs(T.y);
  if(k < 1.5) return a > pow(max(sin(3.1416 * pow(u, .85)), 0.), .75) * .98;
  if(k < 2.5) return a > .16 && (a > .98 - .55 * u * u || fract(u * 11. - a * 2.2) > .62);
  float r = length(T), f = atan(T.y, T.x);
  if(k < 3.5) return r > .84 + .14 * cos(5. * f) * (.6 + .4 * abs(cos(f * .5))) || (r > .15 && abs(f) > 3.0);
  return r > .97 || (r > .12 && fract(f * 3.98) > .26 + .40 * (1. - r)); }'''


class Studio:
    def __init__(s):
        import moderngl
        s.gl = moderngl; s.c = c = moderngl.create_standalone_context(); c.enable(moderngl.DEPTH_TEST)
        s.g = c.program(vertex_shader=VS, fragment_shader='#version 330\nuniform vec3 view; in vec3 P; in vec3 N; in vec2 T; in vec4 C; layout(location=0) out vec4 a; layout(location=1) out vec4 b; layout(location=2) out vec4 d;' + CUT + '''
void main(){ if(cut(T, C.w)) discard; vec3 n = normalize(N); if(dot(n, view) < 0.) n = -n; vec3 c = C.rgb;
  if(C.w < .5) c *= .45 + .5 * fract(sin(floor(P.y * 9. + 5. * sin(P.x * 40. + P.z * 31.)) * 12.9 + floor(P.x * 60. + P.z * 47.) * 78.2) * 437.5); else if(C.w < 1.5 || (C.w > 2.5 && C.w < 3.5)) c *= abs(T.y) < .06 ? 1.25 : 1. - .15 * abs(T.y);
  a = vec4(P, 1); b = vec4(n, C.w); d = vec4(c, 1); }''')
        s.d = c.program(vertex_shader=VS, fragment_shader='#version 330\nin vec2 T; in vec4 C;' + CUT + '\nvoid main(){ if(cut(T, C.w)) discard; }')
        s.l = c.program(vertex_shader='#version 330\nin vec2 q; void main(){ gl_Position = vec4(q, 0, 1); }', fragment_shader='''#version 330
uniform sampler2D a; uniform sampler2D b; uniform sampler2DShadow m; uniform mat3 R; uniform vec4 box; uniform vec2 zr; uniform vec3 dir; uniform float w, crowd, top; out vec4 o;
void main(){ ivec2 i = ivec2(gl_FragCoord.xy); vec4 A = texelFetch(a, i, 0); if(A.a < .5) discard; vec4 B = texelFetch(b, i, 0); vec3 q = R * A.xyz; vec3 s = vec3((q.xy - box.xy) / box.zw, -(q.z - zr.x) / zr.y) * .5 + .5;
  float v = texture(m, vec3(s.xy, s.z - .035 / zr.y)); float g = dot(B.xyz, dir); g = B.w < .5 ? max(g, 0.) * 1.3 : .30 + .45 * max(g, 0.) + .25 * max(-g, 0.);
  if(crowd > 0.){ float gap = max(top - A.y, 0.) / max(dir.y, .05) * length(dir.xz); v *= mix(1., clamp(1.6 - gap / 5., 0., 1.), crowd); }
  o = vec4(vec3(v * g * w), 1); }''')
        s.q = c.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], 'f4').tobytes()); s.sh = c.depth_texture((1536, 1536)); s.sh.compare_func = '<='; s.sh.filter = (moderngl.LINEAR, moderngl.LINEAR); s.shf = c.framebuffer(depth_attachment=s.sh)

    def mesh(s, pl, wrap=0.0):
        """triangles of a plant: x y z, normal, leaf coordinates, colour + kind"""
        V = []; w = np.array(pl.w); a, b = w[:, :3], w[:, 3:6]; d = unit(b - a); e = unit(np.cross(d, [0.31, 0.17, 0.93])); f = np.cross(d, e); r0, r1 = w[:, 6:7], w[:, 7:8]; K = 7
        for k in range(K):
            c0, c1 = (e * math.cos(x) + f * math.sin(x) for x in (2 * math.pi * k / K, 2 * math.pi * (k + 1) / K))
            V += [np.c_[p, n, np.zeros((len(p), 2)), w[:, 8:11], np.zeros(len(p))] for p, n in ((a + c0 * r0, c0), (b + c0 * r1, c0), (b + c1 * r1, c1), (a + c0 * r0, c0), (b + c1 * r1, c1), (a + c1 * r0, c1))]
        out = [np.stack(V, 1).reshape(-1, 12)]
        if pl.c:
            C, U, Q, col, kd = (np.concatenate(x) for x in (pl.c, pl.u, pl.v, pl.col, pl.k)); N = unit(np.cross(U, Q))
            out.append(np.stack([np.c_[C + U * x + Q * y, N, np.full(len(C), x), np.full(len(C), y), np.maximum(col, 0.004), kd] for x, y in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1))], 1).reshape(-1, 12))
        V = np.concatenate(out).astype('f4')
        if wrap: V = np.concatenate([V + np.r_[k * wrap, np.zeros(11)].astype('f4') for k in (-1, 0, 1)])
        return V

    def shot(s, pl, px, view=(0, 0, 1), SS=3, crowd=0.0, frame=None, wrap=0.0, floor=True, sun=0.8):
        """picture of px pixels in height (linear light, coverage). frame: (x0, x1, y0, y1) in metres instead of the whole plant"""
        c = s.c; V = s.mesh(pl, wrap); view = unit(np.array(view, float)); r = np.array([1.0, 0, 0]); R = np.stack([r, np.cross(view, r), view]); q = V[:, :3] @ R.T
        if frame is None: hx = np.abs(q[:, 0]).max() * 1.01; frame = (-hx, hx, 0.0 if view[1] < 0.5 and floor else q[:, 1].min(), q[:, 1].max() * 1.003)
        x0, x1, y0, y1 = frame; h = px; w = int(round(px * (x1 - x0) / (y1 - y0))); vb = c.buffer(V.tobytes()); fmt = [(vb, '3f 3f 2f 4f', 'p', 'n', 't', 'c')]; sz = (w * SS, h * SS)
        T = [c.texture(sz, 4, dtype='f4') for _ in range(3)]; dp = c.depth_renderbuffer(sz); G = c.framebuffer(T, dp); G.use(); G.clear(0, 0, 0, 0); mid = (V[:, :3].min(0) + V[:, :3].max(0)) / 2; rad = float(np.linalg.norm(V[:, :3] - mid, axis=1).max()) + 0.1

        def cam(pr, R, box, z):
            for n, v in (('R', R.T), ('box', box), ('zr', (z, rad * 1.5))): pr[n].write(np.array(v, 'f4').tobytes())
        cam(s.g, R, ((x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2), R[2] @ mid); s.g['view'].value = tuple(view); c.vertex_array(s.g, fmt, skip_errors=True).render()
        Lt = c.texture(sz, 4, dtype='f4'); Lf = c.framebuffer([Lt]); Lf.clear(0, 0, 0, 0); va = c.vertex_array(s.d, fmt, skip_errors=True); full = c.vertex_array(s.l, [(s.q, '2f', 'q')]); K = 72; dirs = []
        for k in range(K):                       # the sky, brighter above; a little light from the ground
            y = (k + 0.5) / K * 1.12 - 0.12; m = math.sqrt(max(1 - y * y, 0)); dirs.append(((m * math.cos(k * GOLD), y, m * math.sin(k * GOLD)), 0.35 + 0.95 * y if y > 0 else 0.22))
        tot = sum(x[1] for x in dirs); dirs = [(d, w_ / tot) for d, w_ in dirs] + [((x, 1.0, 0.8), sun / 6) for x in (-0.5, -0.3, -0.1, 0.1, 0.3, 0.5)]
        for d, w_ in dirs:
            d = unit(np.array(d, float)); e = unit(np.cross([0.01, 1, 0.02], d)); M = np.stack([e, np.cross(d, e), d]); o = M @ mid; s.shf.use(); s.shf.clear(depth=1.0); c.disable(s.gl.BLEND); c.enable(s.gl.DEPTH_TEST); cam(s.d, M, (o[0], o[1], rad, rad), o[2]); va.render()
            Lf.use(); c.disable(s.gl.DEPTH_TEST); c.enable(s.gl.BLEND); c.blend_func = s.gl.ONE, s.gl.ONE; T[0].use(0); T[1].use(1); s.sh.use(2); cam(s.l, M, (o[0], o[1], rad, rad), o[2])
            for n, v in (('a', 0), ('b', 1), ('m', 2), ('dir', tuple(d)), ('w', w_), ('crowd', crowd), ('top', float(V[:, 1].max()) * 0.93)): s.l[n].value = v
            full.render(s.gl.TRIANGLE_STRIP)
        c.disable(s.gl.BLEND); c.enable(s.gl.DEPTH_TEST); rd = lambda t: np.frombuffer(t.read(), 'f4').reshape(sz[1], sz[0], 4)[::-1]; al = rd(T[2]); m = al[..., 3:]; img = np.concatenate([al[..., :3] * rd(Lt)[..., :1] * m, m], 2)
        for x in [vb, G, Lf, *T, dp, Lt]: x.release()
        img = img.reshape(h, SS, w, SS, 4).mean((1, 3)); a = img[..., 3:]; return img[..., :3] / np.maximum(a, 1e-6), a


def develop(rgb, a, gain):
    """linear light -> picture; thin foliage is made a little denser, so that the alpha test keeps it"""
    x = rgb * gain * [0.76, 0.77, 0.60]; x = x / (1 + 0.45 * x); g = x @ np.array([0.3, 0.59, 0.11]); x = g[..., None] + (x - g[..., None]) * 0.99
    return Image.fromarray(np.dstack([np.clip(x, 0, 1) ** (1 / 2.2) * 255, np.clip(a * 1.35, 0, 1) * 255]).astype(np.uint8))


def catalogue():
    """(kind, name, plant, height in pixels, settings of the picture)"""
    for i, n in enumerate(('castagno', 'castagno', 'quercia', 'faggio', 'faggio', 'carpino', 'frassino', 'betulla')): yield 'broad', n, broad(n, 10 + i), 900, dict(crowd=0.25)
    for i, n in enumerate(('castagno', 'faggio', 'carpino', 'frassino')): yield 'wood', n, broad(n, 30 + i, True), 900, dict(crowd=0.8)
    for i, (h, r, lo) in enumerate(((19, 3.1, 0.03), (21, 2.8, 0.05), (18, 3.3, 0.02), (22, 3.0, 0.08), (12, 2.3, 0.02))): yield 'conifer', 'abete', spruce(50 + i, h, r, lo), 940, dict(crowd=0.25)
    for i in range(2): yield 'conifer_wood', 'abete', spruce(60 + i, 22, 2.8, wood=True), 900, dict(crowd=0.8)
    for i in range(3): yield 'pine', 'pino', pine(70 + i, 15 + i, 2.9 - 0.2 * i, 0.36 - 0.05 * i), 860, {}
    for i, (h, r, c, lf) in enumerate(((3.2, 1.7, (0.064, 0.108, 0.028), 0.060), (2.6, 1.9, (0.056, 0.096, 0.026), 0.045), (2.2, 1.8, (0.070, 0.108, 0.030), 0.040), (3.4, 1.5, (0.060, 0.100, 0.030), 0.055), (1.6, 1.7, (0.054, 0.090, 0.024), 0.045))): yield 'bush', 'arbusto', shrub(80 + i, h, r, c, lf, 30), 430, dict(crowd=0.15)
    for i, (h, r, c, lf) in enumerate(((5.0, 1.7, (0.062, 0.108, 0.027), 0.065), (5.5, 1.5, (0.058, 0.102, 0.026), 0.060), (4.4, 1.7, (0.068, 0.110, 0.030), 0.060))): yield 'sapling', 'giovane', shrub(90 + i, h, r, c, lf, 38, tall=True), 620, dict(crowd=0.25)
    for i, n in enumerate(SPECIES): yield 'spray', n, spray(n, 100 + i), 330, dict(floor=False)
    for i in range(2):
        s = Plant(110 + i); [bough(s, (-1.25, 0.2 * k, 0.1 * k), 0.10 * k - 0.1, 0.05, 2.5 - 0.2 * abs(k), (0.038, 0.058, 0.020), (0.075, 0.060, 0.050), 0.1, 0.11) for k in (-1, 0, 1)]; yield 'spray', 'abete', s, 300, dict(floor=False, view=(0, 0.75, 0.66))
    for i, n in enumerate(('castagno', 'faggio')): yield 'top', n, broad(n, 10 + 3 * i), 560, dict(view=(0, 1, 0.0001))


GAIN = {'wood': 5.6, 'conifer_wood': 5.6, 'top': 3.4, 'spray': 3.6, 'conifer': 5.0, 'pine': 4.4}


def groves(S):
    """groups of trees in one picture, for the woods far from every road: from there a single tree is a few pixels wide"""
    out = []; rg = np.random.default_rng(7)
    for kind, name, k in (('grove', 'broad', 3), ('grove_conifer', 'conifer', 2)):
        P = [i for kd, _, i in S if kd == name]
        for j in range(k):
            w, h = 760, 400; A = Image.new('RGBA', (w, h)); n = 8 if name == 'broad' else 13; X = np.linspace(0.13, 0.87, n) + rg.normal(0, 0.02, n)
            for q in rg.permutation(n):
                i = P[rg.integers(len(P))]; z = h * (rg.uniform(0.78, 0.99) - 0.9 * max(abs(X[q] - 0.5) - 0.25, 0)); im = i.convert('RGBa').resize((max(int(i.width * z / i.height), 1), int(z)), Image.LANCZOS).convert('RGBA'); im = im if rg.random() < 0.5 else im.transpose(Image.FLIP_LEFT_RIGHT)
                L = Image.new('RGBA', (w, h)); L.paste(im, (int(np.clip(X[q] * w - im.width / 2, 0, w - im.width)), h - im.height)); A = Image.alpha_composite(A, L)
            out.append((kind, 'gruppo', A))
    return out


def main(folder=None):
    st = Studio(); S = []
    for kind, src, pl, px, kw in catalogue():
        im = develop(*st.shot(pl, px, **kw), GAIN.get(kind, 4.4)); v = np.asarray(im); m = v[..., 3] > 128; print('%-12s %-9s %4d x %4d  colour %s  cover %.2f' % (kind, src, *im.size, v[m][:, :3].mean(0).round(), m.mean()), flush=True); S.append((kind, src, im))
        if folder: os.makedirs(folder, exist_ok=True); im.save(os.path.join(folder, '%02d_%s_%s.png' % (len(S), kind, src)))
    compose(S + groves(S)); vine(st)


def vine(st):
    """2048 x 1024: above the row from the side (6 m x 2.1 m, repeats), below the same row from above (6 m x 0.8 m)"""
    pl = vine_row(); A = Image.new('RGBA', (2048, 1024)); k = 2048 / 6.0
    for y0, y1, view, g in ((0.0, 2.1, (0, 0, 1), 4.6), (-0.4, 0.4, (0, 1, 0.0001), 3.6)):
        px = int(round((y1 - y0) * k)); a = develop(*st.shot(pl, px, view=view, frame=(-3.0, 3.0, y0, y1), wrap=6.0), g).resize((2048, px)); A.paste(a, (0, 0 if y0 == 0 else 1024 - px)); v = np.asarray(a); print('vine', a.size, v[v[..., 3] > 128][:, :3].mean(0).round())
    bleed(A).save(os.path.join(APP, 'assets', 'vine_row.webp'), quality=88, method=4, exact=True, alpha_quality=100)


def bleed(A):
    """leaf colour under the transparent pixels: no dark or light halo in the mipmaps"""
    w, h = A.size; bl = lambda k, r: np.asarray(A.convert('RGBa').resize((w // k, h // k), Image.BOX).filter(ImageFilter.GaussianBlur(r)).resize((w // 8, h // 8), Image.BILINEAR)).astype(np.float32); s, f = bl(8, 3), bl(64, 4); s = np.where(s[..., 3:] > 2, s, f)
    bg = Image.fromarray(np.clip(s[..., :3] * 255 / np.maximum(s[..., 3:], 1), 0, 255).astype(np.uint8)).resize((w, h), Image.BILINEAR); al = A.getchannel('A'); bg.paste(A.convert('RGB'), mask=al.point(lambda v: 255 if v > 60 else 0)); bg.putalpha(al); return bg


def compose(S):
    """everything on one sheet at the largest scale at which it fits"""
    for scale in np.arange(1.15, 0.3, -0.01):
        x = y = rh = 0; pos = []; sz = [(int(i.width * scale), int(i.height * scale)) for _, _, i in S]
        for q in sorted(range(len(S)), key=lambda q: -sz[q][1]):
            w, h = sz[q]
            if x + w + 16 > W: x = 0; y += rh + 16; rh = 0
            pos.append((q, x + 8, y + 8, w, h)); x += w + 16; rh = max(rh, h)
        if y + rh + 16 <= H: break
    A = Image.new('RGBA', (W, H)); out = []
    for q, x, y, w, h in sorted(pos):
        kind, src, im = S[q]; A.paste(im.convert('RGBa').resize((w, h), Image.LANCZOS).convert('RGBA'), (x, y)); out.append(dict(kind=kind, src=src, asp=round(w / h, 4), uv=[x / W, y / H, (x + w) / W, (y + h) / H]))
    o = os.path.join(APP, 'assets'); bleed(A).save(os.path.join(o, 'tree_atlas.webp'), quality=86, method=4, exact=True, alpha_quality=100)
    with open(os.path.join(o, 'tree_atlas.json'), 'w') as f: json.dump(out, f, indent=1)
    print(len(out), 'sprites, scale %.2f' % scale)


if __name__ == '__main__': main(*sys.argv[1:2])
