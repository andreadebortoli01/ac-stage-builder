"""Makes a built .kn5 cheaper to draw, without touching what it looks like from the road: neighbouring pieces of the same material become
one (fewer draw calls, which is what an open world costs most), flat things cast no shadow, what cannot be seen from far away is not drawn there.
usage: python tools/lighten.py <file.kn5> [out.kn5]          (build_track.py does it by itself)"""
import sys, os, re, struct, mmap, numpy as np

#      name                                        drawn up to (m, from its edge)      casts a shadow (None = as it was)
RULES = ((r'GRASS_UNDER|SIDE_SKIRT', 350, 0), (r'HOUSE_\d', 1500, None), (r'VINES', 700, 0), (r'CROPTOP', 1200, 0), (r'CROP', 700, None), (r'TREES', 2000, None), (r'TREETOPS', 1200, 0), (r'\d+(ROAD|DIRT|GRASS|PAVE_YARD)', 0, 0), (r'GRASS_FILL|FAR_TERRAIN|COURSE_LINES', 0, 0))
CELL = 450.0; MAXV = 60000
BIG = 6000          # pieces: over this it is a very large open world, and its ground, always all drawn, is joined in squares twice as wide


def lighten(path, out=None, cell=CELL):
    with open(path, 'rb') as f: b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)          # read and written piece by piece: the whole file (over 1 GB in an open world) is never in memory
    p = 6; I = lambda: struct.unpack_from('<i', b, p)[0]
    def i4():
        nonlocal p
        v = I(); p += 4; return v
    def skip(n):
        nonlocal p
        p += n
    def s():
        nonlocal p
        n = i4(); v = b[p:p + n]; p += n; return v
    assert b[:6] == b'sc6969'
    if i4() > 5: skip(4)
    for _ in range(i4()): skip(4); s(); skip(i4())
    for _ in range(i4()):
        s(); s(); skip(6)
        for _ in range(i4()): s(); skip(40)
        for _ in range(i4()): s(); skip(4); s()
    head = p; assert i4() == 1; s(); cnt_at = p; n = i4(); skip(65); first = p; L = []          # the root, and everything right under it
    for _ in range(n):
        a = p; cls = i4(); name = s().decode('utf8'); kids = i4(); act = b[p]; skip(1)
        if cls != 2 or kids:
            assert cls == 1; skip(64); lvl = kids          # a dummy (start, pits...): copied as it is
            assert not lvl, 'nested nodes'; L.append((name, b[a:p])); continue
        fl = b[p:p + 3]; skip(3); nv = i4(); V = np.frombuffer(b, '<f4', nv * 11, p).reshape(nv, 11); skip(nv * 44); ni = i4(); X = np.frombuffer(b, '<u2', ni, p); skip(ni * 2)
        mat, layer, li, lo, cx, cy, cz, r = struct.unpack_from('<ii6f', b, p); skip(32); ren = b[p]; skip(1)
        L.append((name, dict(act=act, fl=list(fl), V=V, X=X, mat=mat, layer=layer, li=li, lo=lo, c=(cx, cy, cz), r=r, ren=ren)))
    assert p == len(b), 'something after the last node'; G = {}; O = []; wide = len(L) > BIG; plain = lambda name: wide and re.match(RULES[-2][0], name) or wide and re.match(RULES[-1][0], name)
    for name, m in L:
        if isinstance(m, dict) and m['ren']:
            for rx, far, sh in RULES:
                if re.match(rx, name):
                    if far: m['far'] = min(far, m['lo'] or 1e9)
                    if sh is not None and 'AIFIX' not in name: m['fl'][0] = sh
                    break
        base = re.sub(r'(_\d+)+$', '', name)
        if not isinstance(m, dict) or not m['ren'] or m['fl'][2] or 0 < m['lo'] < 400 or len(m['V']) > 20000 or m['r'] > 500 or name == base or 'AIFIX' in name: O.append([(name, m)]); continue
        u = 2 * cell if plain(name) else cell; g = G.setdefault((base, m['mat'], m['layer'], m['act'], tuple(m['fl']), m.get('far'), m['lo'], int(m['c'][0] // u), int(m['c'][2] // u)), [])
        if not g or sum(len(q['V']) for _, q in g[-1]) + len(m['V']) > MAXV: g.append([]); O.append(g[-1])
        g[-1].append((name, m))
    tmp = (out or path) + '.tmp'; f = open(tmp, 'wb', 1 << 20); f.write(b[:cnt_at] + struct.pack('<i', len(O)) + b[cnt_at + 4:first])
    for g in O:
        name, m = g[0]
        if not isinstance(m, dict): f.write(m); continue
        V = np.concatenate([q['V'] for _, q in g]); X = np.concatenate([q['X'].astype(np.int64) + o for (_, q), o in zip(g, np.cumsum([0] + [len(q['V']) for _, q in g[:-1]]))]); P = V[:, :3]
        if len(g) > 1: c = (P.min(0) + P.max(0)) / 2; r = float(np.linalg.norm(P - c, axis=1).max())
        else: c, r = m['c'], m['r']
        e = name.encode('utf8'); lo = m['far'] + r if 'far' in m else m['lo']
        f.write(struct.pack('<i', 2) + struct.pack('<i', len(e)) + e + struct.pack('<iB', 0, m['act']) + bytes(m['fl']) + struct.pack('<i', len(V)) + V.tobytes() + struct.pack('<i', len(X)) + X.astype('<u2').tobytes()
                + struct.pack('<ii6f', m['mat'], m['layer'], m['li'], lo, *c, r) + bytes([m['ren']]))
    f.close(); n = len(L), len(O); L = O = G = g = m = V = X = P = None; b.close(); os.replace(tmp, out or path)
    print('lighter to draw: %d pieces -> %d' % n); return n


if __name__ == '__main__': lighten(*sys.argv[1:3])
