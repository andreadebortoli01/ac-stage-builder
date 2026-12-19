"""kn5 -> OBJ+MTL+PNG textures. usage: src.kn5 out.obj [skin_dir] [skip,names] [diffuse_override mat=tex;...]"""
import sys, os, io, numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__)); import kn5
src, dst = sys.argv[1], sys.argv[2]
skin = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None
skip = [s for s in (sys.argv[4].split(',') if len(sys.argv) > 4 else []) if s]
ovr = dict(x.split('=') for x in sys.argv[5].split(';')) if len(sys.argv) > 5 and sys.argv[5] else {}
k = kn5.read(src, with_geo=True, with_tex=True)
odir = os.path.dirname(os.path.abspath(dst)); tdir = os.path.join(odir, 'tex'); os.makedirs(tdir, exist_ok=True)
texdata = dict(k['tex'])
if skin:
    for f in os.listdir(skin):
        if f.lower().endswith(('.dds', '.png', '.jpg')): texdata[f] = open(os.path.join(skin, f), 'rb').read()
done = {}
def png(name):
    if name in done: return done[name]
    try:
        im = Image.open(io.BytesIO(texdata[name])); im.load()
        if max(im.size) > 2048: im = im.resize((im.size[0] // 2, im.size[1] // 2))
        out = os.path.splitext(name)[0].replace(' ', '_') + '.png'; im.save(os.path.join(tdir, out)); done[name] = 'tex/' + out
    except Exception as e:
        print('tex fail', name, e); done[name] = None
    return done[name]
base = os.path.splitext(dst)[0]
with open(base + '.mtl', 'w') as f:
    for m in k['mats']:
        t = ovr.get(m['name'], m['tex'].get('txDiffuse'))
        p = png(t) if t in texdata else None
        nm = m['name'].replace(' ', '_')
        f.write('newmtl %s\nKd 1 1 1\n' % nm)
        if p: f.write('map_Kd %s\n' % p)
        if (m['at'] or m['blend'] == 1) and p: f.write('map_d %s\n' % p)
        elif m['blend'] == 1: f.write('d 0.5\n')
        f.write('\n')
off = 1
with open(dst, 'w') as f:
    f.write('mtllib %s\n' % os.path.basename(base + '.mtl'))
    for n, W, d in kn5.walk(k['root']):
        if n['cls'] != 2 or any(s in n['name'] for s in skip): continue
        v = n['v']; P = (np.c_[v[:, :3], np.ones(len(v))] @ W)[:, :3]; N = v[:, 3:6] @ W[:3, :3]
        f.write('o %s\nusemtl %s\n' % (n['name'].replace(' ', '_'), k['mats'][n['mat']]['name'].replace(' ', '_')))
        f.write(''.join('v %.4f %.4f %.4f\n' % tuple(p) for p in P))
        f.write(''.join('vn %.4f %.4f %.4f\n' % tuple(q) for q in N))
        f.write(''.join('vt %.5f %.5f\n' % (t[0], 1 - t[1]) for t in v[:, 6:8]))
        t = n['idx'].reshape(-1, 3).astype(int) + off
        f.write(''.join('f %d/%d/%d %d/%d/%d %d/%d/%d\n' % (a, a, a, b, b, b, c, c, c) for a, b, c in t))
        off += len(v)
print('wrote', dst)
