"""Extract tree atlases from the Kunos tracks of YOUR Assetto Corsa install into data/kunos_trees/ (personal use only,
never redistribute), then run tools/tree_atlas.py to pack data/tree_atlas.png used by the track builder."""
import os, io, sys, glob
from PIL import Image
sys.path.insert(0, os.path.dirname(__file__)); import kn5
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WORK as ROOT
AC = os.environ.get('AC_ROOT', 'C:/Program Files (x86)/Steam/steamapps/common/assettocorsa') + '/content/tracks/'
OUT = os.path.join(ROOT, 'data', 'kunos_trees'); os.makedirs(OUT, exist_ok=True)
WANT = {'imola': 'trees_new2.dds', 'ks_red_bull_ring': 'trees4.dds', 'mugello': 'trees_new.dds'}
for trk, tex in WANT.items():
    for f in sorted(glob.glob(AC + trk + '/*.kn5')):
        if os.path.getsize(f) > 600e6: continue
        k = kn5.read(f, with_tex=True); t = dict(k['tex'])
        if tex in t:
            Image.open(io.BytesIO(t[tex])).convert('RGBA').save(os.path.join(OUT, '%s__%s.png' % (trk, os.path.splitext(tex)[0])))
            print('ok', trk, tex); break
