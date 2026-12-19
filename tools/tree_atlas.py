"""Cut tree sprites out of Kunos tree atlases (local install, personal use) and pack them into one atlas."""
import json, numpy as np, os
from PIL import Image
from scipy.ndimage import label, binary_dilation, find_objects
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WORK as ROOT
SRC = [('imola__trees_new2', 'mixed'), ('ks_red_bull_ring__trees4', 'forest'), ('mugello__trees_new', 'forest')]
sprites = []
for name, group in SRC:
    im = np.asarray(Image.open(os.path.join(ROOT, 'data', 'kunos_trees', name + '.png')).convert('RGBA'))
    m = binary_dilation(im[..., 3] > 30, iterations=2)
    lab, n = label(m)
    for k, sl in enumerate(find_objects(lab)):
        h = sl[0].stop - sl[0].start; w = sl[1].stop - sl[1].start
        if h * w < 0.004 * im.shape[0] * im.shape[1] or h < 120: continue
        crop = im[sl].copy(); crop[lab[sl] != k + 1, 3] = 0
        asp = w / h
        kind = 'cypress' if asp < 0.30 else ('poplar' if asp < 0.55 else 'broad')
        if group == 'forest' and kind != 'broad': continue      # stacked pair in the RBR atlas
        sprites.append(dict(src=name, group=group, kind=kind, img=crop, asp=asp))
# dedupe identical sprites (atlases share trees)
uniq = []
for s in sprites:
    sm = np.asarray(Image.fromarray(s['img']).resize((16, 32)))[..., :3].astype(int)
    if any(np.abs(sm - u['_sig']).mean() < 6 for u in uniq): continue
    s['_sig'] = sm; uniq.append(s)
# shelf packing into 4096 x 2048
W, H = 4096, 2048
atlas = Image.new('RGBA', (W, H), (0, 0, 0, 0))
uniq.sort(key=lambda s: -s['img'].shape[0])
x = y = 0; row_h = 0; out = []
for s in uniq:
    im = Image.fromarray(s['img']); h, w = s['img'].shape[:2]
    sc = min(1.0, 900 / h); im = im.resize((max(1, int(w * sc)), max(1, int(h * sc))), Image.LANCZOS)
    w, h = im.size
    if x + w + 8 > W: x = 0; y += row_h + 8; row_h = 0
    if y + h > H: print('atlas full, skipping'); continue
    atlas.paste(im, (x + 4, y + 4)); out.append(dict(kind=s['kind'], group=s['group'], src=s['src'], asp=s['asp'],
               uv=[(x + 4) / W, (y + 4) / H, (x + 4 + w) / W, (y + 4 + h) / H]))
    x += w + 8; row_h = max(row_h, h)
a = np.asarray(atlas).copy()
from PIL import ImageFilter
rgb = Image.fromarray(a[..., :3]).filter(ImageFilter.MaxFilter(7)); mm = a[..., 3] < 10; a[mm, :3] = np.asarray(rgb)[mm]
Image.fromarray(a).save(os.path.join(ROOT, 'data', 'tree_atlas.png'))
json.dump(out, open(os.path.join(ROOT, 'data', 'tree_atlas.json'), 'w'), indent=1)
for o in out: print(o['kind'], o['group'], o['src'], round(o['asp'], 2))
bg = Image.new('RGBA', atlas.size, (170, 190, 210, 255)); bg.alpha_composite(atlas); bg.convert('RGB').resize((2048, 1024)).save(os.path.join(ROOT, 'build', 'tree_atlas_preview.png'))
