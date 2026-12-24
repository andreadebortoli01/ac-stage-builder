"""Photo textures (CC0, ambientCG.com) for ground, asphalt, gravel, rock and walls.

Downloaded once into <work>/data/textures/<AssetId>/ (colour + DirectX normal map, 1K) and reused by every build.
Offline or on any error the builder keeps its procedural textures, so a build never fails because of this.
usage: python tools/textures.py      -> download / check all of them
"""
import os, io, sys, zipfile
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import WORK

ASSETS = {            # slot -> ambientCG asset id (all CC0)
    'asphalt': 'Asphalt031',
    'grass': 'Grass004',
    'lawn': 'Grass001',
    'ground': 'Ground037',
    'gravel': 'Gravel043',
    'rock': 'Rock030',
    'plaster': 'Plaster002',
    'stonewall': 'Bricks096',
    'concrete': 'Concrete034',
}
CACHE = os.path.join(WORK, 'data', 'textures')
UA = {'User-Agent': 'ACStageBuilder/1.3.0'}
_mem = {}


def _paths(aid):
    d = os.path.join(CACHE, aid)
    return d, os.path.join(d, 'color.png'), os.path.join(d, 'normal.png')


def fetch(slot):
    """download the asset of a slot if missing; True when it is on disk"""
    aid = ASSETS[slot]; d, pc, pn = _paths(aid)
    if os.path.exists(pc) and os.path.exists(pn): return True
    try:
        import requests
        r = requests.get('https://ambientcg.com/get', params={'file': '%s_1K-JPG.zip' % aid}, headers=UA, timeout=120)
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        names = z.namelist()
        col = next(n for n in names if n.endswith('_Color.jpg') and '/' not in n)
        nrm = next(n for n in names if n.endswith('_NormalDX.jpg') and '/' not in n)
        os.makedirs(d, exist_ok=True)
        for src, dst in ((col, pc), (nrm, pn)):
            im = Image.open(io.BytesIO(z.read(src))).convert('RGB')
            if max(im.size) > 4096: raise ValueError('unexpected image size')
            im.save(dst)
        open(os.path.join(d, 'LICENSE.txt'), 'w', encoding='utf8').write(
            '%s from ambientCG.com, CC0 1.0 Universal (public domain)\n' % aid)
        print('texture %s: downloaded %s' % (slot, aid))
        return True
    except Exception as e:
        print('texture %s: not available (%s), procedural texture kept' % (slot, e))
        return False


def load(slot, kind='color'):
    """float32 HxWx3 (0..255) or None"""
    key = (slot, kind)
    if key not in _mem:
        _mem[key] = None
        if slot in ASSETS and fetch(slot):
            _, pc, pn = _paths(ASSETS[slot])
            _mem[key] = np.asarray(Image.open(pc if kind == 'color' else pn).convert('RGB'), np.float32)
    return _mem[key]


def tiled(img, size, reps):
    """repeat a seamless photo reps=(across, along) times into an image of size=(w, h)"""
    w, h = size; rx, ry = reps
    t = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((w // rx, h // ry), Image.LANCZOS), np.float32)
    out = np.tile(t, (ry, rx, 1))
    return np.pad(out, ((0, h - out.shape[0]), (0, w - out.shape[1]), (0, 0)), mode='wrap')


def detail(slot, size, reps, strength=1.0):
    """multiplicative detail (mean 1) from the photo, to lay over a procedural colour image; None if unavailable"""
    ph = load(slot)
    if ph is None: return None
    t = tiled(ph, size, reps)
    ratio = t / np.maximum(t.mean((0, 1)), 1.0)
    if slot == 'asphalt':            # the photo repeats every 3 m: without its large stains nobody notices
        from scipy.ndimage import gaussian_filter
        g = gaussian_filter(ratio.mean(2), size[0] / reps[0] / 16, mode='wrap'); ratio = ratio / g[..., None] ** 0.9
    return 1.0 + (ratio - 1.0) * strength


def normal(slot, size, reps, strength=1.0):
    """uint8 RGB normal map (DirectX) tiled like detail(); strength scales the bumps; None if unavailable"""
    n = load(slot, 'normal')
    if n is None: return None
    t = tiled(n, size, reps) / 127.5 - 1.0
    t[..., :2] *= strength
    t /= np.maximum(np.linalg.norm(t, axis=2, keepdims=True), 1e-6)
    return np.clip((t + 1.0) * 127.5, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    for s in ASSETS: fetch(s)
