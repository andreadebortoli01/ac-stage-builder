"""Download everything a stage needs into data/stages/<id>/ :
OSM (roads, buildings, landuse), TINITALY 10 m DTM, wide-area DEM (horizon), Sentinel-2 cloudless mosaic.
usage: python tools/stage_data.py stages/<id>.json"""
import sys, os, json, math, time, io, glob
import numpy as np, requests
import xml.etree.ElementTree as ET
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WORK as ROOT
UA = {'User-Agent': 'ac-track-builder/1.0'}


def bbox_of(cfg, margin_m):
    pts = [p for p in cfg['waypoints']] + [cfg['finish']] + ([cfg['start']] if cfg.get('start') else [])
    la = [p[0] for p in pts]; lo = [p[1] for p in pts]
    c = math.cos(math.radians(np.mean(la)))
    return (min(la) - margin_m / 110574, max(la) + margin_m / 110574,
            min(lo) - margin_m / (111320 * c), max(lo) + margin_m / (111320 * c))


def _osm_box(box, nodes, ways, depth=0):
    """download one bbox; split in four when the API says it is too big"""
    for attempt in range(6):
        try:
            r = requests.get('https://api.openstreetmap.org/api/0.6/map', params={'bbox': ','.join('%.6f' % v for v in box)}, headers=UA, timeout=180)
        except Exception as e:
            print('  retry (%s)' % e, flush=True); time.sleep(5 * (attempt + 1)); continue
        if r.status_code == 200 and r.content.lstrip().startswith(b'<'):
            break
        if r.status_code == 400 and depth < 4:          # "You requested too many nodes"
            lo0, la0, lo1, la1 = box; lom, lam = (lo0 + lo1) / 2, (la0 + la1) / 2
            for b in ((lo0, la0, lom, lam), (lom, la0, lo1, lam), (lo0, lam, lom, la1), (lom, lam, lo1, la1)):
                _osm_box(b, nodes, ways, depth + 1)
            return
        print('  OSM %d: %s - retry' % (r.status_code, r.text[:80].strip()), flush=True)
        time.sleep(10 * (attempt + 1))
    else:
        raise SystemExit('OSM API non risponde per il riquadro %s' % (box,))
    root = ET.fromstring(r.content)
    for n in root.iter('node'): nodes[n.get('id')] = (float(n.get('lat')), float(n.get('lon')))
    for w in root.iter('way'):
        tags = {t.get('k'): t.get('v') for t in w.iter('tag')}
        if 'highway' in tags or 'building' in tags or 'landuse' in tags or 'natural' in tags:
            ways[w.get('id')] = {'nodes': [int(nd.get('ref')) for nd in w.iter('nd')], 'tags': tags}


def fetch_osm(D, bb):
    out = os.path.join(D, 'osm_all.json')
    if os.path.exists(out): print('osm: cached'); return
    la0, la1, lo0, lo1 = bb; step = 0.02
    nodes = {}; ways = {}
    tiles = [(lo, la, min(lo + step, lo1), min(la + step, la1)) for la in np.arange(la0, la1, step) for lo in np.arange(lo0, lo1, step)]
    for k, box in enumerate(tiles):
        _osm_box(box, nodes, ways)
        print('  OSM %d/%d: %d nodi, %d elementi' % (k + 1, len(tiles), len(nodes), len(ways)), flush=True)
    json.dump({'nodes': nodes, 'ways': ways}, open(out, 'w'))

def fetch_tinitaly(D, bb):
    out = os.path.join(D, 'tinitaly.npz')
    if os.path.exists(out): print('tinitaly: cached'); return
    import tifffile
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 32632, always_xy=True)
    la0, la1, lo0, lo1 = bb
    xs, ys = tr.transform([lo0, lo1, lo0, lo1], [la0, la0, la1, la1])
    e0, e1 = min(xs) // 10 * 10, max(xs) // 10 * 10 + 10; n0, n1 = min(ys) // 10 * 10, max(ys) // 10 * 10 + 10
    url = ('https://tinitaly.pi.ingv.it/TINItaly_1_1/wcs?service=WCS&version=2.0.1&request=GetCoverage'
           '&coverageId=TINItaly_1_1__tinitaly_dem&format=image/tiff&subset=E(%d,%d)&subset=N(%d,%d)' % (e0, e1, n0, n1))
    r = requests.get(url, headers=UA, timeout=300)
    a = tifffile.imread(io.BytesIO(r.content))
    assert a.shape == (int((n1 - n0) / 10), int((e1 - e0) / 10)), a.shape
    np.savez(out, Z=a, E0=e0, N1=n1, res=10.0)
    print('tinitaly', a.shape, float(np.nanmin(a)), float(np.nanmax(a)))


def fetch_far(D, center):
    out = os.path.join(D, 'far.npz')
    if os.path.exists(out): print('far: cached'); return
    la_c, lo_c = center
    mx = 111320 * math.cos(math.radians(la_c)); my = 110574
    R, step = 18000, 450; n = int(2 * R / step) + 1
    la = la_c + (np.arange(n) * step - R) / my; lo = lo_c + (np.arange(n) * step - R) / mx
    pts = [(j, i) for j in range(n) for i in range(n)]; Z = np.zeros((n, n))
    for k in range(0, len(pts), 100):
        ch = pts[k:k + 100]
        for a in range(6):
            try:
                res = requests.get('https://api.opentopodata.org/v1/eudem25m', params={'locations': '|'.join('%.5f,%.5f' % (la[j], lo[i]) for j, i in ch)}, headers=UA, timeout=60).json()['results']; break
            except Exception as e:
                print('  retry', e); time.sleep(5)
        for (j, i), x in zip(ch, res): Z[j, i] = x['elevation'] if x['elevation'] is not None else 0
        time.sleep(1.05)
        if k % 1000 == 0: print('  far dem %d/%d' % (k, len(pts)), flush=True)
    np.savez(out, Z=Z, lats=la, lons=lo); print('far dem', Z.min(), Z.max())


def fetch_s2(D):
    out = os.path.join(D, 's2_mosaic.jpg')
    if os.path.exists(out): print('s2: cached'); return
    f = np.load(os.path.join(D, 'far.npz')); la, lo = f['lats'], f['lons']; z = 13
    def tile(lat, lon):
        n = 2 ** z; return (lon + 180) / 360 * n, (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    x0, y0 = tile(la.max(), lo.min()); x1, y1 = tile(la.min(), lo.max())
    tx = range(int(x0), int(x1) + 1); ty = range(int(y0), int(y1) + 1)
    W = Image.new('RGB', (256 * len(tx), 256 * len(ty)))
    cache = os.path.join(ROOT, 'data', 's2'); os.makedirs(cache, exist_ok=True)
    for j, y in enumerate(ty):
        for i, x in enumerate(tx):
            p = os.path.join(cache, '%d_%d_%d.jpg' % (z, x, y))
            if not os.path.exists(p):
                r = requests.get('https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2020_3857/default/GoogleMapsCompatible/%d/%d/%d.jpg' % (z, y, x), headers=UA, timeout=60)
                open(p, 'wb').write(r.content)
            W.paste(Image.open(p).convert('RGB'), (i * 256, j * 256))
    W.save(out, quality=92)
    json.dump({'z': z, 'x0': int(x0), 'y0': int(y0), 'nx': len(tx), 'ny': len(ty)}, open(os.path.join(D, 's2_mosaic.json'), 'w'))
    print('s2 mosaic', W.size)


def main(cfg_path):
    cfg = json.load(open(cfg_path, encoding='utf8'))
    D = os.path.join(ROOT, 'data', 'stages', cfg['id']); os.makedirs(D, exist_ok=True)
    bb = bbox_of(cfg, cfg.get('margin_m', 1800))
    meta_p = os.path.join(D, 'meta.json')
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    meta.setdefault('dem_bbox', list(bb))
    meta.setdefault('origin', [(bb[0] + bb[1]) / 2, (bb[2] + bb[3]) / 2])
    json.dump(meta, open(meta_p, 'w'), indent=1)
    print('bbox', [round(v, 4) for v in meta['dem_bbox']])
    fetch_osm(D, meta['dem_bbox'])
    fetch_tinitaly(D, meta['dem_bbox'])
    fetch_far(D, meta['origin'])
    fetch_s2(D)
    print('data ready ->', D)


if __name__ == '__main__':
    main(sys.argv[1])
