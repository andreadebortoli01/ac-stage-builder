"""Download everything a stage needs into data/stages/<id>/ :
OSM (roads, buildings, landuse), TINITALY 10 m DTM, wide-area DEM (horizon), Sentinel-2 cloudless mosaic.
usage: python tools/stage_data.py stages/<id>.json"""
import threading
import sys, os, json, math, time, io, glob
import numpy as np, requests
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WORK as ROOT
UA = {'User-Agent': 'ACStageBuilder/1.5.0'}          # the services ask for a name of its own


_NET = threading.local()


def net_get(url, **kw):
    """requests.get that tries again when a server drops the connection or is busy (5 times, waiting longer and longer)"""
    s_ = getattr(_NET, 's', None)
    if s_ is None:
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        s_ = _NET.s = requests.Session(); s_.mount('https://', HTTPAdapter(max_retries=Retry(total=5, connect=5, read=5, backoff_factor=1.5, status_forcelist=(429, 500, 502, 503, 504), raise_on_status=False)))
    for k in range(4):                    # (the retries above do not cover an answer cut off half way)
        try: return s_.get(url, **kw)
        except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError):
            if k == 3: raise
            time.sleep(3 * (k + 1))


def bbox_of(cfg, margin_m):
    pts = [p for p in cfg['waypoints']] + [cfg['finish']] + ([cfg['start']] if cfg.get('start') else [])
    la = [p[0] for p in pts]; lo = [p[1] for p in pts]
    c = math.cos(math.radians(np.mean(la)))
    return (min(la) - margin_m / 110574, max(la) + margin_m / 110574,
            min(lo) - margin_m / (111320 * c), max(lo) + margin_m / (111320 * c))


POI_KEYS = ('highway', 'natural', 'power', 'amenity', 'man_made')        # tagged points kept for street furniture and trees


OVERPASS = 'https://overpass-api.de/api/interpreter'          # made for reading; the API of openstreetmap.org is only for editing the map


def overpass(query, timeout=180, tries=6, wait=30):
    """answer of an Overpass query (its elements); waits and tries again while the server is busy"""
    for attempt in range(tries):
        try:
            r = requests.post(OVERPASS, data={'data': '[out:json][timeout:%d][maxsize:1073741824];%s' % (timeout, query)}, headers=UA, timeout=timeout + wait)
            if r.status_code == 200:
                d = r.json()
                if 'error' not in d.get('remark', ''): return d['elements']
                err = d['remark'][:100]
            else: err = 'HTTP %d' % r.status_code
        except (requests.RequestException, ValueError) as e: err = str(e)[:100]
        if attempt < tries - 1: print('  OSM: %s - retry' % err, flush=True); time.sleep(10 * (attempt + 1))
    raise SystemExit('Overpass (OpenStreetMap) non risponde: %s' % err)


def fetch_osm(D, bb):
    out = os.path.join(D, 'osm_all.json'); old = os.path.exists(out)
    if old:
        with open(out) as f:
            if 'poi' in json.load(f): print('osm: cached'); return
        print('osm: file of an older version (no signs, lamps, barriers), downloading again')
    la0, la1, lo0, lo1 = bb; nodes = {}; ways = {}; poi = {}
    n = max(1, math.ceil((la1 - la0) * (lo1 - lo0) / 0.006)); cuts = np.linspace(la0, la1, n + 1)          # strips of about 50 km2, one after the other
    for k in range(n):
        box = '%.6f,%.6f,%.6f,%.6f' % (cuts[k], lo0, cuts[k + 1], lo1)
        q = '(%s);(._;>;);out body qt;' % ''.join(['way["%s"](%s);' % (t, box) for t in ('highway', 'building', 'landuse', 'natural', 'barrier', 'power')] + ['node["%s"](%s);' % (t, box) for t in POI_KEYS])
        part = os.path.join(D, 'osm_part_%d_%d_%s.json' % (k + 1, n, box.replace(',', '_')))          # kept until the map is complete: a busy server costs one strip, not all of them
        try:
            if os.path.exists(part): el = json.load(open(part, encoding='utf8'))
            else:
                el = overpass(q)
                with open(part + '.tmp', 'w', encoding='utf8') as f: json.dump(el, f)
                os.replace(part + '.tmp', part)
        except SystemExit as e:
            if not old: raise
            print('osm: %s; going on with the file already here (no signs, lamps, barriers)' % e); return
        for e in el:
            tags = e.get('tags', {})
            if e['type'] == 'node':
                nodes[str(e['id'])] = (e['lat'], e['lon'])
                if any(t in tags for t in POI_KEYS): poi[str(e['id'])] = tags
            elif e['type'] == 'way': ways[str(e['id'])] = {'nodes': e['nodes'], 'tags': tags}
        print('  OSM %d/%d: %d nodi, %d elementi' % (k + 1, n, len(nodes), len(ways)), flush=True)
    with open(out, 'w') as f: json.dump({'nodes': nodes, 'ways': ways, 'poi': poi}, f)
    for f in glob.glob(os.path.join(D, 'osm_part_*')): os.remove(f)


def fetch_osm_extra(D, bb):
    """osm_extra.json: railways, and the outlines of the buildings mapped as relations (id "r<relation>_<n>", in the form of closed ways)"""
    out = os.path.join(D, 'osm_extra.json')
    if os.path.exists(out): print('osm extra: cached'); return
    box = '%.6f,%.6f,%.6f,%.6f' % (bb[0], bb[2], bb[1], bb[3])
    try: el = overpass('(way["railway"~"^(rail|narrow_gauge|light_rail)$"](%s);node["railway"="level_crossing"](%s);relation["building"](%s););out body geom qt;' % (box, box, box), tries=4)
    except SystemExit as e: print('osm extra: %s; going on without railways and buildings with a courtyard' % e); return
    nodes = {}; ways = {}; poi = {}
    for e in el:
        tags = e.get('tags', {})
        if e['type'] == 'node': nodes[str(e['id'])] = (e['lat'], e['lon']); poi[str(e['id'])] = tags
        elif e['type'] == 'way': nodes.update({str(n): (g['lat'], g['lon']) for n, g in zip(e['nodes'], e['geometry'])}); ways[str(e['id'])] = {'nodes': e['nodes'], 'tags': tags}
        elif e['type'] == 'relation':
            seg = [[(g['lat'], g['lon']) for g in m['geometry'] if g] for m in e.get('members', []) if m['type'] == 'way' and m.get('role') in ('outer', 'outline', '') and m.get('geometry')]
            k = 0
            while seg:                   # the outer ring may come in pieces
                r = seg.pop(0)
                while r[0] != r[-1]:
                    j = next((j for j, s in enumerate(seg) if r[-1] in (s[0], s[-1])), None)
                    if j is None: break
                    s = seg.pop(j); r = r + (s[1:] if s[0] == r[-1] else s[-2::-1])
                if len(r) < 4 or r[0] != r[-1]: continue
                n = ['r%d_%d_%d' % (e['id'], k, i) for i in range(len(r) - 1)]; nodes.update(zip(n, r)); ways['%d%02d' % (10 ** 12 + e['id'], k)] = {'nodes': n + n[:1], 'tags': {a: b for a, b in tags.items() if a != 'type'}}; k += 1
    with open(out, 'w', encoding='utf8') as f: json.dump({'nodes': nodes, 'ways': ways, 'poi': poi}, f)
    print('osm extra: %d railway lines, %d buildings from relations' % (sum('railway' in w['tags'] for w in ways.values()), sum('building' in w['tags'] for w in ways.values())))


def fetch_osm_parking(D, bb):
    """osm_parking.json: outlines of the car parks; without it only the aisles between the bays are known"""
    out = os.path.join(D, 'osm_parking.json')
    if os.path.exists(out): print('osm parking: cached'); return
    try: el = overpass('way["amenity"="parking"](%.6f,%.6f,%.6f,%.6f);out body geom qt;' % (bb[0], bb[2], bb[1], bb[3]), tries=2)
    except SystemExit as e: print('osm parking: %s; going on without the areas' % e); return
    el = [e for e in el if e['type'] == 'way' and e.get('geometry')]; nodes = {str(n): (g['lat'], g['lon']) for e in el for n, g in zip(e['nodes'], e['geometry']) if g}
    with open(out, 'w', encoding='utf8') as f: json.dump({'nodes': nodes, 'ways': {str(e['id']): {'nodes': e['nodes'], 'tags': e.get('tags', {})} for e in el}}, f)
    print('osm parking: %d areas' % len(el))


VENETO = (44.79, 46.69, 10.62, 13.11)


def fetch_uses(D, bb):
    """uses.json: what every building is used for, from the regional map (Veneto only: "Edifici del Veneto", IODL 2.0). OpenStreetMap often says
    just "yes", and a big block of flats is then easily taken for a shed. [[use, [lon, lat, lon, lat ...]], ...]"""
    out = os.path.join(D, 'uses.json')
    if os.path.exists(out): print('building uses: cached'); return
    if bb[1] < VENETO[0] or bb[0] > VENETO[1] or bb[3] < VENETO[2] or bb[2] > VENETO[3]: return
    from concurrent.futures import ThreadPoolExecutor
    n, m = (max(1, math.ceil((bb[i + 1] - bb[i]) / 0.02)) for i in (0, 2)); seen = {}
    def piece(q):
        i, j = q; la = [bb[0] + (bb[1] - bb[0]) * (i + k) / n for k in (0, 1)]; lo = [bb[2] + (bb[3] - bb[2]) * (j + k) / m for k in (0, 1)]
        r = net_get('https://idt2-geoserver.regione.veneto.it/geoserver/ows', params=dict(service='WFS', version='2.0.0', request='GetFeature', outputFormat='application/json', srsName='EPSG:4326', typeNames='rv:edifici_veneto_feb2022',
                    count=20000, bbox='%.5f,%.5f,%.5f,%.5f,urn:ogc:def:crs:EPSG::4326' % (la[0], lo[0], la[1], lo[1])), headers=UA, timeout=180)
        r.raise_for_status(); return r.json()['features']
    try:
        with ThreadPoolExecutor(3) as ex:
            for F in ex.map(piece, [(i, j) for i in range(n) for j in range(m)]):
                for f in F: seen[f['properties']['classid']] = f
    except (requests.RequestException, ValueError, KeyError) as e: print('building uses: the regional map does not answer (%s); going on without it' % str(e)[:80]); return
    L = [[f['properties'].get('edi_uso') or '', [round(v, 6) for c in g[0] for v in c[:2]]] for f in seen.values() if f.get('geometry') for g in f['geometry']['coordinates']]
    with open(out, 'w', encoding='utf8') as f: json.dump(L, f)
    print('building uses: %d buildings in the regional map' % len(L))


def fetch_laser(D, cfg):
    """lidar.npz: heights at 1 m from a laser survey, where there is one (see lidar.py)"""
    import lidar
    try: lidar.fetch(D, cfg, os.path.join(ROOT, 'data', 'lidar_trento'), net_get, UA)
    except (requests.RequestException, ValueError, KeyError, OSError, IndexError, TypeError, AssertionError) as e: print('laser heights: the province does not answer (%s); going on with the 10 m model' % str(e)[:80])


def fetch_access(D, bb):
    """osm_access.json: farm tracks and drives that OSM does not have (Veneto only, see access.py)"""
    if bb[1] < VENETO[0] or bb[0] > VENETO[1] or bb[3] < VENETO[2] or bb[2] > VENETO[3]: return
    import access
    try: access.fetch(D, bb, os.path.join(ROOT, 'data', 'ctr_veneto'), net_get, UA)
    except (requests.RequestException, ValueError, KeyError, OSError, IndexError, TypeError) as e: print('small roads: the regional map does not answer (%s); going on without them' % str(e)[:80])


def fetch_fences(D, bb):
    """fences.json: fences, walls and hedges of the regional map (Veneto only) and the gates mapped in OpenStreetMap, see fences.py"""
    import fences
    try: fences.fetch(D, bb, os.path.join(ROOT, 'data', 'ctr_veneto'), net_get, UA, overpass, not (bb[1] < VENETO[0] or bb[0] > VENETO[1] or bb[3] < VENETO[2] or bb[2] > VENETO[3]))
    except (requests.RequestException, ValueError, KeyError, OSError, IndexError, TypeError) as e: print('fences: the regional map does not answer (%s); going on without them' % str(e)[:80])


def fetch_land(D, bb):
    """land.json: fields, limits of the crops, yards (Veneto only, see land.py)"""
    if bb[1] < VENETO[0] or bb[0] > VENETO[1] or bb[3] < VENETO[2] or bb[2] > VENETO[3]: return
    import land
    try: land.fetch(D, bb, os.path.join(ROOT, 'data', 'ctr_veneto'), net_get, UA)
    except (requests.RequestException, ValueError, KeyError, OSError, IndexError, TypeError) as e: print('fields and yards: the regional map does not answer (%s); going on with OpenStreetMap' % str(e)[:80])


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
    r = net_get(url, headers=UA, timeout=300)
    a = tifffile.imread(io.BytesIO(r.content))
    assert a.shape == (int((n1 - n0) / 10), int((e1 - e0) / 10)), a.shape
    np.savez(out, Z=a, E0=e0, N1=n1, res=10.0)
    print('tinitaly', a.shape, float(np.nanmin(a)), float(np.nanmax(a)))


GLO30 = 'https://copernicus-dem-30m.s3.amazonaws.com/{0}/{0}.tif'
FAR_R, FAR_STEP = 18000, 75          # horizon: half size and grid step (m)


def _glo30(la, lo):
    """1 x 1 degree tile of the Copernicus DEM GLO-30 (north-up), kept in data/glo30 for every stage; None = open sea"""
    import tifffile
    n = 'Copernicus_DSM_COG_10_%s%02d_00_%s%03d_00_DEM' % ('N' if la >= 0 else 'S', abs(la), 'E' if lo >= 0 else 'W', abs(lo))
    d = os.path.join(ROOT, 'data', 'glo30'); os.makedirs(d, exist_ok=True); p = os.path.join(d, n + '.tif')
    if not os.path.exists(p):
        for a in range(4):
            try:
                r = net_get(GLO30.format(n), headers=UA, timeout=300)
                if r.status_code == 404: return None
                r.raise_for_status(); break
            except requests.RequestException as e:
                if a == 3: raise
                print('  retry (%s)' % e, flush=True); time.sleep(5 * (a + 1))
        with open(p + '.part', 'wb') as f: f.write(r.content)
        os.replace(p + '.part', p); print('  horizon tile %s: %.0f MB' % (n, len(r.content) / 1e6), flush=True)
    return tifffile.imread(p)


def fetch_far(D, center):
    out = os.path.join(D, 'far.npz')
    n = 2 * FAR_R // FAR_STEP + 1
    if os.path.exists(out):
        with np.load(out) as f:
            if f['Z'].shape[0] >= n: print('far: cached'); return
        print('far: old coarse grid, downloading the 30 m one')
    from scipy.ndimage import gaussian_filter, map_coordinates
    la_c, lo_c = center
    mx = 111320 * math.cos(math.radians(la_c)); my = 110574
    la = la_c + (np.arange(n) * FAR_STEP - FAR_R) / my; lo = lo_c + (np.arange(n) * FAR_STEP - FAR_R) / mx
    a0, a1 = math.floor(la[0]), math.floor(la[-1]); o0, o1 = math.floor(lo[0]), math.floor(lo[-1])
    q = 3600; M = np.zeros(((a1 - a0 + 1) * q, (o1 - o0 + 1) * q), np.float32)          # row 0 = north edge
    for a in range(a0, a1 + 1):
        for o in range(o0, o1 + 1):
            t = _glo30(a, o)
            if t is None: continue
            assert t.shape == (q, q), t.shape           # (true up to 50 deg N)
            M[(a1 - a) * q:(a1 - a + 1) * q, (o - o0) * q:(o - o0 + 1) * q] = t
    r = (a1 + 1 - la) * q; c = (lo - o0) * q; m = 12                                   # pixel centres on whole arc-seconds
    r0, r1 = max(0, int(r.min()) - m), min(M.shape[0], int(r.max()) + m); c0, c1 = max(0, int(c.min()) - m), min(M.shape[1], int(c.max()) + m)
    W = gaussian_filter(M[r0:r1, c0:c1], (0.9, 1.1))    # anti-alias for the coarser grid, ridges stay sharp
    R, C = np.meshgrid(r - r0, c - c0, indexing='ij')
    Z = map_coordinates(W, [R, C], order=1, mode='nearest')
    np.savez(out, Z=Z.astype(np.float32), lats=la, lons=lo); print('far dem', Z.shape, float(Z.min()), float(Z.max()))


def fetch_far_photo(D):
    """Sentinel-2 at its full 10 m resolution for the mountains (far_photo.jpg). The z13 mosaic of fetch_s2 stays as it
    is: the land-cover thresholds of the builder are calibrated on it."""
    out = os.path.join(D, 'far_photo.jpg'); mp = os.path.join(D, 'far_photo.json')
    if os.path.exists(out) and os.path.exists(mp): print('far photo: cached'); return
    from concurrent.futures import ThreadPoolExecutor
    with np.load(os.path.join(D, 'far.npz')) as f: la, lo = f['lats'], f['lons']
    z = 14; n = 2 ** z; layer = 's2cloudless-2020_3857'
    ty = lambda v: (1 - math.asinh(math.tan(math.radians(v))) / math.pi) / 2 * n
    x0, x1 = int((lo.min() + 180) / 360 * n), int((lo.max() + 180) / 360 * n); y0, y1 = int(ty(la.max())), int(ty(la.min()))
    cache = os.path.join(ROOT, 'data', 's2'); os.makedirs(cache, exist_ok=True)

    def get(xy):
        p = os.path.join(cache, '%s_%d_%d_%d.jpg' % (layer, z, *xy))
        if not os.path.exists(p):
            for a in range(4):
                try:
                    r = net_get('https://tiles.maps.eox.at/wmts/1.0.0/%s/default/GoogleMapsCompatible/%d/%d/%d.jpg' % (layer, z, xy[1], xy[0]), headers=UA, timeout=60)
                    r.raise_for_status(); Image.open(io.BytesIO(r.content)).verify(); break
                except Exception:
                    if a == 3: raise
                    time.sleep(3 * (a + 1))
            with open(p + '.part', 'wb') as f: f.write(r.content)
            os.replace(p + '.part', p)
        return xy, p
    W = Image.new('RGB', (256 * (x1 - x0 + 1), 256 * (y1 - y0 + 1)))
    with ThreadPoolExecutor(6) as ex:
        for (x, y), p in ex.map(get, [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]):
            with Image.open(p) as im: W.paste(im.convert('RGB'), ((x - x0) * 256, (y - y0) * 256))
    W.save(out, quality=93)
    json.dump({'z': z, 'x0': x0, 'y0': y0, 'nx': x1 - x0 + 1, 'ny': y1 - y0 + 1}, open(mp, 'w')); print('far photo', W.size)


class _Remote(io.RawIOBase):
    """a file on a web server, read in pieces: a few MB out of a 200 MB GeoTIFF"""
    BLOCK = 1 << 18

    def __init__(self, url):
        r = requests.head(url, headers=UA, timeout=60); r.raise_for_status(); self.url, self.size, self.p, self.c = url, int(r.headers['Content-Length']), 0, {}

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.p
    def seek(self, o, w=0): self.p = o if w == 0 else self.p + o if w == 1 else self.size + o; return self.p

    def part(self, a, n):
        for k in range(4):
            try:
                r = net_get(self.url, headers={**UA, 'Range': 'bytes=%d-%d' % (a, min(self.size, a + n) - 1)}, timeout=90); r.raise_for_status()
                if r.status_code != 206: raise IOError('no partial download')
                return r.content
            except Exception:
                if k == 3: raise
                time.sleep(2 * (k + 1))

    def readinto(self, b):
        k = self.p // self.BLOCK
        if self.p >= self.size: return 0
        if k not in self.c: self.c[k] = self.part(k * self.BLOCK, self.BLOCK)
        d = self.c[k][self.p - k * self.BLOCK:][:len(b)]; b[:len(d)] = d; self.p += len(d); return len(d)


CANOPY_Z = 16            # zoom of the canopy map kept: 256 px tiles of z16 = about 1.7 m per pixel in Italy
CANOPY_MARGIN = 2500.0   # m around the detailed terrain


def fetch_canopy(D, bb):
    """height of the trees, metre by metre (canopy.npz): Meta / World Resources Institute "Canopy Height Maps v2" (CC BY 4.0),
    whole world. Used for the position and height of the trees and for the look of the mountain sides. The stage can be built
    without it (as before) when the server does not answer."""
    out = os.path.join(D, 'canopy.npz')
    if os.path.exists(out): print('canopy height: cached'); return
    import tifffile
    from concurrent.futures import ThreadPoolExecutor
    N = 256 * 2 ** CANOPY_Z; dla = CANOPY_MARGIN / 110574.0; dlo = CANOPY_MARGIN / (111320.0 * math.cos(math.radians(bb[0])))
    px = lambda lo: (lo + 180) / 360 * N; py = lambda la: (1 - math.asinh(math.tan(math.radians(la))) / math.pi) / 2 * N
    x0, x1, y0, y1 = int(px(bb[2] - dlo)), int(px(bb[3] + dlo)) + 1, int(py(bb[1] + dla)), int(py(bb[0] - dla)) + 1
    A = np.zeros((y1 - y0, x1 - x0), np.uint8); side = 16384; got = 0          # one file = one z10 tile = 16384 px at this zoom
    try:
        for ty in range(y0 // side, (y1 - 1) // side + 1):
            for tx in range(x0 // side, (x1 - 1) // side + 1):
                q = ''.join(str(((tx >> i) & 1) + 2 * ((ty >> i) & 1)) for i in range(9, -1, -1))
                f = _Remote('https://dataforgood-fb-data.s3.amazonaws.com/forests/v2/global/dinov3_global_chm_v2_ml3/chm/%s.tif' % q)
                pg = next(p for p in tifffile.TiffFile(f).pages if p.dtype == np.uint8 and p.shape == (side, side)); t = pg.tilewidth; w = side // t
                ox, oy = tx * side, ty * side
                want = [j * w + i for j in range(max(0, y0 - oy) // t, (min(side, y1 - oy) - 1) // t + 1) for i in range(max(0, x0 - ox) // t, (min(side, x1 - ox) - 1) // t + 1)]

                def tile(k):
                    n = pg.databytecounts[k]
                    if not n: return k, None
                    return k, np.asarray(pg.decode(f.part(pg.dataoffsets[k], n), k)[0]).reshape(t, t)
                with ThreadPoolExecutor(8) as ex:
                    for k, im in ex.map(tile, want):
                        if im is None: continue
                        gx, gy = ox + (k % w) * t, oy + (k // w) * t; a, b, c, d = max(gy, y0), min(gy + t, y1), max(gx, x0), min(gx + t, x1)
                        A[a - y0:b - y0, c - x0:d - x0] = im[a - gy:b - gy, c - gx:d - gx]; got += 1
    except Exception as e:
        print('canopy height: not available (%s), trees and mountains without it' % str(e)[:80]); return
    A[A > 60] = 0; np.savez_compressed(out, h=A, x0=x0, y0=y0, z=CANOPY_Z)
    print('canopy height: %d x %d px, %d blocks, %.0f%% of the area has trees, tallest %d m' % (A.shape[1], A.shape[0], got, 100 * (A > 2).mean(), A.max()))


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
                r = net_get('https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2020_3857/default/GoogleMapsCompatible/%d/%d/%d.jpg' % (z, y, x), headers=UA, timeout=60); r.raise_for_status()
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
    from concurrent.futures import ThreadPoolExecutor
    def together(*jobs):            # different servers: side by side; the first error stops the stage
        with ThreadPoolExecutor(len(jobs)) as ex:
            for j in [ex.submit(f, *a) for f, *a in jobs]: j.result()
    together((fetch_osm, D, meta['dem_bbox']), (fetch_tinitaly, D, meta['dem_bbox']), (fetch_far, D, meta['origin']),
             *([(fetch_canopy, D, meta['dem_bbox'])] if cfg.get('type') != 'ice' else []))
    if cfg.get('type') != 'ice': fetch_osm_extra(D, meta['dem_bbox']); fetch_osm_parking(D, meta['dem_bbox']); fetch_uses(D, meta['dem_bbox']); fetch_access(D, meta['dem_bbox']); fetch_land(D, meta['dem_bbox']); fetch_fences(D, meta['dem_bbox'])
    if cfg.get('type') != 'ice': fetch_laser(D, cfg)
    fetch_s2(D)
    if cfg.get('type') != 'ice': fetch_far_photo(D)
    print('data ready ->', D)


if __name__ == '__main__':
    main(sys.argv[1])
