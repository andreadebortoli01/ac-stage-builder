"""Ground heights from airborne laser surveys, where a province publishes them: 1 m instead of the 10 m of TINITALY (cuttings, banks, retaining walls, hairpins).
Trentino: LiDAR DTM PAT 2014 / 2018, 0.5 m, Provincia autonoma di Trento - Servizio Geologico, CC BY 4.0."""
import os, json, math
import numpy as np

TN = (45.67, 46.54, 10.45, 11.97)
INDEX = 'https://siat.provincia.tn.it/geoserver/stem/wfs'
SHEET = 'https://siatservices.provincia.tn.it/stemdata/2014_lidar_dtm_asc/%s_DTM.asc'
MOST = 90          # sheets of 500 m (about 7 MB each)


def read_asc(b):
    """a sheet at 0.5 m -> 1 m, first row to the north, NaN where there is nothing"""
    L = b.split(b'\n', 6); h = {q.split()[0].lower().decode(): float(q.split()[1]) for q in L[:6]}; n, m = int(h['nrows']), int(h['ncols'])
    a = np.array(L[6].split(), np.float32); assert a.size == n * m, a.size
    a = a.reshape(n, m); a[a <= -1000] = np.nan; a = a[:n // 2 * 2, :m // 2 * 2]; return ((a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]) / 4).astype(np.float32)


def fetch(D, cfg, cache, get, ua):
    """lidar.npz: Z (north to south, 1 m), E0, N1 in UTM 32 (the same frame as tinitaly.npz)"""
    from concurrent.futures import ThreadPoolExecutor
    from pyproj import Transformer
    out = os.path.join(D, 'lidar.npz')
    if os.path.exists(out): print('laser heights: cached'); return
    P = [p for p in ([cfg['start']] if cfg.get('start') else []) + list(cfg['waypoints']) + [cfg['finish']]]
    if not any(TN[0] < a < TN[1] and TN[2] < b < TN[3] for a, b in P): return
    e, n = Transformer.from_crs(4326, 25832, always_xy=True).transform([p[1] for p in P], [p[0] for p in P]); Q = np.c_[e, n]; R = 450.0
    r = get(INDEX, params=dict(service='WFS', version='2.0.0', request='GetFeature', typeNames='stem:inqlid2014_dtm_asc', outputFormat='application/json', count=2000, bbox='%d,%d,%d,%d,EPSG:25832' % (min(e) - R, min(n) - R, max(e) + R, max(n) + R)), headers=ua, timeout=90); r.raise_for_status()
    S = [(f['properties']['n_tavola'], f['properties']['x_min'], f['properties']['y_min']) for f in r.json()['features']]
    if not S: return
    line = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) / 50)))[:, None] for a, b in zip(Q[:-1], Q[1:])]) if len(Q) > 1 else Q; S = sorted(S, key=lambda s: np.hypot(*(line - (s[1] + 250, s[2] + 250)).T).min())[:MOST]          # (the nearest to the points of the route first)
    os.makedirs(cache, exist_ok=True)
    def one(s):
        p = os.path.join(cache, s[0] + '.npy')
        if not os.path.exists(p):
            q = get(SHEET % s[0], headers=ua, timeout=300)
            if q.status_code != 200: return None
            a = read_asc(q.content); np.save(p + '.tmp.npy', a); os.replace(p + '.tmp.npy', p)
        return s[1], s[2], np.load(p)
    with ThreadPoolExecutor(3) as ex: T = [t for t in ex.map(one, S) if t is not None]
    if not T: return
    e0, n0, e1, n1 = min(t[0] for t in T), min(t[1] for t in T), max(t[0] for t in T) + 500, max(t[1] for t in T) + 500; Z = np.full((n1 - n0, e1 - e0), np.nan, np.float32)
    for x, y, a in T: i, j = n1 - y - 500, x - e0; Z[i:i + a.shape[0], j:j + a.shape[1]] = a
    np.savez_compressed(out, Z=Z, E0=e0, N1=n1, res=1.0); print('laser heights: %d sheets, %.1f km2 at 1 m' % (len(T), np.isfinite(Z).sum() / 1e6))
