"""Check of what a race needs, on a finished track: starting grid, pits, timing gates, replay cameras, lanes of the traffic. Reads the .kn5 and the .ini files like AC.
usage: python tools/check_race.py <id> [folder of the built tracks]   -> build/tracks/<id>_race_report.txt

- places: on the ground (asphalt for the grid), nothing in the room of the car (walls, houses, objects, people, leaves), aligned to the road, not one on
  the other, as many as ui_track.json says
- gates: start, middle and finish where the stage has them, first place of the grid 4 m before the line
- course: nothing solid or drawn over the asphalt where the cars go
- cameras: under the ground, inside or against something, on a road, turned or cut wrong; every 4 m of the AI line: does the camera that is on see the car?
- traffic ("traffic": true): the lanes and intersections are joined with the same steps as the traffic tool of CSP; lanes on the asphalt, on the right, clear of
  walls, with the one-way streets of the map
"""
import sys, os, json, math, struct, configparser, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kn5, scene, cameras, grid, traffic
from scene import GROUND, WALL, THING, TREE
from paths import WORK as ROOT, metres_per_degree
from scipy.spatial import cKDTree


def ai_line(path):
    """points of a fast_lane.ai (version 7)"""
    b = open(path, 'rb').read(); n = struct.unpack('<i', b[4:8])[0]; return np.frombuffer(b, np.dtype([('p', '<3f4'), ('l', '<f4'), ('i', '<i4')]), n, 16)['p'].astype(float)


def read_cameras(path):
    c = configparser.ConfigParser(strict=False, inline_comment_prefixes=(';',), interpolation=None); c.read(path, encoding='utf8'); v = lambda t: np.array([float(x) for x in t.split(',')])
    return int(c['HEADER']['CAMERA_COUNT']), [dict(p=v(c[s]['POSITION']), f=v(c[s]['FORWARD']), up=v(c[s]['UP']), a=float(c[s]['IN_POINT']), b=float(c[s]['OUT_POINT']), fov=(float(c[s]['MIN_FOV']), float(c[s]['MAX_FOV']))) for s in c.sections() if s.startswith('CAMERA_')]


def check_places(sc, name, M, C, out):
    """faults of a list of places (matrices of the nodes), the counts go in out"""
    Q = np.array([m[3, [0, 2]] for m in M]); Y = np.array([m[3, 1] for m in M]); F = np.array([m[2, [0, 2]] for m in M]); d, i = C['kd'].query(Q); h, al, ac, bump, nm, free = grid.stand(sc, Q, F, Y - .3)
    bad = {'in the air or in the ground': (Y - h < .05) | (Y - h > .8), 'on a slope or a step': (np.hypot(al, ac) > .2) | (bump > .15), 'against something': ~free, 'on another place': np.array([grid.overlap(Q[k], F[k], np.delete(Q, k, 0), np.delete(F, k, 0), 0) for k in range(len(Q))])}
    if name == 'grid': ang = np.degrees(np.arccos(np.clip((F * C['T'][i]).sum(1), -1, 1))); bad['not along the road'] = ang > 6; bad['off the asphalt'] = np.array([not all(str(v).startswith('1ROAD') for v in r) for r in nm]) | (d > C['HW'][i] - .9)
    n = np.zeros(len(Q), bool)
    for k, m in bad.items():
        n |= m
        if m.any(): out.append('  %s: %d places %s (%s)' % (name, m.sum(), k, ', '.join(str(j) for j in np.where(m)[0][:12])))
    return Q, d - C['HW'][i], int(n.sum())


def check_cameras(sc, c, n_said, cams, C, sides, out):
    n = len(c.s); u = c.s / c.len; P = np.array([o['p'] for o in cams]); y, k = sc.ground(P[:, 0], P[:, 2], P[:, 1], .5); any_, _ = sc.ground(P[:, 0], P[:, 2]); under = ~np.isfinite(y) & np.isfinite(any_); ok = cameras.clear(sc, P, np.where(np.isfinite(y), y, P[:, 1] - 2))
    d, i = C['kd'].query(P[:, [0, 2]]); road = d < C['HW'][i] + .3
    if len(sides[0]): e, j = cKDTree(sides[0]).query(P[:, [0, 2]]); road |= (e < sides[1][j]) & (P[:, 1] < sides[2][j] + 4)
    f = np.array([o['f'] for o in cams]); up = np.array([o['up'] for o in cams]); frame = (np.abs(np.linalg.norm(f, axis=1) - 1) > .01) | (np.abs(np.linalg.norm(up, axis=1) - 1) > .01) | (np.abs((f * up).sum(1)) > .02) | np.array([not 1 <= o['fov'][0] <= o['fov'][1] <= 75 for o in cams]); a, b = (np.array([o[k_] for o in cams]) for k_ in 'ab')
    who = np.full(n, -1)          # the camera that is on at every point
    for m, (x, z) in enumerate(zip(a, b)): who[(u >= x - 1e-6) & (u <= z + 1e-6) if z >= x else (u >= x) | (u <= z)] = m
    on = who >= 0; seen = np.zeros(n, bool); seen[on] = cameras.sight(sc, P[who[on]], c.eye[on]); dist = np.linalg.norm(c.eye[on] - P[who[on]], axis=1); L = (np.where(b < a, b + 1, b) - np.maximum(a, 0)) * c.len; h = P[:, 1] - np.where(np.isfinite(y), y, any_); gap = int((~on).sum())
    run = np.diff(np.r_[0, (~seen).astype(int), 0]); worst = max((int(z - x) for x, z in zip(np.where(run == 1)[0], np.where(run == -1)[0])), default=0)
    out.append('cameras: %d, one every %.0f m; height %.1f-%.1f m (median %.1f), %.0f m from the car in the middle (nearest %.0f, farthest %.0f), stretches of %.0f-%.0f m' % (len(cams), c.len / max(1, len(cams)), h.min(), h.max(), np.median(h), np.median(dist), dist.min(), dist.max(), L.min(), L.max()))
    out.append('  under the ground %d, inside or against something %d, on a road %d, wrong axes or field of view %d, wrong count in the header %d' % (under.sum(), (~ok & ~under).sum(), road.sum(), frame.sum(), n_said != len(cams)))
    out.append('  AI line %.0f m: car seen on %.1f%% of it (hidden for %.0f m, longest %.0f m), no camera on %.0f m' % (c.len, 100 * seen.mean(), (on & ~seen).sum() * cameras.DS, worst * cameras.DS, gap * cameras.DS)); return int(under.sum() + (~ok & ~under).sum() + road.sum() + frame.sum() + gap + (n_said != len(cams))) + (seen.mean() < .97)


def check_traffic(k, folder, qa, d, ways, out):
    f = os.path.join(folder, 'data', 'traffic.json'); ini = open(os.path.join(folder, 'data', 'surfaces.ini'), encoding='utf8').read(); tags = json.load(open(os.path.join(folder, 'ui', 'ui_track.json'), encoding='utf8'))['tags']; flags = ('extended-0' in ini, 'ALLOW_NEW_MODE_SCRIPTS=1' in ini, traffic.TAG in tags)
    if not os.path.exists(f): out.append('traffic: none (it is off)%s' % (', but the track says it is ready' if any(flags) else '')); return int(any(flags))
    j = json.load(open(f, encoding='utf8')); txt, links, lanes = traffic.problems(j); out.append('traffic: %s' % traffic.summary(j)); bad = len(txt) + (not all(flags)); out += ['  ' + t for t in txt[:12]] + ([] if all(flags) else ['  switches of CSP missing: %s' % (flags,)])
    X, Y, D, own = [], [], [], []
    for l, P in lanes.items():
        if P is None or len(P) < 3: continue
        t = np.gradient(P[:, [0, 2]], axis=0); X.append(P); D.append(t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)); own.append(np.full(len(P), l))
    X, D, own = np.concatenate(X), np.concatenate(D), np.concatenate(own); sc = scene.Scene(scene.of_kn5(k), X[:, [0, 2]], 5); q = X[:, [0, 2]]; r = np.c_[-D[:, 1], D[:, 0]]
    hit, edge = (np.concatenate(v) for v in zip(*(traffic.obstructed(sc, lanes[l]) for l in dict.fromkeys(own))))
    # side of the road: against the middle line of the nearest built road, away from the intersections and the one-way streets
    R = [(np.c_[d['CX'], d['CZ']], d['HW'])] + [(np.array(s['q'], float) + 0, np.maximum(s['wl'], s['wr'])) for s in qa['side_roads']]; mq = np.concatenate([a for a, _ in R]); mt = np.concatenate([np.gradient(a, axis=0) for a, _ in R]); mt /= np.maximum(np.linalg.norm(mt, axis=1, keepdims=True), 1e-9); e, z = cKDTree(mq).query(q); sg = np.sign((mt[z] * D).sum(1)); side = ((q - mq[z]) * np.c_[-mt[z][:, 1], mt[z][:, 0]]).sum(1) * sg
    junction = np.zeros(len(X), bool)
    for s in j['intersections']: p = np.array(s['points'])[:, [0, 2]]; junction |= np.linalg.norm(q - p.mean(0), axis=1) < np.linalg.norm(p - p.mean(0), axis=1).max() + 3
    par = np.abs((mt[z] * D).sum(1)) > .9; ring = np.isin(own, [l['id'] for l in j['lanes'] if l['loop']]); wrong = par & ~junction & ~ring & (side < -.4); oneway = np.zeros(len(X), bool)
    if ways:
        g = [(a, b, t) for t, p in ways if traffic.direction(t) for a, b in zip(p, p[1:]) if np.linalg.norm(b - a) > .1]
        if g:
            S = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 2)))[:, None] for a, b, _ in g]); T = np.concatenate([np.tile((b - a) / np.linalg.norm(b - a) * traffic.direction(t), (max(2, int(np.linalg.norm(b - a) / 2)), 1)) for a, b, t in g]); e, z = cKDTree(S).query(q); al = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 2)))[:, None] for t, p in ways if not traffic.direction(t) and t.get('highway') in traffic.CLASS for a, b in zip(p, p[1:])] or [np.full((1, 2), 1e9)]); oneway = (e < 2.5) & (cKDTree(al).query(q)[0] > e + 1) & ((T[z] * D).sum(1) < -.7) & ~junction
    out.append('  %d points of the lanes: %d not over asphalt, %d with a wall or an object in the way, %d on the left of the road, %d against a one-way street' % (len(X), edge.sum(), hit.sum(), wrong.sum(), oneway.sum()))
    C = traffic.turns(j, links, lanes); tp = np.concatenate(list(C.values())) if C else np.zeros((0, 3)); h, g = sc.ground(tp[:, 0], tp[:, 2], tp[:, 1], 1.5); grass = np.array([not str(v).startswith('1ROAD') for v in sc.surface(g)], bool); out.append('  %d turns in the intersections: %.1f%% of their points not over asphalt' % (len(C), 100 * grass.mean() if len(tp) else 0)); bad += len(tp) > 0 and grass.mean() > .03
    for t, m in (('not over asphalt', edge), ('something in the way', hit), ('on the left', wrong), ('against one way', oneway)): out += ['    %s: (%.0f, %.0f)' % (t, *q[v]) for v in np.where(m)[0][:3]]
    return bad + (edge.mean() > .01) + (hit.mean() > .002) + (wrong.mean() > .005) + (oneway.sum() > 3)


def main(sid, tracks=None):
    B = tracks or os.path.join(ROOT, 'build', 'tracks'); folder = os.path.join(B, sid); k = kn5.read(os.path.join(folder, sid + '.kn5'), with_geo='map'); d = np.load(os.path.join(B, sid + '_centerline.npz')); qa = json.load(open(os.path.join(B, sid + '_qa.json'), encoding='utf8')); ai = ai_line(os.path.join(folder, 'ai', 'fast_lane.ai')); out = ['Race check %s' % sid]; bad = 0
    node = {n['name']: W for n, W, _ in kn5.walk(k['root']) if n['cls'] == 1}; xy = np.c_[d['CX'], d['CZ']]; T = np.gradient(xy, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); L = np.c_[T[:, 1], -T[:, 0]]; HW, S, i0, i1 = d['HW'], d['S'], int(d['I_START']), int(d['I_FINISH']); C = dict(kd=cKDTree(xy), T=T, HW=HW); sr = [s for s in qa['side_roads'] if len(s['q']) > 1 and 'wl' in s]
    sides = tuple(np.concatenate(v) for v in zip(*((np.array(s['q'], float), np.minimum(s['wl'], s['wr']), (np.array(s['yl']) + s['yr']) / 2 if 'yl' in s else np.full(len(s['q']), 1e4)) for s in sr))) if sr else (np.zeros((0, 2)),) * 3
    get = lambda p: [node[n] for n in sorted((n for n in node if n.startswith(p) and n[len(p):].isdigit()), key=lambda n: int(n[len(p):]))]; st, pt = get('AC_START_'), get('AC_PIT_'); ui = json.load(open(os.path.join(folder, 'ui', 'ui_track.json'), encoding='utf8')); sc = scene.Scene(scene.of_kn5(k), np.r_[ai[:, [0, 2]], [m[3, [0, 2]] for m in st + pt]], 62)
    # grid and pits
    Q, _, n1 = check_places(sc, 'grid', st, C, out); P, off, n2 = check_places(sc, 'pits', pt, C, out); same = len(P) == len(Q) and np.abs(P - Q).max() < .1; ahead = ((Q - xy[i0]) * T[i0]).sum(1)[0]; far = np.linalg.norm(P - xy[i0], axis=1); said = int(ui.get('pitboxes', 0))
    out.insert(1, 'grid: %d places, %d with a fault; the last one %.0f m behind the first along the road' % (len(Q), n1, S[C['kd'].query(Q[0])[1]] - S[C['kd'].query(Q[-1])[1]])); out.insert(2, 'pits: %d places (ui_track.json says %d), %d with a fault; %s' % (len(P), said, n2, 'the same places as the grid' if same else 'separate, %.0f-%.0f m from the start line, %d on the carriageway' % (far.min(), far.max(), (off < 0).sum()))); bad += n1 + n2 + (len(P) != said) + (len(P) != len(Q)) + (0 if same else int((off < 0).sum()))
    # gates
    gate = 0
    for nm, i in (('AC_AB_START', i0), ('AC_AB_FINISH', i1), ('AC_TIME_0', (i0 + i1) // 2)):
        for s, z in ((1, '_L'), (-1, '_R')): gate += nm + z not in node or np.linalg.norm(node[nm + z][3, [0, 2]] - (xy[i] + L[i] * s * (HW[i] + 1.5))) > .3
    first = abs(np.linalg.norm(Q[0] - xy[max(i0 - 2, 0)])) > .1 or 'AC_HOTLAP_START_0' not in node or np.linalg.norm(node['AC_HOTLAP_START_0'][3, [0, 2]] - xy[max(i0 - 2, 0)]) > .1; out.append('gates: %d of 6 out of place, first place of the grid %.1f m before the line%s' % (gate, -ahead, ', MOVED' if first else '')); bad += gate + first
    # nothing on the course
    c = cameras.Course(ai, HW[5:5 + len(ai)]); m = np.arange(len(c.s) - 1); hit = np.zeros(len(m), bool)
    for o in (-.9, 0, .9):
        for h in (.4, 1.1): p = c.p + np.c_[c.lf[:, 0] * o, np.full(len(c.s), h), c.lf[:, 1] * o]; hit |= np.isfinite(sc.cast(p[m], p[m + 1], (WALL, THING, TREE)))
    out.append('course: %d places where something stands in the way of the AI line%s' % (hit.sum(), ''.join(' (%.0f, %.0f)' % tuple(c.p[v][[0, 2]]) for v in np.where(hit)[0][:4]))); bad += int(hit.sum())
    n, cams = read_cameras(os.path.join(folder, 'data', 'cameras.ini')); bad += check_cameras(sc, c, n, cams, C, sides, out)
    ways = []
    try:
        osm = json.load(open(os.path.join(ROOT, 'data', 'stages', sid, 'osm_all.json'), encoding='utf8')) if os.path.exists(os.path.join(folder, 'data', 'traffic.json')) else None
        if osm: la, lo = osm_origin(sid); mx, my = metres_per_degree(la); N = {str(a): b for a, b in osm['nodes'].items()}; xz = lambda n: np.array([(N[n][1] - lo) * mx, -(N[n][0] - la) * my]); ways = [(w['tags'], np.array([xz(str(n)) for n in w['nodes'] if str(n) in N])) for w in osm['ways'].values() if 'highway' in w['tags']]
    except (OSError, KeyError, ValueError) as e: out.append('  (map not read, one-way streets not checked: %s)' % e)
    bad += check_traffic(k, folder, qa, d, ways, out); out.append('OK: no faults' if not bad else 'points to check: %d' % bad); t = '\n'.join(out); print(t); open(os.path.join(ROOT, 'build', 'tracks', sid + '_race_report.txt'), 'w', encoding='utf8').write(t + '\n')


def osm_origin(sid): return json.load(open(os.path.join(ROOT, 'data', 'stages', sid, 'meta.json'), encoding='utf8'))['origin']


if __name__ == '__main__': main(*sys.argv[1:3])
