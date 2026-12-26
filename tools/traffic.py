"""Traffic for the "Traffic" mode of Custom Shaders Patch (optional: "traffic": true in the stage file). Offline only, and the cars are not ours: they
come with the traffic tool of CSP.

What CSP needs, read in its own code (extension/lua/new-modes/traffic, extension/internal/lua-shared/sim/traffic.lua, extension/lua/tools/csp-traffic-tool):
- data/traffic.json with lanes (points along the way a car goes), intersections (flat shapes: a lane that crosses one, ends or begins in it is joined there
  to all the others), areas (with a speed limit of their own) and rules (roles of the lanes: priority and speed limit);
- the tag "traffic-planner-ready" in ui_track.json, or the mode does not list the track;
- in surfaces.ini WAV_PITCH=extended-0 for SURFACE_0 and ALLOW_NEW_MODE_SCRIPTS=1 in [_SCRIPTING_PHYSICS].
A car vanishes where its lane ends outside an intersection, and in front of an intersection with no way out: so dead ends have no traffic, and every lane
ends either in an intersection that can be left or at the edge of the built network."""
import json, math
import numpy as np
from scipy.spatial import cKDTree, ConvexHull

TAG = 'traffic-planner-ready'
# class of the road: (priority, km/h where no limit is mapped). Only roads where two cars pass; no tracks, no private drives
CLASS = {'motorway': (4, 110), 'trunk': (3, 90), 'primary': (2, 70), 'secondary': (2, 70), 'tertiary': (1, 60), 'motorway_link': (2, 50), 'trunk_link': (2, 50), 'primary_link': (1, 50), 'secondary_link': (1, 50), 'tertiary_link': (0, 50),
         'unclassified': (0, 50), 'residential': (-1, 40), 'living_street': (-2, 20), 'road': (-1, 40)}
CAR, SIDE = 1.9, 1.0          # width of a car; least distance of a lane from the middle of a two-way road (m)
RING = (5, 30)


def limit(t):
    v = str(t.get('maxspeed', '')).split(';')[0].strip(); return int(np.clip(int(v), 5, 130)) if v.isdigit() else None


def direction(t):
    """1 one way, -1 one way against the drawing, 0 both ways"""
    o = t.get('oneway', 'no'); return -1 if o in ('-1', 'reverse') else 1 if o in ('yes', '1', 'true') or t.get('junction') in ('roundabout', 'circular') or t.get('highway') == 'motorway' and o != 'no' else 0


class Road:
    """centreline with, for every point: height, half widths, tags. loop: a roundabout, driven anticlockwise"""
    def __init__(self, q, y, w, tags, one, loop=False, name=''):
        self.q, self.y, self.w, self.loop, self.name = np.asarray(q, float), np.asarray(y, float), np.asarray(w, float), loop, name; d = np.linalg.norm(np.diff(self.q, axis=0), axis=1); self.s = np.r_[0, np.cumsum(d)]; self.len = self.s[-1] + (np.linalg.norm(self.q[0] - self.q[-1]) if loop else 0)
        t = (np.roll(self.q, -1, 0) - np.roll(self.q, 1, 0)) if loop else np.gradient(self.q, axis=0); self.t = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); self.one = np.asarray(one, int); self.tags = tags
        c = [CLASS.get(k.get('highway')) for k in tags]; self.ok = np.array([k is not None for k in c]) & (self.w >= np.where(self.one == 0, SIDE + CAR / 2, CAR / 2 + .3)) & np.array([k.get('access', 'yes') not in ('no', 'private') and k.get('motor_vehicle', 'yes') not in ('no', 'private') for k in tags])
        self.role = [RING if loop else (k or (0, 50))[:1] + (limit(g) or (k or (0, 50))[1],) for k, g in zip(c, tags)]

    def at(self, s):
        if self.loop: s = np.mod(s, self.len); S = np.r_[self.s, self.len]; f = lambda v: np.interp(s, S, np.r_[v, v[:1]])
        else: f = lambda v: np.interp(s, self.s, v)
        t = np.stack([f(self.t[:, 0]), f(self.t[:, 1])], -1); return np.stack([f(self.q[:, 0]), f(self.q[:, 1])], -1), t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-9), f(self.y), f(self.w)

    def idx(self, s): return int(np.argmin(np.abs(self.s - (s % self.len if self.loop else s))))


def cut(q, y, w, tags, one, keep, name):
    """the pieces of a line where keep is true"""
    e = np.where(np.diff(np.r_[0, np.asarray(keep).astype(int), 0]))[0]; return [Road(q[a:b], y[a:b], w[a:b], tags[a:b], one[a:b], name=name) for a, b in zip(e[::2], e[1::2]) if b - a > 2 and np.linalg.norm(np.diff(q[a:b], axis=0), axis=1).sum() > 8]


def network(course, strips, ways, rings, zone=None):
    """roads of the builder as Road objects. course: xy, H, HW, tags, wid, cov; strips: SIDE_STRIPS; ways: id -> (tags, points); rings: c, r, height function"""
    out = []

    def one_of(q, t, wid):          # is the road drawn the way the map says?
        o = np.zeros(len(q), int); kd = {}
        for w in set(wid):
            d = direction(ways[w][0]) if w in ways else 0
            if not d or len(ways[w][1]) < 2: continue
            p = ways[w][1]; g = np.concatenate([a + (b - a) * np.arange(0, 1, 1 / max(1, np.linalg.norm(b - a) / 2))[:, None] for a, b in zip(p, p[1:])]); u = np.concatenate([np.tile(b - a, (len(np.arange(0, 1, 1 / max(1, np.linalg.norm(b - a) / 2))), 1)) for a, b in zip(p, p[1:])]); m = np.array([k == w for k in wid]); o[m] = d * np.sign((u[cKDTree(g).query(q[m])[1]] * t[m]).sum(1) + 1e-9)
        return o
    c = course; t = np.gradient(c['xy'], axis=0); k = np.arange(len(c['xy'])); keep = ~np.asarray(c['cov'], bool); keep[:12] = keep[-12:] = False; o = one_of(c['xy'], t, c['wid']); s = slice(None, None, 1); out += cut(c['xy'][s], np.asarray(c['H'])[s], np.asarray(c['HW'])[s], list(c['tags']), o, keep, 'main road')
    pts = {w: np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 2) + 1))[:, None] for a, b in zip(p, p[1:])]) for w, (_, p) in ways.items() if len(p) > 1}
    for n, st in enumerate(strips):
        if st['mname'] == 'rail' or len(st['q']) < 3: continue
        q = np.asarray(st['q'], float); w = [k for k in st['wid'] if k in pts]
        if not w: continue
        d = np.stack([cKDTree(pts[k]).query(q)[0] for k in w]); wid = [w[k] for k in d.argmin(0)]; tags = [ways[k][0] for k in wid]; mid = (np.asarray(st['wl']) - st['wr']) / 2; q = q + np.asarray(st['lf']) * mid[:, None]; t = np.gradient(q, axis=0)
        inside = np.zeros(len(q), bool)
        for r in rings: inside |= np.hypot(*(q - r['c']).T) < r['r'] - .5
        if zone: inside |= np.maximum.reduce([zone[0] - q[:, 0], q[:, 0] - zone[1], zone[2] - q[:, 1], q[:, 1] - zone[3]]) > 22          # (the blocks at the edge of an open world)
        out += cut(q, (np.asarray(st['yl']) + st['yr']) / 2, (np.asarray(st['wl']) + st['wr']) / 2, tags, one_of(q, t, wid), ~inside, 'road %d' % n)
    for n, r in enumerate(rings):
        a = np.arange(0, 2 * math.pi, min(2.0 / r['r'], .3)); q = np.c_[r['c'][0] + r['r'] * np.cos(a), r['c'][1] - r['r'] * np.sin(a)]; out.append(Road(q, r['h'](q), np.full(len(q), r.get('w', 3.0)), [{'highway': 'tertiary', 'junction': 'roundabout'}] * len(q), np.ones(len(q), int), True, 'roundabout %d' % n))
    return out


# ---------------------------------------------------------------- junctions
def meetings(R):
    """where roads touch at the same height: lists of (road, metre)"""
    Q = np.concatenate([r.q for r in R]); Y = np.concatenate([r.y for r in R]); W = np.concatenate([r.w for r in R]); own = np.concatenate([np.full(len(r.q), k) for k, r in enumerate(R)]); ix = np.concatenate([np.arange(len(r.q)) for r in R]); kd = cKDTree(Q); ev = []
    for a, r in enumerate(R):
        if r.loop: continue
        for e in (0, len(r.q) - 1):
            j = np.array(kd.query_ball_point(r.q[e], 14.0)); m = (own[j] != a) | (np.abs(ix[j] - e) > 20) & (np.abs(r.s[np.minimum(ix[j], len(r.s) - 1)] - r.s[e]) > 40); j = j[m]; j = j[np.abs(Y[j] - r.y[e]) < 1.6]
            if not len(j): continue
            d = np.linalg.norm(Q[j] - r.q[e], axis=1); near = d < W[j] + np.array([4.5 if R[o].loop else 1.4 for o in own[j]])
            for o in np.unique(own[j][near]): z = j[near][own[j][near] == o]; z = z[np.linalg.norm(Q[z] - r.q[e], axis=1).argmin()]; ev.append([(a, float(r.s[e])), (int(o), float(R[o].s[ix[z]]))])
    for a, b in (sorted(p) for p in kd.query_pairs(1.6)) if len(Q) < 3 else pairs(kd, own):
        if abs(Y[a] - Y[b]) < 1.6: ev.append([(int(own[a]), float(R[own[a]].s[ix[a]])), (int(own[b]), float(R[own[b]].s[ix[b]]))])
    return ev


def pairs(kd, own):
    p = kd.query_pairs(1.6, output_type='ndarray'); return p[own[p[:, 0]] != own[p[:, 1]]]


def merged(v, L=None):
    """intervals put together where they touch (L: length of a loop)"""
    v = sorted(v); out = [list(v[0])]
    for a, b in v[1:]:
        if a <= out[-1][1]: out[-1][1] = max(b, out[-1][1])
        else: out.append([a, b])
    if L and len(out) > 1 and out[-1][1] - L >= out[0][0]: out[0][0] = out[-1][0] - L; out.pop()
    return out


class Junction:
    def __init__(self): self.at = {}          # road -> interval of metres

    def add(self, r, s, L):
        v = self.at.get(r)
        if v is None: self.at[r] = [s, s]; return
        if L: s = v[0] + (s - v[0] + L / 2) % L - L / 2
        v[0], v[1] = min(v[0], s), max(v[1], s)


def junctions(R):
    """events of the same place put together; each junction reaches along its roads until the lanes are clear of each other"""
    ev = meetings(R); par = list(range(len(ev)))
    def find(i):
        while par[i] != i: par[i] = par[par[i]]; i = par[i]
        return i
    pos = np.array([np.mean([R[r].at(s)[0] for r, s in e], 0) for e in ev]) if ev else np.zeros((0, 2)); on = {}
    for i, e in enumerate(ev): [on.setdefault(r, []).append((s, i)) for r, s in e]
    for r, v in on.items():
        v.sort()
        for (s, i), (z, j) in zip(v, v[1:]):
            if z - s < 6: par[find(i)] = find(j)
        if R[r].loop and len(v) > 1 and v[0][0] + R[r].len - v[-1][0] < 6: par[find(v[0][1])] = find(v[-1][1])

    def build():
        g = {}
        for i, e in enumerate(ev):
            J = g.setdefault(find(i), Junction()); J.ev = getattr(J, 'ev', []) + [i]; [J.add(r, s, R[r].len if R[r].loop else 0) for r, s in e]
        for J in g.values():
            J.reach = {}
            for r, (a, b) in J.at.items():
                _, t, _, w = R[r].at(np.array([(a + b) / 2])); D = 5.0
                for o, (c, d) in J.at.items():
                    if o == r: continue
                    _, u, _, v = R[o].at(np.array([(c + d) / 2])); si = max(abs(t[0, 0] * u[0, 1] - t[0, 1] * u[0, 0]), .3); D = max(D, (v[0] + w[0] * abs(t[0] @ u[0])) / si + 1.5)
                D = min(D, 18.0) if not R[r].loop else min(D, 5.5); J.reach[r] = [a - D, b + D] if R[r].loop else [max(0.0, a - D), min(R[r].len, b + D)]
        return list(g.values())
    for _ in range(12):          # junctions closer than a car on the same road become one
        J = build(); on = {}; done = True
        for k, j in enumerate(J): [on.setdefault(r, []).append((v[0], v[1], k)) for r, v in j.reach.items()]
        for r, v in on.items():
            v.sort(); nx = list(zip(v, v[1:])) + ([(v[-1], (v[0][0] + R[r].len, v[0][1] + R[r].len, v[0][2]))] if R[r].loop and len(v) > 1 else [])
            for (_, b, i), (a, _, j) in nx:
                if a - b >= 2.0 or i == j: continue
                turn = R[r].len if R[r].loop and a > R[r].len - 30 and J[j].at[r][1] < a - 40 else 0; e, f = J[i].at[r][1], J[j].at[r][0] + turn          # from the last meeting point of one to the first of the other
                if f - e >= 9.0: m = np.clip((a + b) / 2, e + 4.5, f - 4.5); J[i].reach[r][1] = m - 1.0; J[j].reach[r][0] = m + 1.0 - turn; continue          # room for both: each gives way
                x, y = find(J[i].ev[0]), find(J[j].ev[0]); done &= x == y; par[x] = y
        if done: break
    return J


def shape(R, J, more=.6):
    P = []; y = []
    for r, (a, b) in J.reach.items():
        n = max(2, int((b - a) / 3)); q, t, h, w = R[r].at(np.linspace(a, b, n)); lf = np.c_[t[:, 1], -t[:, 0]]; P += [q + lf * (w + more)[:, None], q - lf * (w + more)[:, None]]; y.append(h)
    P = np.concatenate(P); return P[ConvexHull(P).vertices], float(np.mean(np.concatenate(y)))


# ---------------------------------------------------------------- lanes
def plan(R, outside, ban=()):
    """lanes and intersections. outside(q): is the end of a road at q the edge of what is built (True) or a real dead end (False)?"""
    J = junctions(R); on = {k: [] for k in range(len(R))}
    for k, j in enumerate(J): [on[r].append((v[0], v[1], k)) for r, v in j.reach.items()]
    seg = {}          # (road, number) -> [from metre, to metre, node before, node after]
    for r, v in on.items():
        v.sort(); L = R[r].len
        if R[r].loop:
            if v: seg.update({(r, n): [v[n][1], v[(n + 1) % len(v)][0] + (L if n == len(v) - 1 else 0), v[n][2], v[(n + 1) % len(v)][2]] for n in range(len(v))})
            continue
        ends = [None if v and v[0][0] < 1.0 else ('edge' if outside(R[r].q[0]) else 'dead'), None if v and v[-1][1] > L - 1.0 else ('edge' if outside(R[r].q[-1]) else 'dead')]; b = [0.0] + [x for a, c, _ in v for x in (a, c)] + [L]; nd = [ends[0]] + [x for *_, k in v for x in (k, k)] + [ends[1]]
        for n in range(len(v) + 1): seg[r, n] = [b[2 * n], b[2 * n + 1], nd[2 * n], nd[2 * n + 1]]
        if ends[0] is None: seg.pop((r, 0))
        if ends[1] is None: seg.pop((r, len(v)), None)
    live = set()
    for (r, n), (a, b, u, v) in seg.items():
        o = R[r]; m = (o.s >= a) & (o.s <= b) if not o.loop else np.ones(len(o.s), bool); m = m if m.any() else np.arange(len(o.s)) == o.idx((a + b) / 2); bad = ~o.ok[m]
        if o.loop or bad.sum() * o.len / len(o.s) < min(6.0, .3 * (b - a) + 1): g = o.len / len(o.s); no = {d for d in (1, -1) if (o.one[m] == -d).sum() * g > min(10.0, .5 * (b - a))}; live |= {(r, n, d) for d in (1, -1) if d not in no}          # (one way for a part of it: one way for the whole stretch)
    a_ = lambda k: seg[k[:2]][2 if k[2] > 0 else 3]; b_ = lambda k: seg[k[:2]][3 if k[2] > 0 else 2]
    live -= set(ban)
    while True:          # dead ends go, and what would then lead nowhere
        go, come = {}, {}
        for k in live: go.setdefault(a_(k), []).append(k); come.setdefault(b_(k), []).append(k)
        bad = {k for k in live if not R[k[0]].loop and (b_(k) == 'dead' or a_(k) == 'dead' or b_(k) != 'edge' and not any(o[:2] != k[:2] for o in go.get(b_(k), ())) or a_(k) != 'edge' and not any(o[:2] != k[:2] for o in come.get(a_(k), ())))}
        for r in {k[0] for k in live if R[k[0]].loop}:          # a ring with nobody coming in or going out
            nodes = {seg[k[:2]][2] for k in live if k[0] == r}
            if not any(a_(k) in nodes and k[0] != r for k in live): bad |= {k for k in live if k[0] == r}
        if not bad: break
        live -= bad
    used = {}          # junction -> roads that are left in it
    for k in live: [used.setdefault(x, set()).add(k[0]) for x in (a_(k), b_(k)) if not isinstance(x, str)]
    need = {j for j, r in used.items() if len(r) > 1}
    lanes, roles, own = [], {}, {}
    for r, d in sorted({(k[0], k[2]) for k in live}):
        o = R[r]; ns = sorted(n for q, n, e in live if (q, e) == (r, d)); runs = np.split(np.array(ns), np.where(np.diff(ns) > 1)[0] + 1)
        for run in runs:
            whole = o.loop; a, b, u, v = seg[r, int(run[0])][0], seg[r, int(run[-1])][1], seg[r, int(run[0])][2], seg[r, int(run[-1])][3]
            if whole: x = np.linspace(0, o.len, max(12, int(o.len / 3)), endpoint=False)
            else:
                mid = lambda j, edge: edge if min(J[j].at[r]) < 1.5 or max(J[j].at[r]) > o.len - 1.5 else sum(J[j].at[r]) / 2          # into the junction: to the end of the road, or to its middle
                if not isinstance(u, str): a = 0.0 if min(J[u].at[r]) < 1.5 else sum(J[u].at[r]) / 2
                if not isinstance(v, str): b = o.len if max(J[v].at[r]) > o.len - 1.5 else sum(J[v].at[r]) / 2
                if b - a < 6: continue
                x = np.linspace(a, b, max(3, int((b - a) / 5) + 1))
            q, t, y, w = o.at(x); m = (o.s >= x[0]) & (o.s <= x[-1]); one = np.interp(x, o.s, np.abs(o.one)) > .5; off = np.where(one, 0.0, np.clip(w / 2, SIDE, None)); k = np.ones(5) / 5; off = np.convolve(np.pad(off, 2, 'edge'), k, 'valid') if not whole else off; right = np.c_[-t[:, 1], t[:, 0]] * d; P = np.c_[q[:, 0] + right[:, 0] * off, y, q[:, 1] + right[:, 1] * off][::d]
            keep = [0]          # (a lane never goes back on itself on the inside of a hairpin)
            for i in range(1, len(P)):
                if (P[i] - P[keep[-1]])[[0, 2]] @ (t[::d][i] * d) > 1.2: keep.append(i)
            P = P[keep]
            if len(P) < 3: continue
            ks = [o.role[i] for i in np.where(m)[0]] or [RING]; ro = max(set(ks), key=ks.count); roles.setdefault(ro, len(roles) + 1); lanes.append(dict(name='%s %s' % (o.name, 'ring' if whole else 'forth' if d > 0 else 'back'), id=len(lanes) + 1, loop=bool(whole), role=ro, points=P, road=r, dir=d, segs=[(r, int(n), d) for n in run])); own.setdefault(r, []).append(lanes[-1])
    inter = []
    for j in sorted(need):
        J[j].reach = {r: v for r, v in J[j].reach.items() if r in used[j]}; S, y = shape(R, J[j]); inter.append(dict(name='junction %d' % j, id=len(inter) + 1, points=np.c_[S[:, 0], np.full(len(S), y), S[:, 1]], node=j))
    return lanes, inter, roles, seg


def bends(lanes):
    """areas of lower speed around the tight bends: a car of the traffic takes them at about 0.3 g"""
    out = []
    for l in lanes:
        if l['loop']: continue
        P = l['points'][:, [0, 2]]; n = len(P)
        if n < 5: continue
        a, b, c = P[:-2], P[1:-1], P[2:]; u, v = b - a, c - b; ang = np.abs(np.arctan2(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], (u * v).sum(1))); R = (np.linalg.norm(u, axis=1) + np.linalg.norm(v, axis=1)) / 2 / np.maximum(ang, 1e-4); R = np.r_[R[0], R, R[-1]]; R = np.convolve(np.pad(1 / R, 1, 'edge'), np.ones(3) / 3, 'valid'); vm = 3.6 * np.sqrt(3.0 / np.maximum(R, 1e-4)); slow = vm < l['role'][1] - 8; e = np.where(np.diff(np.r_[0, slow.astype(int), 0]))[0]
        for i, k in zip(e[::2], e[1::2]):
            q = P[max(0, i - 1):k + 1]
            if len(q) < 2: continue
            t = np.gradient(q, axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); r = np.c_[-t[:, 1], t[:, 0]] * .9; g = np.r_[q + r, (q - r)[::-1]]; out.append(dict(name='bend %d' % (len(out) + 1), id=len(out) + 1, shapes=[[[round(float(x), 2), round(float(l['points'][max(0, i - 1), 1]), 2), round(float(z), 2)] for x, z in g]], params=dict(customSpeedLimit=True, speedLimit=int(max(15, 5 * round(float(vm[i:k].min()) / 5))))))
    return out


def data(lanes, inter, roles, links):
    """what goes in traffic.json. links: intersection id -> {lane id: ...} as CSP will find them (see csp_links)"""
    f = lambda P: [[round(float(v), 3) for v in p] for p in P]; rl = sorted(roles, key=roles.get); I = []
    for j in inter:
        e = dict(name=j['name'], id=j['id'], points=f(j['points'])); L = [l for l in lanes if l['id'] in links.get(j['id'], {})]; no = [[a['id'], b['id']] for a in L for b in L if a is not b and a['road'] == b['road'] and a['dir'] != b['dir']]          # no turning round in the junctions
        if no: e['disallowedTrajectories'] = no
        stop = [dict(lane=l['id'], offset=-1) for l in L if links[j['id']][l['id']][1] and any(o['road'] != l['road'] and not links[j['id']][o['id']][1] for o in L)]          # who ends on a road that goes on gives way
        if stop: e['entryPriorityOffsets'] = stop
        I.append(e)
    return dict(lanes=[dict(name=l['name'], id=l['id'], loop=l['loop'], role=roles[l['role']], priorityOffset=0, points=f(l['points']), params=dict(allowUTurns=False, allowLaneChanges=False)) for l in lanes], intersections=I, areas=bends(lanes),
                rules=dict(laneRoles=[dict(name='priority %d, %d km/h' % r, priority=r[0], speedLimit=r[1]) for r in rl]))


def make(R, outside, slack=1.0, sc=None):
    """traffic.json as a dictionary, and what is wrong with it. slack: how far (m) the middle of a car may go over the edge of the asphalt in a turn: never more than that, or
    the road that needs it is left without traffic. sc: the finished geometry (scene.py); a stretch where a car would touch something or run beside the asphalt has no traffic either"""
    kd = cKDTree(np.concatenate([r.q for r in R])); W = np.concatenate([r.w for r in R]); ban = set(); over = lambda C: float((lambda e: e[0] - W[e[1]])(kd.query(C[:, [0, 2]])).max())
    for _ in range(25):
        lanes, inter, roles, seg = plan(R, outside, ban); links, P, _ = csp_links(data(lanes, inter, roles, {})); d = data(lanes, inter, roles, links); off = {k: over(C) for k, C in turns(d, links, P).items()}; J = {j['id']: j for j in d['intersections']}; by = {l['id']: l for l in lanes}; node = {j['id']: j['node'] for j in inter}; more = set()
        for (j, a, b), v in sorted(off.items(), key=lambda e: -e[1]):
            if v <= .0: continue
            v, cb, ce = min((over(turns(d, links, P, (j, a, b), (x, y))[j, a, b]) + .1 * (abs(x - .5) + abs(y - .5)), x, y) for x in (.25, .4, .5, .6, .75, .95) for y in (.25, .4, .5, .6, .75, .95)); off[j, a, b] = v          # a rounder or a sharper curve
            if (cb, ce) != (.5, .5): J[j].setdefault('trajectoryAttributes', []).append([a, b, dict(cb=cb, ce=ce)])
            if v > .4 and a != b and sum(k[:2] == (j, a) for k in off) > 1: J[j].setdefault('disallowedTrajectories', []).append([a, b]); J[j]['trajectoryAttributes'] = [t for t in J[j].get('trajectoryAttributes', []) if t[:2] != [a, b]]; off.pop((j, a, b))          # it would cut the corner over the grass: forbidden, there is another way out
            elif v > slack: more |= {s for s in by[a]['segs'] if seg[s[:2]][3 if s[2] > 0 else 2] == node[j]}
        for j in J.values():
            if not j.get('trajectoryAttributes', 1): del j['trajectoryAttributes']
        for l, x, y in touching(links): more |= {s for s in by[l]['segs'] if {node[x], node[y]} <= set(seg[s[:2]][2:])} or set(by[l]['segs'])
        if sc is not None:
            for l, p in P.items():
                hit, off_ = obstructed(sc, p); lane = by[l]; r = R[lane['road']]
                if lane['loop'] or not (hit.any() or off_.any()): continue
                s = r.s[cKDTree(r.q).query(p[:, [0, 2]])[1]]
                for k in lane['segs']:
                    m = (s >= seg[k[:2]][0] - 1) & (s <= seg[k[:2]][1] + 1)
                    if m.any() and (hit[m].any() or off_[m].sum() > max(1, .08 * m.sum())): more |= {k}
        if not more - ban: break
        ban |= more
    make.off = (sum(v > .3 for v in off.values()), len(off), max(off.values(), default=0), len(ban)); return d, problems(d)[0]


def obstructed(sc, P):
    """for the points of a lane: is something in the way of a car there, is one of its wheels beside the asphalt"""
    from scene import WALL, THING
    t = np.gradient(P[:, [0, 2]], axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); r = np.c_[-t[:, 1], t[:, 0]]; off = np.zeros(len(P), bool); hit = np.zeros(len(P), bool)
    for o in (-.8, 0, .8): h, g = sc.ground(P[:, 0] + r[:, 0] * o, P[:, 2] + r[:, 1] * o, P[:, 1], 1.0); off |= np.array([not str(v).startswith('1ROAD') for v in sc.surface(g)]) | (np.abs(h - P[:, 1]) > .5)
    for o in (-.8, .8): d = np.c_[r[:, 0] * o, np.full(len(P), .7), r[:, 1] * o]; hit[:-1] |= np.isfinite(sc.cast(P[:-1] + d[:-1], P[1:] + d[1:], (WALL, THING)))
    return hit, off


def touching(links):
    """lanes on which two intersections are less than a metre apart: (lane, intersection, intersection)"""
    on = {}
    for j, L in links.items(): [on.setdefault(a, []).append((v[0], v[3], j)) for a, v in L.items()]
    return [(a, x[2], y[2]) for a, v in on.items() for v in [sorted(v)] for x, y in zip(v, v[1:]) if y[0] - x[1] < 1]


def summary(d):
    n = [sum(np.linalg.norm(np.diff(np.array(l['points']), axis=0), axis=1)) for l in d['lanes']]; return '%d lanes, %.1f km, %d intersections, %d slow bends, %s km/h' % (len(n), sum(n) / 1000, len(d['intersections']), len(d['areas']), '-'.join(str(f(r['speedLimit'] for r in d['rules']['laneRoles'])) for f in (min, max)) if n else 0)


# ---------------------------------------------------------------- what CSP makes of it: the same steps as its own code
def resample(P, loop):
    """lane as the tool uses it: points at least 1 m apart, cubic curve through them, a point every 3 m (CubicInterpolatingLane, EditorLane:finalize)"""
    k = [0]
    for i in range(1, len(P)):
        if np.linalg.norm(P[i] - P[k[-1]]) >= 1: k.append(i)
    P = P[k]; n = len(P); N = np.r_[P[1:], P[:1]] if loop else np.r_[P[1:], P[-1:]]; ln = np.linalg.norm(N - P, axis=1)
    if not loop: ln[-1] = ln[-2]
    if n < (3 if loop else 2): return None
    prev = np.r_[P[-1:], P[:-1]]; lp = np.r_[ln[-1], ln[:-1]]; T = (N - prev) / np.maximum(ln + lp, 1e-5)[:, None]
    if not loop: T[0] = (P[1] - P[0]) / ln[0]; T[-1] = (P[-1] - P[-2]) / ln[-1]
    F = np.r_[T[1:], T[:1]] if loop else np.r_[T[1:], T[-1:]]; tot = np.r_[0, np.cumsum(ln)][:n]; L = ln.sum() if loop else tot[-1]; m = math.ceil(L / 3); d = L * np.arange(0, m if loop else m + 1) / m; i = np.clip(np.searchsorted(tot, d, 'right') - 1, 0, n - 1); u = ((d - tot[i]) / ln[i])[:, None]
    if n < 4: return P[i] + (N[i] - P[i]) * u
    return P[i] * (2 * u ** 3 - 3 * u ** 2 + 1) + T[i] * (u ** 3 - 2 * u ** 2 + u) * ln[i][:, None] + N[i] * (-2 * u ** 3 + 3 * u ** 2) + F[i] * (u ** 3 - u ** 2) * ln[i][:, None]


def inside(P, S):
    """FlatPolyShape:contains for many points: within 5 m of the height of the shape, odd number of sides crossed"""
    A, B = S[:, [0, 2]], np.roll(S[:, [0, 2]], -1, 0); x, z = P[:, 0], P[:, 2]; c = (A[None, :, 1] > z[:, None]) != (B[None, :, 1] > z[:, None]); g = A[:, 0] + (z[:, None] - A[:, 1]) / np.where(A[:, 1] == B[:, 1], 1, B[:, 1] - A[:, 1]) * (B[:, 0] - A[:, 0]); return ((c & (x[:, None] < g)).sum(1) % 2 == 1) & (np.abs(P[:, 1] - S[0, 1]) < 5)


def csp_links(d):
    """intersections of traffic.json as TrafficGraph and TrafficIntersection join them: {intersection: {lane: (from, to end?, from start?, to)}} in metres along the lane, and
    the lanes ready to be used. The third and second values say that the lane begins / ends inside"""
    lanes = {l['id']: resample(np.array(l['points'], float), l['loop']) for l in d['lanes']}; loop = {l['id']: l['loop'] for l in d['lanes']}; out = {}; many = 0
    box = {k: (P.min(0), P.max(0)) for k, P in lanes.items() if P is not None}; S_ = {k: np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] for k, P in lanes.items() if P is not None}
    for j in d['intersections']:
        S = np.array(j['points'], float); lo, hi = S.min(0), S.max(0); L = out.setdefault(j['id'], {})
        for k, (a, b) in box.items():
            if a[0] > hi[0] or b[0] < lo[0] or a[2] > hi[2] or b[2] < lo[2]: continue
            m = inside(lanes[k], S)
            if not m.any(): continue
            e = np.where(np.diff(np.r_[0, m.astype(int), 0]))[0]; r = list(zip(e[::2], e[1::2])); s = S_[k]
            if loop[k] and len(r) > 1 and m[0] and m[-1]: r = [(r[-1][0], r[0][1])] + r[1:-1]
            many += len(r) > 1; a0, b0 = r[0]; L[k] = (float(s[a0]), not loop[k] and b0 == len(m), not loop[k] and a0 == 0, float(s[min(b0, len(m)) - 1]))
    return out, lanes, many


def turns(d, links, lanes, only=None, bend=None):
    """the way of the cars inside the intersections: for every turn that is allowed the curve that the tool draws (BezierCurve, TurnTrajectory): {(intersection, from, to): points}"""
    no = {j['id']: {tuple(e) for e in j.get('disallowedTrajectories', ())} for j in d['intersections']}; how = {(j['id'], a, b): (v['cb'], v['ce']) for j in d['intersections'] for a, b, v in j.get('trajectoryAttributes', ())}; loop = {l['id']: l['loop'] for l in d['lanes']}; out = {}; u = np.linspace(0, 1, 13)[:, None]

    def at(k, s, sg):
        P = lanes[k]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; i = int(np.clip(np.searchsorted(L, s) + sg, 0, len(P) - 1)) if not loop[k] else (int(np.searchsorted(L, s)) + sg) % len(P); n = len(P); a, b = (P[(i - 1) % n], P[(i + 1) % n]) if loop[k] else (P[max(i - 1, 0)], P[min(i + 1, n - 1)]); t = b - a; return P[i], t / np.linalg.norm(t)
    for j, L in links.items():
        for a, va in L.items():
            if va[2]: continue
            for b, vb in L.items():
                if vb[1] or (a, b) in no[j] or only and (j, a, b) != only: continue
                (p, t), (q, v) = at(a, va[0], -1), at(b, vb[3], 1); D = np.linalg.norm(q - p); cb, ce = bend or how.get((j, a, b), (.5, .5)); out[j, a, b] = p * (1 - u) ** 3 + 3 * (p + t * D * cb) * u * (1 - u) ** 2 + 3 * (q - v * D * ce) * u ** 2 * (1 - u) + q * u ** 3
    return out


def problems(d):
    """what would make cars vanish or stand still: (list of texts, counts)"""
    links, lanes, many = csp_links(d); touch = {t[0] for t in touching(links)}; no = {j['id']: {tuple(e) for e in j.get('disallowedTrajectories', ())} for j in d['intersections']}; name = {l['id']: l['name'] for l in d['lanes']}; out = []
    if many: out.append('%d lanes cross the same intersection twice' % many)
    for j, L in links.items():
        if len(L) < 2: out.append('intersection %d with %d lanes' % (j, len(L)))
        for a, (_, ends, begins, _) in L.items():
            go = [b for b, v in L.items() if not v[1] and (a, b) not in no[j]]
            if not begins and not go: out.append('no way out of intersection %d for %s' % (j, name[a]))
        for a, b in no[j]:
            if a not in L or b not in L: out.append('intersection %d forbids a turn of a lane that is not there' % j)
    for a, P in lanes.items():
        if P is None: out.append('%s has too few points' % name[a]); continue
        if a in touch: out.append('%s: two intersections touch' % name[a])
    return out, links, lanes
