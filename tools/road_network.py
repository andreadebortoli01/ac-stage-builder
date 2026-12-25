"""Side roads as one connected network with ONE height function, instead of separate pieces of OpenStreetMap ways.

1. strokes(): the ways are joined at their shared nodes into long continuous roads (a street split in ten OSM ways is one
   strip; at a crossroads the straightest pair goes through, the others end on it)
2. links(): which roads are on the same sheet of asphalt. Two roads are, from their common node on for as long as they keep
   touching (followed step by step, like a zip). Roads that cross without a common node (bridges, underpasses) are not;
   two streets side by side at different heights are not either, and get narrower so that they do not touch
3. network_heights(): the profiles of all the roads solved together
4. Heights: the height of a point of asphalt depends only on where the point is and on its sheet, not on the road it is
   drawn for. Where roads overlap they read the same value of the same continuous function: a step cannot exist
"""
import math, re, numpy as np
from collections import defaultdict
from scipy.ndimage import gaussian_filter1d, median_filter, minimum_filter1d
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from rays import Rays

RANK = {c: i for i, c in enumerate(('motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'motorway_link', 'trunk_link', 'primary_link',
                                    'secondary_link', 'tertiary_link', 'unclassified', 'residential', 'living_street', 'service', 'track'))}
GRID = 2.0          # spacing of the cross-sections (1 m at the junctions)
CLEAR = 5.0          # room from one road to the one it flies over (m)
RAIL = ('rail', 'narrow_gauge', 'light_rail')
OVER = 0.08         # how far a road goes on under the edge of the more important one (m)
REACH = 30.0        # a junction acts on the heights within this distance along the road


# ------------------------------------------------------------------ 1. topology
def strokes(ways, xz, skip, stop):
    """ways {id: (nodes, tags)}, xz {node: (x, z)}, skip = set of frozenset(node pair) not to build (the course itself),
    stop = nodes where nothing is joined through (on the course).
    -> list of dict(nodes, wids (one per edge), closed)"""
    pcs = []; seen = set()
    for wid, (ns, t) in ways.items():
        cur = [ns[0]]
        for a, b in zip(ns, ns[1:]):
            k = frozenset((a, b))
            if len(k) < 2: continue
            if k in skip or k in seen:
                if len(cur) > 1: pcs.append(dict(nodes=cur, wids=[wid] * (len(cur) - 1)))
                cur = [b]; continue
            seen.add(k)
            if cur[-1] != a: cur = [a]
            cur.append(b)
        if len(cur) > 1: pcs.append(dict(nodes=cur, wids=[wid] * (len(cur) - 1)))
    for p in pcs: p['closed'] = False
    ends = defaultdict(list); through = defaultdict(int)
    for i, p in enumerate(pcs):
        ends[p['nodes'][0]].append((i, 0)); ends[p['nodes'][-1]].append((i, -1))
        for n in p['nodes'][1:-1]: through[n] += 1
    owner = list(range(len(pcs)))

    def own(i):
        while owner[i] != i: i = owner[i]
        return i

    def heading(p, e):
        """direction away from the node, over the first 6 m"""
        q = np.array([xz[n] for n in (p['nodes'] if e == 0 else p['nodes'][::-1])][:8]); d = np.linalg.norm(q - q[0], axis=1)
        k = np.where(d > 6)[0]; v = q[k[0] if len(k) else -1] - q[0]; return v / (np.linalg.norm(v) + 1e-9)

    for n in sorted(ends, key=lambda n: -len(ends[n])):
        if n in stop: continue
        L = []
        for i, e in ends[n]:           # the piece may have been merged meanwhile: find its live end at this node
            p = pcs[own(i)]
            for e_ in (0, -1):
                if p['nodes'][e_] == n and (own(i), e_) not in L: L.append((own(i), e_))
        def info(pe):
            p = pcs[pe[0]]; t = ways[p['wids'][pe[1]]][1]; return heading(p, pe[1]), t
        joined = through[n] > 0
        while len(L) >= 2:
            I = [info(x) for x in L]; best = None
            for a in range(len(L)):
                for b in range(a + 1, len(L)):
                    st = -float(I[a][0] @ I[b][0]); ta, tb = I[a][1], I[b][1]
                    sc = st + 0.4 * (ta.get('highway') == tb.get('highway')) + 1.2 * (st > -0.2 and same_road(ta, tb)) - 9.0 * (is_rail(ta) != is_rail(tb))          # (at a level crossing)
                    if best is None or sc > best[0]: best = (sc, st, a, b)
            _, st, a, b = best
            if joined and st < (0.2 if same_road(I[a][1], I[b][1]) else 0.75) or best[0] < -6: break
            (ia, ea), (ib, eb) = L[a], L[b]; joined = True
            if ia == ib: pcs[ia]['closed'] = True
            else:
                pa, pb = pcs[ia], pcs[ib]
                if ea == 0: pa['nodes'].reverse(); pa['wids'].reverse()
                if eb == -1: pb['nodes'].reverse(); pb['wids'].reverse()
                pa['nodes'] += pb['nodes'][1:]; pa['wids'] += pb['wids']; owner[ib] = ia; pcs[ib] = None
            L = [x for k, x in enumerate(L) if k not in (a, b)]
            # (ends of the merged piece at this same node are gone; others keep their index, their flag may have flipped)
            L = [(i, 0 if pcs[i]['nodes'][0] == n else -1) for i, _ in L if pcs[i] is not None and not pcs[i]['closed'] and n in (pcs[i]['nodes'][0], pcs[i]['nodes'][-1])]
    return [p for p in pcs if p is not None]


# ------------------------------------------------------------------ geometry helpers
def is_rail(t): return t.get('railway') in RAIL and 'highway' not in t


def same_road(a, b):
    """same street name or road number: what goes on through a junction, whatever the angle"""
    return any(a.get(k) and a.get(k) == b.get(k) for k in ('name', 'ref'))


def _ids(w):
    """way ids as a flat array (some are pairs: a road made only of those would become a table)"""
    a = np.empty(len(w), object)
    for i, x in enumerate(w): a[i] = x
    return a


def _unit(v): return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _smooth_line(q, sigma, closed):
    """rounded corners, ends kept in place"""
    if len(q) < 4: return q
    if closed:
        s = gaussian_filter1d(q[:-1], sigma, axis=0, mode='wrap'); return np.r_[s, s[:1]]
    k = min(len(q) - 1, int(4 * sigma) + 1)
    e = np.r_[2 * q[0] - q[k:0:-1], q, 2 * q[-1] - q[-2:-k - 2:-1]]          # odd reflection: the end points do not move
    return gaussian_filter1d(e, sigma, axis=0)[k:k + len(q)]


def _resample(p, step):
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; k = np.r_[True, np.diff(L) > 1e-6]; p, L = p[k], L[k]
    s = np.linspace(0, L[-1], max(3, int(round(L[-1] / step)) + 1)); return s, np.c_[np.interp(s, L, p[:, 0]), np.interp(s, L, p[:, 1])], L


def _tangent(q, closed):
    if closed:
        t = np.empty_like(q); t[1:-1] = q[2:] - q[:-2]; t[0] = t[-1] = q[1] - q[-2]; return _unit(t)
    return _unit(np.gradient(q, axis=0))


def network_heights(R, links, over=((), ())):
    """one least-squares problem for the heights of all the roads together: each follows its ground smoothly, shared nodes
    have one height, roads that still overlap next to their junction stay level with each other, and where the ground
    would need a wall (two streets one above the other joined by a short link) all of them give way until the slope fits.
    R: list of dict(s, q, t = ground, w, fix = (index, height), hw, gmax, air, nodes = [(node, s)]) -> adds y
    links: pairs of samples on the same sheet (index, index, gap between the edges, sum of the half widths)"""
    off = np.cumsum([0] + [len(r['s']) for r in R]); N = off[-1]
    ii, jj, vv, bb = [], [], [], []; m = 0

    def add(cols, coef, rhs, w):
        """rows  sum coef * y[cols] = rhs  with weights w"""
        nonlocal m
        cols = np.atleast_2d(cols); n, k = cols.shape; coef = np.broadcast_to(coef, (n, k)); w = np.broadcast_to(np.sqrt(w), n)
        ii.append(np.repeat(np.arange(m, m + n), k)); jj.append(cols.ravel()); vv.append((coef * w[:, None]).ravel()); bb.append(np.broadcast_to(rhs, n) * w); m += n
    at = defaultdict(list)
    for r, o in zip(R, off):
        n = len(r['s']); i = np.arange(n) + o
        add(i[:, None], 1.0, r['t'], r['w'] + 1e-5)
        if n > 2: add(np.c_[i[:-2], i[1:-1], i[2:]], [1.0, -2.0, 1.0], 0.0, 6000.0 * r.get('stiff', 1.0))
        if len(r['fix'][0]): add(r['fix'][0][:, None] + o, 1.0, r['fix'][1], 1e5)
        if r['closed']: add([[i[0], i[-1]]], [1.0, -1.0], 0.0, 1e5)
        for nd, sn in r['nodes']:
            j = min(int(np.searchsorted(r['s'], sn, 'right')) - 1, n - 2); f = float(np.clip((sn - r['s'][j]) / (r['s'][j + 1] - r['s'][j]), 0, 1)); at[nd].append((o + j, f))
    for L in at.values():
        for (j, f) in L[1:]: k, g = L[0]; add([[k, k + 1, j, j + 1]], [1 - g, g, f - 1, -f], 0.0, 3e4)
    a, b, gap, lim = links; k = gap < -0.12 * lim            # roads that overlap are level with each other: they climb or drop only after parting
    if k.any(): add(np.c_[a[k], b[k]], [1.0, -1.0], 0.0, 800.0 * np.clip((-0.12 * lim[k] - gap[k]) / (0.15 * lim[k]), 0.03, 1))
    S = np.concatenate([r['s'] for r in R]); Q = np.concatenate([r['q'] for r in R]); tg = np.concatenate([_tangent(r['q'], r['closed']) for r in R]); last = np.zeros(N, bool); last[off[1:] - 1] = True; one = np.zeros(N, bool); one[off[:-1]] = True
    # roads that run beside each other (a lane that leaves at a narrow angle): what is left between them may differ as much as a road leans
    # and, once a strip of ground lies between, as much as a steep bank; the rest is climbed after they have parted
    pa, pb = np.r_[a, b], np.r_[b, a]; pg = np.r_[gap, gap]; x = ((Q[pa] - Q[pb]) * tg[pb]).sum(1); nb = pb + np.where(x > 0, 1, -1); ok = ~(last[pb] & (x > 0)) & ~(one[pb] & (x < 0)) & (pg < 1.5); ok[ok] = np.abs(x[ok]) <= 0.52 * np.abs(S[nb[ok]] - S[pb[ok]])
    pa, pb, pg, nb, x = pa[ok], pb[ok], pg[ok], nb[ok], np.abs(x[ok]); pf = x / np.abs(S[nb] - S[pb]); pd = np.linalg.norm(Q[pa] - Q[pb], axis=1)
    par = np.clip((np.abs((tg[pa] * tg[pb]).sum(1)) - 0.5) / 0.4, 0, 1); side = (0.10 - 0.06 * par) * pd + 1.5 * np.maximum(pg - 0.7, 0); beside = np.zeros(len(pa), bool); bs = np.zeros(len(pa))
    base = (ii, jj, vv, bb, m); e = np.concatenate([np.arange(o, o2 - 1) for o, o2 in zip(off, off[1:])]); ds = S[e + 1] - S[e]
    gm = np.concatenate([r['gmax'] / (1 + 1.5 * r['hw'][1:] * np.maximum(r['bend'][1:], r['bend'][:-1])) for r in R]) * ds          # gentler in the bends
    act = np.zeros(len(e), bool); sg = np.zeros(len(e)); up, lw = (np.asarray(x, int) for x in over); low = np.zeros(len(up), bool)
    rail = np.concatenate([np.full(len(r['s']), bool(r.get('rail'))) for r in R]); room = CLEAR + np.where(rail[lw], 1.6, 0) + np.where(rail[up], 0.9, 0)          # over a railway: the contact line; under one: its deck and the ballast
    for it in range(12):
        ii, jj, vv, bb, m = [list(x) if isinstance(x, list) else x for x in base]
        if act.any(): add(np.c_[e[act] + 1, e[act]], [1.0, -1.0], sg[act] * gm[act], np.where(rail[e[act]], 2e5, 4e3))          # (a train does not climb: there the road gives way)
        if low.any(): add(np.c_[up[low], lw[low]], [1.0, -1.0], room[low] + 0.1, 3e3)          # a bridge leaves room for the road below
        if beside.any(): add(np.c_[pa, pb, nb][beside], np.c_[np.ones(len(pa)), pf - 1, -pf][beside], (bs * side)[beside], 6e3)
        A = csr_matrix((np.concatenate(vv), (np.concatenate(ii), np.concatenate(jj))), (m, N)); y = spsolve((A.T @ A).tocsc(), A.T @ np.concatenate(bb))
        g = y[e + 1] - y[e]; new = act | (np.abs(g) > gm * 1.02)
        l2 = low | (y[up] - y[lw] < room)
        z = y[pa] - (1 - pf) * y[pb] - pf * y[nb]; b2 = beside | (np.abs(z) > side + 0.02)
        if (new == act).all() and (l2 == low).all() and (b2 == beside).all(): break
        bs = np.where(beside, bs, np.sign(z)); beside = b2
        sg = np.where(act, sg, np.sign(g)); act = new; low = l2
    for r, o, o2 in zip(R, off, off[1:]): r['y'] = y[o:o2]
    return int(act.sum()), it


def layer(t):
    """level of an OSM way: 0 on the ground, above it a bridge, below it a tunnel"""
    yes = lambda k: t.get(k, 'no') not in ('no', '') and t.get(k) != 'building_passage'
    return float(t['layer']) if re.fullmatch(r'-?\d+(\.\d+)?', t.get('layer', '')) else 1.0 if yes('bridge') else -1.0 if yes('tunnel') else 0.0


def flyovers(R, a, b, gap, c, use):
    """contacts (c) of roads that pass one over the other -> (upper sample, lower one) for every pair that overlaps. The deck is made
    long enough to clear the road below with its verges"""
    lv = np.concatenate([r['lay'] for r in R]); nc = c.max() + 1 if len(c) else 0; L = []
    for x in (a, b):
        hi, lo = np.full(nc, -99.0), np.full(nc, 99.0); k = use & (gap < 0); np.maximum.at(hi, c[k], lv[x[k]]); np.minimum.at(lo, c[k], lv[x[k]]); L.append(np.where(hi > 0, hi, lo))
    k = use & (L[0][c] != L[1][c]) & (np.abs(L[0][c]) < 90) if nc else np.zeros(0, bool); up_a = L[0][c] > L[1][c] if nc else k
    up, lw = np.where(up_a, a, b)[k], np.where(up_a, b, a)[k]; g = gap[k]; top = np.where(up_a, L[0][c], L[1][c])[k] if nc else g
    off = np.cumsum([0] + [len(r['s']) for r in R])
    for i in np.unique(np.where(top > 0, up, lw)[g < 2.0]): j = int(np.searchsorted(off, i, 'right')) - 1; R[j]['air'][i - off[j]] = True; R[j]['w'][i - off[j]] = 0.0
    return up[g < 0], lw[g < 0]


def links(R, level=1.0):
    """pairs of cross-sections on the same sheet of asphalt.
    R: list of dict(s, q, t, hw, air, nodes); -> (a, b, gap, hw sum) with global sample indices, each pair once;
    the pairs that touch but are on different sheets (a, b, distance / hw sum); and those one over the other (upper, lower)"""
    Q = np.concatenate([r['q'] for r in R]); hw = np.concatenate([r['hw'] for r in R]); t = np.concatenate([r['t'] for r in R])
    air = np.concatenate([r['air'] for r in R]); S = np.concatenate([r['s'] for r in R]); N = len(Q)
    sid = np.concatenate([np.full(len(r['s']), k) for k, r in enumerate(R)])
    pr = cKDTree(Q).query_pairs(2 * hw.max() + 4.0, output_type='ndarray'); a, b = np.sort(pr, 1).T; d = np.linalg.norm(Q[a] - Q[b], axis=1); lim = hw[a] + hw[b]
    ds = np.abs(S[a] - S[b]); same = sid[a] == sid[b]
    k = (d - lim < 4.0) & ~(same & (d > 0.75 * ds)); a, b, d, lim, ds, same = a[k], b[k], d[k], lim[k], ds[k], same[k]; gap = d - lim
    if not len(a): return (a, b, gap, lim), (a, b, gap), (a, b)
    o = np.argsort(a * N + b); a, b, d, lim, ds, same, gap = a[o], b[o], d[o], lim[o], ds[o], same[o], gap[o]; key = a * N + b
    # contacts that follow each other along both roads are one contact
    first = np.r_[True, sid[1:] != sid[:-1]]; last = np.r_[first[1:], True]; ra, rb = [], []
    for u in (-1, 0, 1):
        for v in (-1, 0, 1):
            if (u, v) <= (0, 0): continue
            ok = ~((u == 1) & last[a]) & ~((u == -1) & first[a]) & ~((v == 1) & last[b]) & ~((v == -1) & first[b]) & (a + u < b + v)
            k2 = (a + u) * N + b + v; p = np.searchsorted(key, k2); hit = ok & (p < len(key)); hit[hit] = key[p[hit]] == k2[hit]
            ra.append(np.where(hit)[0]); rb.append(p[hit])
    ra, rb = np.concatenate(ra), np.concatenate(rb); nc, c = connected_components(csr_matrix((np.ones(len(ra)), (ra, rb)), (len(a), len(a))), directed=False)
    # on the same sheet: contact that starts at a common node, or at the tip of a hairpin
    at = defaultdict(list); off = np.cumsum([0] + [len(r['s']) for r in R]); seed = same & (ds < 1.6 * lim)
    for r, o_ in zip(R, off):
        for nd, sn in r['nodes']: at[nd].append(o_ + int(np.argmin(np.abs(r['s'] - sn))))
    for L in at.values():
        for x in range(len(L)):
            for y in range(x + 1, len(L)):
                k2 = min(L[x], L[y]) * N + max(L[x], L[y]); p = np.searchsorted(key, k2)
                if p < len(key) and key[p] == k2: seed[p] = True
    good = np.zeros(nc, bool); good[c[seed]] = True
    # no common node: level streets that touch are one square; one on top of the other with no bridge is an error of the map
    touch = gap < 0; dt = np.abs(t[a] - t[b]); fly = np.zeros(nc, bool)
    has = np.zeros(nc, bool); has[c[touch]] = True; see = touch | ~has[c]; fly[c[(air[a] | air[b]) & touch | (air[a] ^ air[b]) & see]] = True          # (beside each other without touching: all of it counts, a street under a bridge is not level with it)
    worst = np.zeros(nc); np.maximum.at(worst, c[see], dt[see]); closest = np.full(nc, 99.0); np.minimum.at(closest, c, d - 2.4)
    good |= ~fly & ((worst < level) | (closest < 0)); k = good[c]; x = ~k & touch & ~air[a] & ~air[b]
    return (a[k], b[k], gap[k], lim[k]), (a[x], b[x], d[x] / lim[x]), flyovers(R, a, b, gap, c, ~k & fly[c])


class Heights:
    """the height of the asphalt at any point, seen from a road: every cross-section on the same sheet near the point says what
    height it expects there (its own height continued along its slope); the result is their average, weighted with the
    distance. It changes continuously from point to point and is the same for every road of the sheet."""
    def __init__(self, R, lk):
        self.off = np.cumsum([0] + [len(r['s']) for r in R]); self.Q = np.concatenate([r['q'] for r in R]); self.S = np.concatenate([r['s'] for r in R])
        self.y = np.concatenate([r['y'] for r in R]); self.hw = np.concatenate([r['hw'] for r in R]); self.sid = np.concatenate([np.full(len(r['s']), k) for k, r in enumerate(R)])
        self.g = np.concatenate([np.gradient(r['y'], r['s']) for r in R]); self.tg = np.concatenate([_tangent(r['q'], r['closed']) for r in R]); self.R = R; self.kd = cKDTree(self.Q)
        self.imp = np.concatenate([np.full(len(r['s']), -0.25 * min(r.get('rank', 0), 14)) for r in R])          # the main road keeps its heights, the others adapt
        a, b, gap, _ = lk; n, m = len(self.Q), len(R); par = np.clip((np.abs((self.tg[a] * self.tg[b]).sum(1)) - 0.6) / 0.3, 0, 1)
        mu = np.clip(1 - (gap - 1.0 + 1.1 * par) / (3.0 - 2.2 * par), 0, 1);          # (side by side: on their own as soon as there is ground between them)
        mu = mu * mu * (3 - 2 * mu)
        # link[sample, road]: 1 while they touch, fading out as they part (column m + road: the road folded on itself)
        i = np.r_[a, b]; o = np.r_[b, a]; v = np.r_[mu, mu]; col = np.where(self.sid[o] == self.sid[i], self.sid[o] + m, self.sid[o]); k = np.argsort(v); L = {}
        key = i[k] * (2 * m) + col[k]; u, p = np.unique(key[::-1], return_index=True); self.key = u; self.val = v[k][::-1][p]; self.m = m

    def link(self, i, col):
        k = i * (2 * self.m) + col; p = np.minimum(np.searchsorted(self.key, k), max(len(self.key) - 1, 0))
        return np.where(self.key[p] == k, self.val[p], 0.0) if len(self.key) else np.zeros(np.shape(k))

    def links_of(self, k, s, m):
        """how much road m is part of the sheet of road k along s"""
        j, f = self._pos(k, s); return self.link(j, np.full(len(j), m)) * (1 - f) + self.link(j + 1, np.full(len(j), m)) * f

    def _pos(self, k, s):
        r = self.R[k]['s']; j = np.clip(np.searchsorted(r, s, 'right') - 1, 0, len(r) - 2); return j + self.off[k], np.clip((s - r[j]) / (r[j + 1] - r[j]), 0, 1)

    def at(self, V, k, s, skip=()):
        """V points drawn for road k at the positions s"""
        out = np.empty(len(V)); d, j = self.kd.query(V, k=min(40, len(self.Q)))
        al = ((V[:, None] - self.Q[j]) * self.tg[j]).sum(-1); i, f = self._pos(k, s); own = self.sid[j] == k; ds = np.abs(self.S[j] - s[:, None])
        if self.R[k]['closed']: ds = np.minimum(ds, self.R[k]['s'][-1] - ds)
        col = self.sid[j] + np.where(own, self.m, 0); mu = self.link(np.repeat(i[:, None], j.shape[1], 1), col) * (1 - f[:, None]) + self.link(np.repeat(i[:, None] + 1, j.shape[1], 1), col) * f[:, None]
        w = np.where(own, np.maximum(mu, np.clip((14.0 - ds) / 4.0, 0, 1)), mu)
        for m in skip: w = np.where(self.sid[j] == m, 0, w)
        none = w.max(1) <= 0; lw = np.where(w > 0, np.log(np.maximum(w, 1e-300)), -np.inf) - 2.5 * (d / self.hw[j]) ** 2 + self.imp[j]
        w = np.where(none[:, None], 0.0, np.exp(lw - np.where(none, 0, lw.max(1))[:, None]))
        y = self.y[j] + self.g[j] * np.clip(al, -4, 4); own_y = np.interp(s, self.R[k]['s'], self.R[k]['y'])
        return np.where(none, own_y, (w * y).sum(1) / np.maximum(w.sum(1), 1e-30))


def between_walls(walls, q, tg, lf, s, wl, wr, air):
    """half widths left and right that keep 35 cm from the houses (the real width is seldom known: where a wall stands on the estimated
    road, the road is narrower there). walls: KD-tree of points along the outlines"""
    d, j = walls.query(q, k=48, distance_upper_bound=float(max(wl.max(), wr.max())) + 1.5); ok = np.isfinite(d); v = walls.data[np.minimum(j, walls.n - 1)] - q[:, None]
    al, la = (v * tg[:, None]).sum(-1), (v * lf[:, None]).sum(-1); ok &= (np.abs(al) < 1.3) & ~air[:, None]; out = []
    for sg in (1, -1):
        w = np.where(ok & (la * sg > 0.9), la * sg, np.inf).min(1) - 0.35; w = np.maximum(w, 1.15)           # (a wall across the middle: a passage, or a mapping error)
        ds = np.maximum(np.diff(s), 0.05)
        for i in range(1, len(w)): w[i] = min(w[i], w[i - 1] + 0.3 * ds[i - 1])        # narrows and widens gradually
        for i in range(len(w) - 2, -1, -1): w[i] = min(w[i], w[i + 1] + 0.3 * ds[i])
        out.append(w)
    return out


def _limit(y, ds, g):
    def f(h):
        h = h.copy()
        for i in range(1, len(h)): h[i] = min(max(h[i], h[i - 1] - g * ds), h[i - 1] + g * ds)
        return h
    return (f(y) + f(y[::-1])[::-1]) / 2


def _touch(s, sn, e, tol):
    """samples next to a common node (position sn) that still lie on the other road"""
    m = (np.abs(s - sn) < REACH) & (e < tol)
    if not m.any(): m[int(np.argmin(np.abs(s - sn)))] = True
    return m


def soften(Y, ins, s, inner, fixed):
    """the ends of a road that leave the road they join with a kink (more than 6 % within 50 cm) get one curve over 8 m; heights
    Y[line, row] change only outside of the other road (ins > 0) and before the next junction (inner: positions of the nodes on the way)"""
    done = 0; n = len(s)
    for back in (False, True):
        o = np.arange(n)[::-1] if back else np.arange(n); t = np.abs(s[o] - s[o[0]]); free = min([abs(x - s[o[0]]) for x in inner], default=1e9) - 5.0; todo = []; kink = 0.0
        for L in range(5):
            y, e = Y[L, o], ins[L, o]; c = np.where((e < 0.05) & (t < 14.0))[0]
            if not len(c) or c[-1] < 1: continue
            c = c[-1]; f = int(np.searchsorted(t, min(t[c] + 8.0, free)))
            if f + 1 >= n or t[f] - t[c] < 4.0 or (e[c + 1:f + 2] < 0.05).any() or fixed[o[:f + 2]].any(): continue
            g = np.diff(y[c - 1:f + 2]) / np.maximum(np.diff(t[c - 1:f + 2]), 0.2); D = t[f] - t[c]
            x = (t[c + 1:f] - t[c]) / D; x2, x3 = x * x, x ** 3; kink = max(kink, np.abs(np.diff(g)).max())
            todo.append((L, o[c + 1:f], (2 * x3 - 3 * x2 + 1) * y[c] + (x3 - 2 * x2 + x) * D * g[0] + (3 * x2 - 2 * x3) * y[f] + (x3 - x2) * D * g[-1]))
        if kink > 0.06:                  # all the lines together: no twist
            done += 1
            for L, i, h in todo: Y[L, i] = h
    return done


class Surface:
    """top surface of a placed road: signed distance from its edge (< 0 inside) and height, also when it leans sideways"""
    def __init__(self, r):
        self.r = r; self.kd = cKDTree(r['q']); q = r['q']; g = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1), 0]
        self.hs = np.maximum(g[:-1], g[1:]) / 2 + 0.05; self.hs[[0, -1]] = 0.02
        self.lo, self.hi = q.min(0) - 12, q.max(0) + 12
        s = np.r_[0, np.cumsum(g[1:-1])]; self.sl = np.gradient(r['y'], np.maximum(s, np.arange(len(s)) * 1e-6)) if len(s) > 1 else np.zeros(1)

    def at(self, V):
        r = self.r; k = min(5, len(r['q'])); _, j = self.kd.query(V, k=k); j = j.reshape(len(V), k); d = V[:, None] - r['q'][j]
        al = (d * r['tg'][j]).sum(-1); la = (d * r['lf'][j]).sum(-1); w = np.where(la >= 0, r['wl'][j], r['wr'][j])
        el = np.abs(la) - w; ov = np.abs(al) - self.hs[j]
        e = np.where(ov <= 0, el, np.where(el <= 0, ov, np.hypot(np.maximum(el, 0), ov)))
        b = np.argmin(e + 0.3 * np.abs(al), 1); i = np.arange(len(V)); j, al, la, w, e = j[i, b], al[i, b], la[i, b], w[i, b], e[i, b]
        side = np.where(la >= 0, r['yl'][j], r['yr'][j]) - r['y'][j]
        return e, r['y'][j] + self.sl[j] * np.clip(al, -1.5, 1.5) + side * np.clip(np.abs(la) / np.maximum(w, 0.1), 0, 1), r['s'][j]


# ------------------------------------------------------------------ 2. geometry and heights
def plan(ways, xz, skip, course_nodes, course, pkg, arms, ground, half_width, kind, near, ends=None, log=print, walls=None, rails=None, sure=lambda x, z: 0.0):
    """course(V) / pkg(V) -> (distance from the edge, < 0 inside; height; course index), arms = side arms of the roundabouts,
    ground(V) -> height, half_width(tags), kind(tags) -> material, near(V, wid) -> samples to build
    sure(x, z) -> 1 where the heights come from a laser survey (nothing to doubt on a hillside), 0 where they do not
    ends {node: (half width, left vector)}: the two ends of the course, where a road simply goes on
    -> strips (list of dict), junctions with the course [(point, half width)]
    Railways (is_rail) are solved together with the roads, so that level crossings and bridges fit, and come last: at a level crossing the
    asphalt goes on and the track bed stops at its edges. Their axes are added to the list `rails`"""
    st = strokes(ways, xz, skip, course_nodes)
    tag = lambda wid: ways[wid][1]
    yes = lambda t, k: t.get(k, 'no') not in ('no', '') and t.get(k) != 'building_passage'
    for p in st:
        q = np.array([xz[n] for n in p['nodes']], float); p['L'] = np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
        l_ = np.linalg.norm(np.diff(q, axis=0), axis=1); by = defaultdict(float)
        for w, v in zip(p['wids'], l_): by[RANK.get(tag(w).get('highway'), 20)] += v
        p['rank'] = max(by, key=by.get)
    st = sorted((p for p in st if p['L'] > 0.5), key=lambda p: (p['rank'], -p['L'])); order = []; state = {}; mid = defaultdict(list)
    for p in st:
        for n in p['nodes'][1:-1]: mid[n].append(p)
    for first in st:                     # a road that ends on another one comes after it, whatever their class
        stack = [first]
        while stack:
            p = stack[-1]
            if state.get(id(p)) == 2: stack.pop(); continue
            todo = [] if state.get(id(p)) else [r for n in (p['nodes'][0], p['nodes'][-1]) for r in mid[n] if id(r) not in state]
            state[id(p)] = 1
            if todo: stack += todo; continue
            state[id(p)] = 2; order.append(p); stack.pop()
    st = order
    at_node = defaultdict(list)          # placed roads by node
    placed = []; strips = []; mouths = []; stat = dict(cut=0, over=0, deep=0.0, walls=0.0, soft=0); geo = []; line = []
    for p in st:                         # --- geometry on a 2 m grid
        q0 = np.array([xz[n] for n in p['nodes']], float); closed = p['closed'] and len(q0) > 3
        s, q, L = _resample(q0, GRID); node_s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q0, axis=0), axis=1))]
        ei = np.clip(np.searchsorted(node_s, s, 'right') - 1, 0, len(p['wids']) - 1); wid = _ids(p['wids'])[ei]
        hw = gaussian_filter1d(np.array([half_width(tag(w)) for w in p['wids']])[ei], 3, mode='nearest'); rail = is_rail(tag(p['wids'][0])); q = _smooth_line(q, 7.0 if rail else float(np.clip(0.55 * np.median(hw), 0.8, 1.6)), closed)
        if not closed:                   # both ends reach the middle of the road they end on (smoothing may have moved it)
            for e, n in ((0, p['nodes'][0]), (-1, p['nodes'][-1])):
                tgt = None
                if n in course_nodes: tgt = course.nearest(q[e])
                else:
                    c = [geo[k]['q'][line[k].query(q[e])[1]] for k in at_node[n]]
                    if c: tgt = min(c, key=lambda c_: np.linalg.norm(c_ - q[e]))
                if tgt is None or not 0.3 < np.linalg.norm(tgt - q[e]) < 12: continue
                dl = tgt - q[e]; ds_ = np.abs(s - s[e]); b = np.clip(1 - ds_ / 12.0, 0, 1); q = q + dl * (b * b * (3 - 2 * b))[:, None]
        for a in arms:                   # the arm of a roundabout this road belongs to: same axis at its end
            m = np.array([w in a['wids'] for w in wid])
            if not m.any(): continue
            dE = np.where(m, np.linalg.norm(q - a['E'], axis=1), 1e9); j = int(np.argmin(dE))
            if dE[j] > 3.5: continue
            u = _tangent(q, closed)[j]
            if abs(u @ a['out']) < 0.7: continue
            dl = a['E'] - q[j]; dl = dl - a['out'] * (dl @ a['out']); b = np.clip(1 - np.abs(s - s[j]) / 14.0, 0, 1)
            q = q + dl * (b * b * (3 - 2 * b))[:, None]
        if not near(q, wid).any(): continue
        for n, sn in zip(p['nodes'], node_s):
            if n in (ends or {}): b = np.clip(1 - np.abs(s - sn) / 16.0, 0, 1); b = b * b * (3 - 2 * b); hw = hw * (1 - b) + ends[n][0] * b
        air = np.array([yes(tag(w), 'bridge') or yes(tag(w), 'tunnel') for w in p['wids']])[ei]
        bank = np.array([yes(tag(w), 'embankment') or layer(tag(w)) > 0 for w in p['wids']])[ei]          # raised between two bridges: the DTM does not show it, the road goes straight on
        t = ground(q) + 0.07
        if len(t) > 7: t = median_filter(t, min(len(t) // 2 * 2 - 1, 15) if rail else 5, mode='nearest')
        if (~air).any() and air.any(): t = np.interp(s, s[~air], t[~air])
        on_course = [sn for n, sn in zip(p['nodes'], node_s) if n in course_nodes]
        fi, fy = [], []                  # heights that are given: on the course, on a roundabout, on the ramp of its arm
        for sn in on_course: e, y, _ = course(q); m = _touch(s, sn, e, 0.7 * hw); fi.append(np.where(m)[0]); fy.append(y[m])
        e, y, _ = pkg(q); m = e < 0.3; fi.append(np.where(m)[0]); fy.append(y[m])
        for a in arms:
            rp = a.get('ramp')
            if not any(w in a['wids'] for w in p['wids']): continue
            if rp is None or len(rp['p']) < 2: rp = dict(p=np.array([a['E'], a['E'] + a['out']]), y=np.array([a['hE']] * 2))
            d, j = cKDTree(rp['p']).query(q); m = (d < 1.5) & (e >= 0.3); fi.append(np.where(m)[0]); fy.append(rp['y'][j[m]])
        for n in set(p['nodes']): at_node[n].append(len(geo))
        u = _tangent(q, closed); bend = np.abs(np.gradient(np.unwrap(np.arctan2(u[:, 1], u[:, 0])), s)); bend = gaussian_filter1d(bend, 1.0)
        nv = np.c_[-u[:, 1], u[:, 0]] * 12.0; across = np.abs(ground(q + nv) - ground(q - nv)) / 24.0 * (1 - 0.8 * sure(q[:, 0], q[:, 1]))          # steep hillside: the DTM is unsure there (see road_profile.fit_heights)
        geo.append(dict(rail=rail, rank=0 if rail else p['rank'], bend=bend, p=p, s=s, q=q, t=t, w=np.where(air, 0.0, np.where(bank, 0.02, 1 / (1 + (7.0 * across) ** 2))), stiff=1500.0 if rail else (150.0, 150.0, 20.0, 6.0, 3.0)[p['rank']] if p['rank'] < 5 else 1.0, lay=np.array([layer(tag(w)) for w in p['wids']])[ei], fix=(np.concatenate(fi), np.concatenate(fy)), hw=hw, air=air, closed=closed, on_course=on_course,
                        node_s=node_s, nodes=list(zip(p['nodes'], node_s)), gmax=(0.03 if rail else 0.07 if p['rank'] < 2 else 0.10 if p['rank'] == 2 else 0.14 if p['rank'] < 4 else 0.18 if p['rank'] < 10 else 0.25 if p['rank'] < 14 else 0.33)))
        line.append(cKDTree(q))
    if not geo: return [], []
    cy = course.H; crs = dict(s=course.S, q=course.Q, t=cy, y=cy, w=np.full(len(cy), 1.0), fix=(np.arange(len(cy)), cy), hw=course.HW, air=course.air, lay=course.lay, closed=False, nodes=course.nodes,
                              gmax=9.0, bend=np.zeros(len(cy)))
    net = [crs] + geo; lk, apart, over = links(net)          # (the course is road 0: its heights are given)
    steep, its = network_heights(net, lk, over); crs['y'] = cy; hf = Heights(net, lk); at_node.clear()
    if len(over[0]): z = hf.y[over[0]] - hf.y[over[1]]; log('roads one over the other without a junction: %d pairs of cross-sections, room below the bridge %.1f m or more' % (len(z), z.min()))
    # different sheets side by side: both get narrower, in proportion, so that a strip of ground stays between them
    A = np.concatenate([_tangent(r['q'], r['closed']) for r in net]); A = np.c_[A[:, 1], -A[:, 0]]; cap = np.full((2, len(hf.Q)), 99.0)
    i_, j_, f_ = np.r_[apart[0], apart[1]], np.r_[apart[1], apart[0]], np.r_[apart[2], apart[2]]; side = np.where(((hf.Q[j_] - hf.Q[i_]) * A[i_]).sum(1) > 0, 0, 1)
    d_ = np.where(hf.sid[j_] == 0, f_ * (hf.hw[i_] + hf.hw[j_]) - hf.hw[j_], f_ * hf.hw[i_]); np.minimum.at(cap, (side, i_), np.maximum(d_ - 0.12, 0.8))
    log('side roads: heights of %d roads solved together, %.0f m at the slope limit (%d rounds)' % (len(geo), steep * GRID, its + 1))
    for gi, G in enumerate(geo, 1):      # --- cross-sections, the most important road first
        p, s, q, hw, air, closed, on_course, node_s = (G[k] for k in ('p', 's', 'q', 'hw', 'air', 'closed', 'on_course', 'node_s'))
        shared = defaultdict(list)       # placed road -> positions of the common nodes along this one
        for n, sn in zip(p['nodes'], node_s):
            for k in at_node[n]:
                if sn not in shared[k]: shared[k].append(sn)
        # --- cross-sections: every 2 m, every metre where it touches other roads
        fine = np.arange(0, s[-1], 0.5); qf = np.c_[np.interp(fine, s, q[:, 0]), np.interp(fine, s, q[:, 1])]; add = np.zeros(len(fine))
        busy = np.zeros(len(s), bool); i_ = np.r_[lk[0], lk[1]] - hf.off[gi]; busy[i_[(i_ >= 0) & (i_ < len(s))]] = True
        bs = np.interp(fine, s, busy.astype(float)) > 0; R = 2.0 if p['rank'] >= RANK['service'] else 3.5
        own = []                         # this road ends on itself: the rest of it is the road it joins
        if not closed:
            for sn, nd in ((0.0, p['nodes'][0]), (s[-1], p['nodes'][-1])):
                far = np.abs(s - sn) > 10.0
                if p['nodes'].count(nd) > 1 and far.sum() > 3:
                    t_ = _tangent(q, False)[far]; own.append((sn, Surface(dict(q=q[far], tg=t_, lf=np.c_[t_[:, 1], -t_[:, 0]], wl=hw[far], wr=hw[far], y=G['y'][far], yl=G['y'][far], yr=G['y'][far], s=s[far]))))
        def mouth(e, sn, r):
            """rounded corners: the road widens by up to r where it meets the edge of the other one"""
            m = (np.abs(fine - sn) < REACH) & (e > -1.6) & (e < r + 2.0)
            sl = np.abs(np.gradient(e, fine)) if len(fine) > 2 else np.ones(len(fine)); sl = np.median(sl[m]) if m.any() else 1.0
            x = np.clip(e, 0, r); add[:] = np.maximum(add, (r - np.sqrt(np.maximum(r * r - (r - x) ** 2, 0))) * min(1.0, sl) * (np.abs(fine - sn) < REACH))
        for sn in on_course if not G['rail'] else ():
            e, _, ci = course(qf); r = R + 1.0; e = np.where(course.is_end(ci), 99.0, e)       # (the road going on after the end is not a junction)
            mouth(e, sn, r); m = np.where((np.abs(fine - sn) < REACH) & (e < 0.6) & (e > -0.6))[0]
            for grp in np.split(m, np.where(np.diff(m) > 1)[0] + 1):
                if len(grp): mouths.append((qf[grp[len(grp) // 2]], float(np.interp(fine[grp[0]], s, hw)) + 0.6 * r))
        for k in shared if not G['rail'] else ():
            e = placed[k][1].at(qf)[0]
            for sn in shared[k]:
                nd = {n for n, x in zip(p['nodes'], node_s) if x == sn}; ot = placed[k][0]['nodes']
                if not (sn in (0, node_s[-1]) and nd & {ot[0], ot[-1]} and not nd & set(ot[1:-1])): mouth(e, sn, R)       # (two roads one after the other: no junction)
        for sn, sf in own: mouth(sf.at(qf)[0], sn, R)
        e, _, _ = pkg(qf); bs |= (e > -1.6) & (e < 5.0); on_pkg = bool((e < 0.3).any())
        bs[1::2] = False; rs = np.unique(np.round(np.r_[s, fine[bs]], 3)); rs = rs[np.r_[True, np.diff(rs) > 0.35]]
        if rs[-1] < s[-1] - 1e-3: rs[-1] = s[-1]
        q = np.c_[np.interp(rs, s, q[:, 0]), np.interp(rs, s, q[:, 1])]; y = np.interp(rs, s, G['y']); hw = np.interp(rs, s, hw)
        ad = np.interp(rs, fine, add) if len(fine) > 1 else np.zeros(len(rs)); air = np.interp(rs, s, air.astype(float)) > 0.5
        if closed: q[-1] = q[0]
        ei = np.clip(np.searchsorted(node_s, rs, 'right') - 1, 0, len(p['wids']) - 1); wid = _ids(p['wids'])[ei]
        tg = _tangent(q, closed); lf = np.c_[tg[:, 1], -tg[:, 0]]
        for a in arms:                   # last cross-section exactly along the end of the arm
            if not any(w in a['wids'] for w in p['wids']): continue
            d = np.linalg.norm(q - a['E'], axis=1); b = np.clip(1 - d / 6.0, 0, 1)[:, None]; j = int(np.argmin(d))
            if d[j] > 1.5: continue
            nl = np.array([a['out'][1], -a['out'][0]]); nl = nl if nl @ lf[j] >= 0 else -nl; lf = _unit(lf * (1 - b) + nl * b)
        for nd, sn in zip(p['nodes'], node_s):
            if nd in (ends or {}): b = np.clip(1 - np.abs(rs - sn) / 8.0, 0, 1)[:, None]; nl = ends[nd][1]; lf = _unit(lf * (1 - b) + (nl if nl @ lf[int(np.argmin(np.abs(rs - sn)))] >= 0 else -nl) * b)
        ang = np.unwrap(np.arctan2(tg[:, 1], tg[:, 0])); kap = gaussian_filter1d(np.gradient(ang, rs), 1.0) if len(rs) > 2 else np.zeros(len(rs))
        lim = 0.9 / np.maximum(np.abs(kap), 1e-3); wl, wr = hw + ad, hw + ad            # inside of a tight bend: no folds
        wl = np.where(kap < 0, np.minimum(wl, lim), wl); wr = np.where(kap > 0, np.minimum(wr, lim), wr); n = len(q)
        cl, cr = (np.interp(rs, s, minimum_filter1d(c_[hf.off[gi]:hf.off[gi + 1]], 3)) for c_ in cap); wl, wr = np.minimum(wl, cl), np.minimum(wr, cr)
        if walls is not None and not G['rail']:
            hl, hr = between_walls(walls, q, tg, lf, rs, wl, wr, air); stat['walls'] += float(np.gradient(rs)[(hl < wl - 0.05) | (hr < wr - 0.05)].sum()); wl, wr = np.minimum(wl, hl), np.minimum(wr, hr)
        # --- another sheet right next to a widened corner: narrower, so that they do not touch
        near_r = [(0, course, lambda V: course(V)[:2], course.lo, course.hi)] + [(r['gi'], sf, lambda V, sf=sf: sf.at(V)[:2], sf.lo, sf.hi) for r, sf in placed]
        lo, hi = q.min(0) - 7, q.max(0) + 7; near_r = [x for x in near_r if not ((x[3] > hi).any() or (x[4] < lo).any())]
        for m_, sf, f, _, _ in near_r:
            mu = hf.links_of(gi, rs, m_); ec, hc = f(q)
            for w_e, sg in ((wl, 1), (wr, -1)):
                e, h = f(q + lf * (w_e * sg)[:, None]); m = (e < 0.15) & (ec > 0.3) & (mu <= 0) & ~air & (np.abs(h - y) < 4.0)
                if m.any(): w_e[m] = np.maximum(w_e[m] - (0.15 - e[m]), 1.1)
        of = np.stack([wl, wl / 2, np.zeros(n), -wr / 2, -wr]); V = (q + lf * of[:, :, None]).reshape(-1, 2)      # 5 lines of points, left to right
        sv = np.tile(rs, 5); n5 = 5 * n
        # --- one height function for every road (see Heights); the surface of the course and of the roundabouts rules on theirs
        yv = hf.at(V, gi, sv, skip=(0,)); inside = np.full(n5, 99.0); far_ = np.tile(5.0 + 4.0 * np.clip(np.abs(np.gradient(y, rs)) / 0.10, 0, 1), 5); fade = lambda e: (lambda b: b * b * (3 - 2 * b))(np.clip(1 - e / far_, 0, 1))          # (steep lanes: a longer curve)
        e, h, _ = course(V); mu = hf.links_of(gi, rs, 0) * (e.reshape(5, n) < 99).all(0)          # (99: a roundabout is there instead of the course)
        for o_ in (1, -1):               # a contact that begins at once (next to a roundabout): over 6 m
            m_, r_ = mu[::o_], rs[::o_]
            for i in range(1, n): m_[i] = min(m_[i], m_[i - 1] + abs(r_[i] - r_[i - 1]) / 6.0)
        mu = np.tile(mu, 5); b = np.minimum(mu * (1 + 3 * np.clip((0.6 - e) / 0.6, 0, 1)), 1) * fade(e); u_ = np.clip((e - 0.5) / 3.0, 0, 1); hx = np.where(e > 0.5, h * (1 - u_) + course.around(V) * u_, h); yv = yv * (1 - b) + hx * b
        inside = np.where(mu > 0, e, inside)
        if on_pkg:                       # (outside of the ring: the difference at its edge fades, the ramp of the arm is already in the heights of the road)
            e, h, _ = pkg(V); b = fade(e); tc_ = rs[(e.reshape(5, n) < 0.3).any(0)]
            b = b * (np.clip((14 - np.abs(sv[:, None] - tc_[None]).min(1)) / 6, 0, 1) if len(tc_) else 0)          # (a lane that only runs beside it keeps its own height)
            for g_ in np.arange(n5).reshape(5, n):
                on_ = g_[e[g_] < 0.3]; o_ = g_[(e[g_] >= 0.3) & (b[g_] > 0)]
                if len(on_) and len(o_): j_ = on_[np.abs(sv[o_][:, None] - sv[on_][None]).argmin(1)]; h[o_] = yv[o_] + np.where(np.abs(sv[o_] - sv[j_]) < 14, h[j_] - yv[j_], h[o_] - yv[o_])
            yv = yv * (1 - b) + h * b; inside = np.minimum(inside, e)
        for m_, sf, f, _, _ in near_r[1 if near_r and near_r[0][0] == 0 else 0:]:
            mu = np.tile(hf.links_of(gi, rs, m_), 5)
            if (mu > 0).any(): e = np.where(mu > 0, f(V)[0], 99.0); inside = np.minimum(inside, e)
        for sn, sf in own: e = np.where(np.abs(sv - sn) < 10, sf.at(V)[0], 99.0); inside = np.minimum(inside, e)
        # --- what is built: near the course, not where another road already is, not through the course on another level
        ok = near(q, wid); e, h, ci = course(q); band = (e < 1.2) & ~np.array([any(abs(a_ - sn) < REACH for sn in on_course) for a_ in rs]); dz = y - h
        lvl = band & (air | course.bridge(ci)); hit = lvl & (np.abs(dz) < 4.4); stat['over'] += int((lvl & ~hit).any()); stat['cut'] += int(hit.any()); ok &= ~hit
        deep = air & np.array([tag(w).get('tunnel') not in (None, 'no', 'building_passage') for w in wid]) & (ground(q) - y > 4.5)     # inside the mountain: nothing to see
        under = np.zeros(n, bool)        # a short passage under the course with room for a car: built open (see build_underpasses)
        for g_ in np.split(np.arange(n), np.where(np.diff(deep.astype(int)) != 0)[0] + 1):
            on_ = g_[e[g_] < 0.5]
            if deep[g_[0]] and rs[g_[-1]] - rs[g_[0]] < 30 and len(on_) and not course.bridge(ci[on_]).any() and dz[on_].max() < -3.7: under[g_] = True
        deep &= ~under; ok &= ~deep; stat['deep'] += float(np.diff(rs)[deep[:-1]].sum()); cutting = np.zeros(n, bool)
        for g_ in np.split(np.arange(n), np.where(np.diff(air.astype(int)) != 0)[0] + 1):        # the way in to a real tunnel is a cutting: the ground is shaped around it
            if (deep | under)[g_].any(): cutting[g_] = True
        Y5 = yv.reshape(5, n).copy(); ins = inside.reshape(5, n)
        if not closed and not G['rail']: stat['soft'] += soften(Y5, ins, rs, [x for x in node_s if 0.5 < x < s[-1] - 0.5], air | under)
        yl, yr = Y5[0], Y5[4]
        flat = yl + (yr - yl) * (of[0] - of) / np.maximum(wl + wr, 0.1); bent = ((np.abs(Y5 - flat) > 0.004) | (ins < 0.5)).any(0); Y5 = np.where(bent, Y5, flat)
        r = dict(q=q, tg=tg, lf=lf, wl=wl, wr=wr, y=(yl * wr + yr * wl) / (wl + wr), yl=yl, yr=yr, s=rs, air=air, nodes=p['nodes'], gi=gi)
        placed.append((r, Surface(r)))
        for nd in set(p['nodes']): at_node[nd].append(len(placed) - 1)
        if G['rail'] and rails is not None: rails.append(dict(q=q, lf=lf, tg=tg, s=rs, y=r['y'], air=air & ~cutting, ok=ok, out=ins[1:4].min(0), tags=[tag(w) for w in wid]))
        quad = ok[:-1] & ok[1:] & ~((ins[:, :-1] < -OVER).all(0) & (ins[:, 1:] < -OVER).all(0))       # (the part under another road is cut off by the builder)
        km = [(kind(tag(w)), bool(a_)) for w, a_ in zip(wid[:-1], (air & ~cutting)[:-1])]
        j = 0
        while j < n - 1:
            if not quad[j]: j += 1; continue
            e_ = j
            while e_ + 1 < n - 1 and quad[e_ + 1] and km[e_ + 1] == km[j]: e_ += 1
            sl = slice(j, e_ + 2)
            strips.append(dict(q=q[sl].copy(), lf=lf[sl].copy(), tg=tg[sl].copy(), sl=rs[sl].copy(), wl=wl[sl].copy(), wr=wr[sl].copy(), hw=hw[sl].copy(),
                               wdt=float(np.median(hw[sl])), yl=yl[sl].copy(), yr=yr[sl].copy(), y5=Y5[:, sl].copy(), bent=bent[sl].copy(), e5=ins[:, sl].copy(), mname=km[j][0], bridge=km[j][1], under=under[sl].copy(), wid=wid[sl].copy(), ends=(j == 0, e_ + 2 >= n),
                               portal=(j > 0 and bool(deep[j - 1]), e_ + 2 < n and bool(deep[e_ + 2]))))       # the tunnel begins right before / after this strip
            j = e_ + 1
    log('side roads: %d OSM ways joined into %d roads, %d strips, %.1f km; %d pass over / under the course, %d cut there (not enough height), %.0f m in tunnels, %.0f m narrowed between houses, %d ends softened' % (
        len(ways), len(placed), len(strips), sum(s_['sl'][-1] - s_['sl'][0] for s_ in strips) / 1000, stat['over'], stat['cut'], stat['deep'], stat['walls'], stat['soft']))
    return strips, mouths


def clip(P, UV, I, e):
    """triangles cut along e = -OVER: a road ends exactly at the edge of the one it joins, so every point of asphalt belongs to
    one road only. -> new points are appended, the old ones keep their index"""
    I = I.reshape(-1, 3); v = e + OVER; out = v[I] < 0; k = out.sum(1); keep = [I[k == 0]]; P, UV = list(P), list(UV); cut = {}

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in cut:
            f = v[a] / (v[a] - v[b]); p = P[a] + (P[b] - P[a]) * f; P.append(p); UV.append(UV[a] + (UV[b] - UV[a]) * f); cut[key] = len(P) - 1
        return cut[key]
    for t, o in zip(I[(k == 1) | (k == 2)], out[(k == 1) | (k == 2)]):
        r = int(np.argmax(o)) if o.sum() == 1 else int(np.argmin(o)); a, b, c = np.roll(t, -r)
        if o.sum() == 1: m, n = mid(b, a), mid(c, a); keep.append([[m, b, c], [m, c, n]])      # a is under the other road
        else: keep.append([[a, mid(a, b), mid(a, c)]])                                             # only a is outside
    return np.array(P), np.array(UV), np.concatenate(keep).ravel()


def no_crumbs(st, P, I, UV):
    """A road starts at the middle of the one it joins, and with a sharp angle a corner of it can come out on the far side: such a
    crumb (< 4 m2, < 3 m long, at the very end of a road) is left out. -> the corrected strip, or None if there is nothing to do"""
    I = I.reshape(-1, 3); _, w = np.unique(np.round(P[:, [0, 2]], 3), axis=0, return_inverse=True); T = w.ravel()[I]; m = int(T.max()) + 1; s = st['sl']; n = len(s); sl = UV[:, 1] * 12
    c = connected_components(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (m, m)), directed=False)[1][T[:, 0]]
    a, b = P[I[:, 1]] - P[I[:, 0]], P[I[:, 2]] - P[I[:, 0]]; area = np.bincount(c, np.abs(a[:, 0] * b[:, 2] - a[:, 2] * b[:, 0]) / 2); big = int(area.argmax())
    if area[big] < 8 or len(area) < 2: return None
    r = {int(k): (sl[I[c == k]].min(), sl[I[c == k]].max()) for k in np.unique(c)}; lo, hi = r.pop(big); crumb = lambda k: area[k] < 4 and r[k][1] - r[k][0] < 3; mid = lambda k: sum(r[k]) / 2; j0, j1 = 0, n
    F = [k for k in r if mid(k) < lo] if st['ends'][0] else []; L = [k for k in r if mid(k) > hi] if st['ends'][1] else []       # before and after the main piece: the strip gets shorter
    if F and all(map(crumb, F)): j0 = max(int(np.searchsorted(s, lo, 'right')) - 1, 0)
    if L and all(map(crumb, L)): j1 = min(int(np.searchsorted(s, hi, 'left')) + 1, n)
    if j1 - j0 < 2: j0, j1 = 0, n
    st = dict({k: (v[:, j0:j1] if k in ('y5', 'e5') else v[j0:j1]).copy() if isinstance(v, np.ndarray) else v for k, v in st.items()}); s, done = st['sl'], j1 - j0 < n
    for k in r:                         # beside the main piece: that half gets narrower, so that its edge stays inside the other road
        if not crumb(k) or not ((st['ends'][0] and r[k][0] < s[0] + 2) or (st['ends'][1] and r[k][1] > s[-1] - 2)): continue
        u = UV[I[c == k], 0]; e, m_, wd, yy = (0, 1, 'wl', 'yl') if u.max() < 0.5 else (4, 3, 'wr', 'yr')
        if (e == 4 and u.min() <= 0.5) or np.abs(u - 0.5).min() * 2 * st[wd].min() < 1.0: continue          # (where cars drive the asphalt stays)
        for j in np.where((s > r[k][0] - 2.1) & (s < r[k][1] + 2.1))[0]:
            v = st['e5'][[2, m_, e], j]
            if v[0] > -0.3 or v[2] <= -0.1: continue
            t = 0.5 * (-0.1 - v[0]) / (v[1] - v[0]) if v[1] > -0.1 else 0.5 + 0.5 * (-0.1 - v[1]) / (v[2] - v[1]); f = [0, .5, 1]
            for q in ('y5', 'e5'): x = st[q][[2, m_, e], j].copy(); st[q][m_, j], st[q][e, j] = np.interp(t / 2, f, x), np.interp(t, f, x)
            st[wd][j] *= t; st[yy][j] = st['y5'][e, j]; st['bent'][j] = True; done = True
    return dict(st, tidy=True) if done else None


def weld(strips, fixed=None):
    """points cut along the edge of another road take the height of its triangles there, to the millimetre
    (fixed: triangles of the course, the most important road)"""
    fixed = np.zeros((0, 3, 3)) if fixed is None else fixed
    T = np.concatenate([fixed] + [st['P'][st['I'].reshape(-1, 3)] for st in strips]); sid = np.concatenate([np.full(len(fixed), -1)] + [np.full(len(st['I']) // 3, k) for k, st in enumerate(strips)])
    own = np.concatenate([np.full((len(fixed), 3), -1)] + [st['I'].reshape(-1, 3) for st in strips]); R = Rays(T, sid); pt = [(k, i) for k, st in enumerate(strips) for i in range(5 * len(st['q']), len(st['P']))]
    if not pt: return 0.0
    pt = np.array(pt); V = np.array([strips[k]['P'][i] for k, i in pt]); r, t, y = R.hits(V[:, 0], V[:, 2]); worst = 0.0
    ok = (np.abs(y - V[r, 1]) < 0.8) & ~((sid[t] == pt[r, 0]) & (own[t] == pt[r, 1][:, None]).any(1)); r, t, y = r[ok], t[ok], y[ok]
    o = np.lexsort((sid[t], r)); r, t, y = r[o], t[o], y[o]; first = np.r_[True, r[1:] != r[:-1]] if len(r) else np.zeros(0, bool)
    for a, b in zip(r[first], y[first]): k, i = pt[a]; worst = max(worst, abs(strips[k]['P'][i, 1] - b)); strips[k]['P'][i, 1] = b - 0.003
    return worst
