"""Adaptive road: carriageway width and painted lines along the course (pure functions, no I/O).

Width: config `widths` > OSM width tags > OSM lanes > road class. The last two are estimates, so they are also
adapted to the place: wider in tight bends, narrower between buildings, a slow drift of a few cm.
Lines: Italian road code regulations, DPR 495/1992 art. 138 and 141 (dash / gap lengths, line widths, 30 m minimum
for a solid line).
"""
import re
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

CLASS_W = {'motorway': 11.2, 'trunk': 9.8, 'primary': 8.0, 'secondary': 6.5, 'tertiary': 6.0, 'unclassified': 5.2, 'residential': 5.0,
           'service': 4.2, 'track': 3.8}
NONE, EDGE, DASHED, SOLID = 0, 1, 2, 3            # line layout of a sample (DASHED / SOLID have edge lines too)


def metres(v):
    """OSM length -> metres: '5.5', '5,5', '5.5 m', "18'"; None when missing or not a plausible carriageway"""
    m = re.match(r"^\s*(\d+(?:[.,]\d+)?)\s*(m|metres|meters|ft|')?\s*$", str(v or ''), re.I)
    if not m: return None
    x = float(m.group(1).replace(',', '.')) * (0.3048 if (m.group(2) or '').lower() in ('ft', "'") else 1)
    return x if 2.0 <= x <= 20.0 else None


def lanes(t):
    try: return int(float(t.get('lanes', '')))
    except ValueError: return 0


def base_width(t, name='', ref='', widths=None):
    """(width in m, known) - known is False when the width is only an estimate"""
    for k, v in (widths or {}).items():
        if k in (ref, name): return float(v), True
    for k in ('width:carriageway', 'width', 'est_width'):
        x = metres(t.get(k))
        if x: return x, k != 'est_width'
    w = CLASS_W.get(t.get('highway'), 5.4); n = lanes(t)
    if n == 1: w = min(w, 4.0)
    elif n == 2: w = max(w, 5.5)
    elif n > 2: w = max(w, 3.25 * n)
    return w, False


def adapt_width(w, known, kappa, clear, step, seed=11):
    """per-sample width. clear = distance from the centreline to the nearest building (inf if none)"""
    w = np.asarray(w, float).copy(); est = ~np.asarray(known, bool); n = len(w); sg = lambda m: m / step
    w = gaussian_filter1d(w, sg(20), mode='nearest')
    drift = gaussian_filter1d(np.random.default_rng(seed).normal(size=n), sg(60), mode='nearest')
    drift *= 0.12 / max(drift.std(), 1e-9)
    k = np.abs(kappa)
    bend = np.where(k > 1 / 100.0, np.minimum(45.0 * k, 2.0), 0.0)               # 45 / R, at most 2 m
    est = gaussian_filter1d(est.astype(float), sg(10), mode='nearest')
    out = w + est * (np.clip(drift, -0.25, 0.25) + gaussian_filter1d(bend, sg(10), mode='nearest'))
    cap = np.maximum(2 * (np.asarray(clear, float) - 0.9), 4.4)                  # 0.9 m off the walls, never under 4.4 m
    tight = cap < out; cap = np.minimum(cap, out)          # (the smoothing below must not see the open road as 'infinite')
    if tight.any():
        cap = gaussian_filter1d(minimum_filter1d(cap, max(3, int(sg(16)))), sg(5), mode='nearest')
        out = np.where(est > 0.5, np.minimum(out, np.maximum(cap, 4.4)), out)
    return out


def fit_heights(D, cross, step, side=5.0, vert=0.7, curve=0.0005):
    """height profile of a road from the ground heights D under its centreline. On a hillside the 10 m DTM does not know the shelf of the
    road, and a few metres sideways change the height: a sample counts less where the ground is steep across the road (cross, rise over run).
    side = sideways uncertainty (m), vert = error of the DTM on flat ground (m), curve = usual change of gradient per metre.
    Checked on 11 roads in Lombardy against the 5 m survey of the region: the error of the gradient falls by a third"""
    D = np.asarray(D, float); n = len(D)
    if n < 5: return D.copy()
    s = np.sqrt(vert ** 2 + (side * np.abs(np.broadcast_to(cross, n))) ** 2); w = np.ones(n)
    K = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n)); K = (K.T @ K) / (step ** 4 * curve ** 2)
    for _ in range(4):
        W = w / s ** 2; H = spsolve((diags(W) + K).tocsc(), W * D); w = 1 / np.maximum(np.abs(H - D) / s / 1.5, 1)          # (walls and banks do not pull)
    return H


def _runs(a):
    b = np.r_[0, np.where(np.diff(a) != 0)[0] + 1, len(a)]
    return list(zip(b[:-1], b[1:]))


def _drop_short(a, nmin):
    """merge runs shorter than nmin samples into the longer neighbour"""
    a = a.copy()
    while True:
        r = _runs(a)
        short = [(e - s, i) for i, (s, e) in enumerate(r) if e - s < nmin]
        if len(r) < 2 or not short: return a
        _, i = min(short); s, e = r[i]
        nb = [r[j] for j in (i - 1, i + 1) if 0 <= j < len(r)]
        a[s:e] = a[max(nb, key=lambda q: q[1] - q[0])[0]]


def layout(w, tags, kappa, step):
    """line layout of every sample (NONE / EDGE / DASHED / SOLID)"""
    n = len(w); ws = gaussian_filter1d(np.asarray(w, float), 25 / step, mode='nearest')
    centre = np.zeros(n, bool); on = False
    for i in range(n):                                # two lanes of 2.75 m, with hysteresis
        on = ws[i] >= (5.25 if on else 5.5); centre[i] = on
    hw = np.array([t.get('highway', '') for t in tags]); ln = np.array([lanes(t) for t in tags])
    nomark = np.array([t.get('lane_markings') == 'no' for t in tags])
    main = np.isin(hw, ['primary', 'secondary', 'tertiary'])
    edge = main | ((hw == 'unclassified') & (ws >= 4.6)) | centre
    centre &= (ln != 1) & ~np.isin(hw, ['service', 'track'])
    out = np.where(centre, DASHED, np.where(edge, EDGE, NONE))
    out[nomark] = NONE
    out = _drop_short(out, int(60 / step))
    k = gaussian_filter1d(np.abs(kappa), 6 / step, mode='nearest')
    solid = _drop_short((k > 1 / 90.0).astype(int), int(30 / step)).astype(bool)  # bends without visibility, runs >= 30 m
    out[solid & (out == DASHED)] = SOLID
    for s, e in _runs(out):                           # a solid piece cut short by a layout change
        if out[s] == SOLID and (e - s) * step < 30: out[s:e] = DASHED
    return out


def dashes(lay, urban, S):
    """painted intervals [(s0, s1)] of the centre line: solid; 3/3 in towns, 3/4.5 outside, 4.5/1.5 before a solid line"""
    out = []; r = _runs(np.asarray(lay))
    for j, (s, e) in enumerate(r):
        a, b = S[s], S[min(e, len(S) - 1)]
        if lay[s] == SOLID: out.append((a, b)); continue
        if lay[s] != DASHED: continue
        w0 = a + 30 if j > 0 and lay[r[j - 1][0]] == SOLID else a                 # both directions get the warning dashes
        w1 = b - 30 if j < len(r) - 1 and lay[r[j + 1][0]] == SOLID else b
        x = a
        while x < b:
            i = min(int(np.searchsorted(S, x)), len(S) - 1)
            on, off = (4.5, 1.5) if x < w0 or x >= w1 else ((3.0, 3.0) if urban[i] else (3.0, 4.5))
            out.append((x, min(x + on, b))); x += on + off
    return out
