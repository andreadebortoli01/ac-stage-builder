"""Italian co-driver pace notes from the stage geometry + CSP script that shows them in game.
Method adapted from OpenLaps (notas.py, MIT License, (c) The OpenLaps contributors)."""
import json
import numpy as np
from scipy.ndimage import gaussian_filter1d

GRADI = ((14.0, 1), (24.0, 2), (40.0, 3), (70.0, 4), (120.0, 5), (220.0, 6))   # min radius (m) -> grade
GIRO_MIN = 9.0
TORNANTE = (125.0, 22.0)     # min turn (deg), max radius (m)
LUNGA = 70.0
UNITE = 28.0                 # closer than this -> linked ("e")
DOSSO = (0.07, 0.13)         # slope drop over 30 m for crest / jump


def _runs(mask):
    c = np.flatnonzero(np.diff(np.concatenate([[False], mask, [False]]).astype(np.int8)))
    return list(zip(c[::2], c[1::2] - 1))


def compute(x, z, h, s0=0.0):
    """x, z: horizontal coords (any right-handed plane), h: height; ~uniform spacing. Returns notes with 'd' in metres
    from the first point (+ s0)."""
    P = np.c_[x, z, h].astype(float)
    if len(P) < 30: return []
    step = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(step)])
    u = np.arange(0.0, s[-1], 1.0)
    X, Y, Z = (np.interp(u, s, P[:, k]) for k in range(3))
    X, Y = gaussian_filter1d(X, 3.0, mode='nearest'), gaussian_filter1d(Y, 3.0, mode='nearest')
    hd = np.unwrap(np.arctan2(np.gradient(Y), np.gradient(X)))
    curv = gaussian_filter1d(np.gradient(hd), 3.0, mode='nearest')
    notes = []
    lim = 1.0 / GRADI[-1][0]
    for sign in (1, -1):
        runs = []
        for a, b in _runs(curv * sign > lim):
            if runs and a - runs[-1][1] < 18: runs[-1] = (runs[-1][0], b)
            else: runs.append((a, b))
        for a, b in runs:
            turn = abs(np.degrees(hd[b] - hd[a]))
            if turn < GIRO_MIN or b - a < 4: continue
            k = np.abs(curv[a:b + 1])
            radius = 1.0 / max(float(np.percentile(k, 90)), 1e-6)
            grade = next((g for r, g in GRADI if radius <= r), None)
            if grade is None: continue
            n = {'d': float(u[a]), 'fin': float(u[b]), 'tipo': 'curva', 'lato': sign, 'grado': grade, 'raggio': round(radius, 1),
                 'giro': round(turn), 'lungo': round(float(b - a))}
            if turn >= TORNANTE[0] and radius <= TORNANTE[1]: n['tornante'] = True
            elif b - a >= LUNGA and turn >= 45: n['lunga'] = True
            if b - a >= 24 and not n.get('tornante'):
                t = (b - a) // 3; ini, fin = float(k[:t].mean()), float(k[-t:].mean())
                if fin > 1.45 * ini: n['stringe'] = True
                elif ini > 1.45 * fin: n['apre'] = True
            notes.append(n)
    zs = gaussian_filter1d(Z, 4.0, mode='nearest'); sl = np.gradient(zs)
    if len(sl) > 40:
        drop = sl[:-30] - sl[30:]
        for a, b in _runs(drop > DOSSO[0]):
            i = a + int(np.argmax(drop[a:b + 1]))
            notes.append({'d': float(u[min(i + 10, len(u) - 1)]), 'fin': float(u[min(i + 20, len(u) - 1)]), 'tipo': 'dosso', 'salto': bool(drop[i] > DOSSO[1])})
    notes.sort(key=lambda n: n['d'])
    notes.append({'d': float(u[-1]), 'fin': float(u[-1]), 'tipo': 'arrivo'})
    for n in notes: n['testo'] = _text(n)
    for a, b in zip(notes[:-1], notes[1:]): a['dopo'] = round(max(0.0, b['d'] - a['fin']))
    for n in notes: n['d'] = round(n['d'] + s0, 1); n['fin'] = round(n['fin'] + s0, 1)
    return notes


def _text(n):
    if n['tipo'] == 'curva':
        side = 'sinistra' if n['lato'] > 0 else 'destra'
        if n.get('tornante'): return 'Tornante %s' % side
        t = '%s %d' % (side.capitalize(), n['grado'])
        if n.get('lunga'): t += ' lunga'
        if n.get('stringe'): t += ', stringe'
        elif n.get('apre'): t += ', apre'
        return t
    if n['tipo'] == 'dosso': return 'Salto' if n.get('salto') else 'Dosso'
    return 'Arrivo'


def _dist(m): return int(round(m / 10.0) * 10) if m < 100 else int(round(m / 50.0) * 50)


def link(n):
    h = n.get('dopo')
    if h is None: return ''
    return 'e' if h < UNITE else '%d' % _dist(h)


def road_book(notes, title='', s0=0.0):
    L = ['Note del copilota' + (' - ' + title if title else ''), '',
         ' km    nota                                   distanza dalla successiva', '-' * 70]
    for n in notes:
        lk = link(n)
        L.append('%5.2f  %-38s %s' % ((n['d'] - s0) / 1000, n['testo'], 'e (unite)' if lk == 'e' else (lk + ' m' if lk else '')))
    L += ['', 'Gradi: 1 molto chiusa ... 6 quasi piena. Calcolate dal tracciato: verificale in ricognizione.']
    return '\n'.join(L) + '\n'


_LUA = """-- Note del copilota (generate): mostrate con i messaggi di AC circa 4 s prima (almeno 40 m).
-- Metodo adattato da OpenLaps (MIT). Richiede Custom Shaders Patch.
local note = {
%s
}
local nxt, last = 1, -1
function script.update(dt)
  local ok = pcall(function ()
    local car, sim = ac.getCar(0), ac.getSim()
    if not car or sim.isReplayActive or sim.isPaused then return end
    local pos = car.splinePosition * sim.trackLengthM
    if pos < last - 60 then nxt = 1 end
    last = pos
    while nxt <= #note and note[nxt][1] < pos - 5 do nxt = nxt + 1 end
    local n = note[nxt]
    if n and n[1] - pos <= math.max(40, car.speedKmh / 3.6 * 4) then
      ac.setMessage(n[2], n[3], nil, 3.5)
      nxt = nxt + 1
    end
  end)
  if not ok then script.update = function () end end
end
"""


def lua(notes):
    rows = []
    for i, n in enumerate(notes):
        lk = link(n); after = notes[i + 1]['testo'] if i + 1 < len(notes) else ''
        det = '' if not after else ('e %s' % after if lk == 'e' else '%s m - %s' % (lk, after))
        rows.append('  {%.1f, %s, %s},' % (n['d'], json.dumps(n['testo'], ensure_ascii=False), json.dumps(det, ensure_ascii=False)))
    return _LUA % '\n'.join(rows)
