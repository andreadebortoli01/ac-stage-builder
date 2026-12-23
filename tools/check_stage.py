"""Quality report of a built stage: grades, crests/dips, deviation from the DTM, tight bends.
usage: python tools/check_stage.py <id>   -> build/tracks/<id>_report.txt + <id>_profile.png
Open world: the whole main road, without the warnings about what a timed stage should not have (tight bends, steep climbs)"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WORK as ROOT
sid = sys.argv[1]
d = np.load(os.path.join(ROOT, 'build', 'tracks', sid + '_centerline.npz'))
S, H, Hd, K = d['S'], d['H'], d['H_dtm'], d['KAPPA']; i0, i1 = int(d['I_START']), int(d['I_FINISH'])
ZONE = d['zone'] if 'zone' in d.files else None; GRADE = 15 if ZONE is None else 25          # over 25 % not even a village lane: wrong heights
if ZONE is not None: i0, i1 = np.where((d['CX'] >= ZONE[0]) & (d['CX'] <= ZONE[1]) & (d['CZ'] >= ZONE[2]) & (d['CZ'] <= ZONE[3]))[0][[0, -1]]     # the car starts half way along it
s = S[i0:i1 + 1] - S[i0]; h = H[i0:i1 + 1]; hd = Hd[i0:i1 + 1]; k = K[i0:i1 + 1]
g = np.gradient(h, s) * 100
vc = np.gradient(np.gradient(h, s), s)                         # 1/m  (vertical curvature)
warn = []
def runs(mask):
    idx = np.where(mask)[0]
    return [] if not len(idx) else np.split(idx, np.where(np.diff(idx) > 3)[0] + 1)
for r in runs(np.abs(g) > GRADE):
    warn.append('grade %.1f%% at km %.2f-%.2f' % (np.abs(g[r]).max(), s[r[0]] / 1000, s[r[-1]] / 1000))
for r in runs(np.abs(vc) > 1 / 60.0):
    kind = 'crest' if vc[r].mean() < 0 else 'dip'
    warn.append('sharp %s (radius %.0f m) at km %.2f' % (kind, 1 / np.abs(vc[r]).max(), s[r[0]] / 1000))
for r in runs(np.abs(h - hd) > 4.0):
    warn.append('road %.1f m away from the DTM at km %.2f-%.2f (cut/fill or bridge?)' % (np.abs(h - hd)[r].max(), s[r[0]] / 1000, s[r[-1]] / 1000))
for r in runs(np.abs(k) > 1 / 6.0) if ZONE is None else ():
    warn.append('very tight bend (radius %.1f m) at km %.2f' % (1 / np.abs(k[r]).max(), s[r[0]] / 1000))
lines = ['%s: %.2f km, elevation %.0f -> %.0f m (min %.0f, max %.0f), max grade %.1f%%' % (
    str(d['name']), s[-1] / 1000, h[0], h[-1], h.min(), h.max(), np.abs(g).max())]
if ZONE is not None:
    from check_roads import square_roads, road_km
    qa = os.path.join(ROOT, 'build', 'tracks', sid + '_qa.json'); km = road_km(square_roads(d, json.load(open(qa)) if os.path.exists(qa) else {}))
    lines = ['%s: open world %.0f x %.0f m (%.1f km2), %.1f km of roads; main road %.2f km, elevation %.0f - %.0f m, max grade %.1f%%' % (
        str(d['name']), ZONE[1] - ZONE[0], ZONE[3] - ZONE[2], (ZONE[1] - ZONE[0]) * (ZONE[3] - ZONE[2]) / 1e6, km, s[-1] / 1000, h.min(), h.max(), np.abs(g).max())]
lines += ['WARNING: ' + w for w in warn] or []
lines.append('OK: no issues found' if not warn else '%d points to check' % len(warn))
open(os.path.join(ROOT, 'build', 'tracks', sid + '_report.txt'), 'w', encoding='utf8').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
ax[0].plot(s / 1000, hd, color='#aaaaaa', lw=1, label='DTM TINITALY 10 m'); ax[0].plot(s / 1000, h, color='#d62728', lw=2, label='road in the track')
ax[0].set_ylabel('m a.s.l.'); ax[0].legend(); ax[0].grid(alpha=.3); ax[0].set_title(('%s - %.2f km' if ZONE is None else '%s - main road %.2f km') % (str(d['name']), s[-1] / 1000))
ax[1].plot(s / 1000, g, color='#1f77b4'); ax[1].axhline(GRADE, color='r', ls=':'); ax[1].axhline(-GRADE, color='r', ls=':')
ax[1].set_ylabel('grade %'); ax[1].set_xlabel('km'); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(ROOT, 'build', 'tracks', sid + '_profile.png'), dpi=100)
