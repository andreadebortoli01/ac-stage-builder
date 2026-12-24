"""project page (docs/) from finished builds, one page for each language of site/texts.py.
  python site/build.py <pictures.json>
pictures.json: {"root": folder of the work folders, "hero": [work, stage, photo], "stages": [[work, stage, [photos], file name, title], ...],
                "zone": [work, zone, [photo, photo], log of the build], "arrow": picture, "creator": picture}      photo = number of tools/cover.py --shots, or a file"""
import sys, os, re, json, html, shutil
import numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from texts import LANGS, T

HERE = os.path.dirname(os.path.abspath(__file__)); DOCS = os.path.join(os.path.dirname(HERE), 'docs'); IMG = os.path.join(DOCS, 'img'); URL = 'https://andreadebortoli01.github.io/ac-stage-builder/'
C = json.load(open(sys.argv[1], encoding='utf8')); R = C['root']; esc = html.escape
trk = lambda w, s: os.path.join(R, w, 'build', 'tracks', s)
for l in LANGS: assert T[l].keys() == T['en'].keys(), l
if os.path.isdir(IMG): shutil.rmtree(IMG)
os.makedirs(IMG)


def pic(src, name, size=(1280, 720), q=80):
    im = Image.open(src).convert('RGB'); im = im if im.size == size or size is None else im.resize(size, Image.LANCZOS); im.save(os.path.join(IMG, name + '.webp'), quality=q, method=6)
    return name


def shot(w, s, k): return '%s_photo_%d.jpg' % (trk(w, s), k) if isinstance(k, int) else os.path.join(R, k)
def path(x, y): return 'M' + 'L'.join('%.1f %.1f' % p for p in zip(x, y))
def num(v, lang, d=0): t = '%.*f' % (d, v); return t if lang == 'en' else t.replace('.', ',')


def load(w, s):
    d = np.load(trk(w, s) + '_centerline.npz'); a, b = int(d['I_START']), int(d['I_FINISH']) + 1; X, Z, H, S = (d[c][a:b].astype(float) for c in ('CX', 'CZ', 'H', 'S')); S = S - S[0]
    r = open(trk(w, s) + '_roads_report.txt', encoding='utf8').read()
    g = lambda n: [float(v) for v in re.search(re.escape(n) + r'\s+([\d.]+) km driven:\s+(\d+) interruptions \((\d+) m\),\s+(\d+) steps over 3 cm \(highest (\d+) cm\)', r).groups()]
    return X, Z, H, S, g('course'), g('side roads, middle')


stages = []
for w, s, ks, f, title in C['stages']:
    X, Z, H, S, course, side = load(w, s); names = [pic(shot(w, s, k), '%s_%d' % (f, i + 1)) for i, k in enumerate(ks)]
    m = min(340 / max(np.ptp(X), 1), 210 / max(np.ptp(Z), 1)); x = 180 + (X - (X.min() + X.max()) / 2) * m; z = 115 + (Z - (Z.min() + Z.max()) / 2) * m; i = np.r_[np.arange(0, len(X), 6), len(X) - 1]; k = np.unique(np.linspace(0, len(X) - 1, 90).astype(int))
    y = 78 - (H - H.min()) / max(np.ptp(H), 60) * 66; px = S / S[-1] * 400
    stages.append(dict(f=f, title=title, names=names, X=x, Z=z, i=i, S=S, H=H, up=np.maximum(np.diff(H), 0).sum(), course=course, side=side, line=path(px[i], y[i]), pts=json.dumps([[round(S[j] / 1000, 2), round(H[j]), round(x[j], 1), round(z[j], 1)] for j in k], separators=(',', ':'))))
pic(shot(*C['hero']), 'hero', (1920, 1080), 82); pic(os.path.join(R, C['arrow']), 'arrow'); pic(os.path.join(R, C['creator']), 'creator', None, 88)
w, s, ks, log = C['zone']; pic(shot(w, s, ks[0]), 'zone_1', (1920, 1080), 82); pic(shot(w, s, ks[1]), 'zone_2')
h = next(q for q in stages if q['f'] == C['hero'][3]) if len(C['hero']) > 3 else stages[0]          # the photo of the top ends on the height profile of that stage
_, _, H, S, _, _ = load(*C['hero'][:2]); i = np.r_[np.arange(0, len(H), 8), len(H) - 1]; ey = 88 - (H - H.min()) / max(np.ptp(H), 60) * 80; ex = S / S[-1] * 1000; l_ = path(ex[i], ey[i])
EDGE = '<svg viewBox="0 0 1000 100" preserveAspectRatio="none"><path class="a" d="%sL1000 101L0 101Z"/><path class="l" pathLength="1" d="%s"/></svg>' % (l_, l_)
qa = json.load(open(trk(w, s) + '_qa.json')); d = np.load(trk(w, s) + '_centerline.npz'); x0, x1, z0, z1 = qa['zone']; u = 600 / (x1 - x0); f = lambda q: path((q[:, 0] - x0) * u, (q[:, 1] - z0) * u); main = f(np.c_[d['CX'], d['CZ']][::5])
ZMAP = '<svg viewBox="-6 -6 612 612" aria-hidden="true">' + ''.join('<path d="%s" stroke-width="%s"/>' % (f(q[np.r_[np.arange(0, len(q), 4), len(q) - 1]]), 1.8 if a < 2.4 else 2.8) for q, a in ((np.array(r['q']), r['wdt']) for r in qa['side_roads']) if len(q) > 1) \
    + '<path class="m0" d="%s" stroke-width="11"/><path class="m" d="%s" stroke-width="5.5"/></svg>' % (main, main)
km = float(re.search(r'zone: .*? ([\d.]+) km of roads', open(os.path.join(R, log), encoding='utf8').read())[1]); km2 = (x1 - x0) * (z1 - z0) / 1e6
# drawings of the four steps, in the manner of a roadbook: the ball is where you are, the arrow where you go
TULIP = ['<path class="tt" d="M20 40H80M50 66V22"/><path class="tl" d="M50 84V56Q50 40 66 40H76"/><circle class="tf" cx="50" cy="86" r="8"/><path class="tf" d="M74 28L94 40L74 52Z"/>',
         '<path class="tt" d="M22 14H78M22 28H78M22 42H78"/><path class="tl" d="M50 8V66"/><circle class="tf" cx="50" cy="10" r="8"/><path class="tf" d="M36 64H64L50 86Z"/><path class="tt" d="M20 92H80"/>',
         '<path class="tl" d="M24 86H62Q78 86 78 73Q78 60 62 60H40Q26 60 26 47Q26 34 40 34H66"/><circle class="tf" cx="22" cy="86" r="8"/><path class="tf" d="M64 20L88 34L64 48Z"/>',
         '<path class="tt" d="M20 62L80 42"/><path class="tl" d="M50 84V26"/><circle class="tf" cx="50" cy="86" r="8"/><path class="tf" d="M36 28H64L50 6Z"/>']
tpl = open(os.path.join(HERE, 'template.html'), encoding='utf8').read(); order = ['en'] + [l for l in LANGS if l != 'en']
at = lambda l: URL + ('' if l == 'en' else l + '/')
for lang in LANGS:
    t = T[lang]; root = '' if lang == 'en' else '../'; n = lambda v, d_=0: num(v, lang, d_); cards, tabs, rows = [], [], []
    for k, q in enumerate(stages):
        place, words = t['st'][q['f']]; X, Z, i, H, S = q['X'], q['Z'], q['i'], q['H'], q['S']; out = path(X[i], Z[i]); title = esc(q['title'])
        tabs.append('<button role="tab" id="t%d" aria-controls="p%d" type="button"><span><b>%s</b><span>%s km</span></span><svg viewBox="0 0 360 230" aria-hidden="true"><path style="stroke-width:14" d="%s"/></svg></button>' % (k, k, title, n(S[-1] / 1000, 2), out))
        th = ''.join('<button type="button" data-big="%simg/%s.webp" aria-pressed="%s" aria-label="%s %d, %s"><img src="%simg/%s.webp" width="320" height="180" alt="" loading="lazy"></button>' % (root, f, 'true' if j == 0 else 'false', t['photo'], j + 1, title, root, f) for j, f in enumerate(q['names']))
        cards.append(f'''<article class="stage" role="tabpanel" id="p{k}" aria-labelledby="t{k}">
 <div class="view"><img src="{root}img/{q['names'][0]}.webp" width="1280" height="720" alt="{title}" loading="lazy"><div class="thumbs">{th}</div></div>
 <div class="card"><h3>{title}</h3><p>{esc(place)}</p><p class="words">{esc(words)}</p>
  <svg class="plan" viewBox="0 0 360 230" role="img" aria-label="{title}: {t['start']}, {t['finish']}"><path d="{out}"/><circle class="s" cx="{X[0]:.1f}" cy="{Z[0]:.1f}" r="8"/><circle class="f" cx="{X[-1]:.1f}" cy="{Z[-1]:.1f}" r="8"/><circle class="here" r="8"/></svg>
  <dl><div><dt>{t['length']}</dt><dd>{n(S[-1] / 1000, 2)} km</dd></div><div><dt>{t['climb']}</dt><dd>{n(q['up'])} m</dd></div><div><dt>{t['low']}</dt><dd>{n(H.min())} m</dd></div><div><dt>{t['high']}</dt><dd>{n(H.max())} m</dd></div></dl>
  <div class="prof" data-p='{q['pts']}'><svg viewBox="0 0 400 84" preserveAspectRatio="none" aria-hidden="true"><path class="a" d="{q['line']}L400 84L0 84Z"/><path class="l" d="{q['line']}"/></svg><i></i><output></output></div></div>
</article>''')
        cell = lambda v: ('<span class="z">0</span>' if not v[1] else t['total'].format(n=n(v[1]), m=n(v[2]))) + '</td><td>' + ('<span class="z">0</span>' if not v[3] else t['highest'].format(n=n(v[3]), m=n(v[4])))
        rows.append('<tr><th scope="row">%s</th><td>%s km</td><td>%s</td><td>%s km</td><td>%s</td></tr>' % (title, n(q['course'][0]), cell(q['course']), n(q['side'][0]), cell(q['side'])))
    V = {k: esc(v) for k, v in t.items() if isinstance(v, str)}; V['langlabel'] = V.pop('lang')
    V.update({'nav%d' % k: esc(v) for k, v in enumerate(t['nav'])}); V.update({'th%d' % k: esc(v) for k, v in enumerate(t['th'])})
    V.update(lang=lang, url=at(lang), root=root, edge=EDGE, tabs=''.join(tabs), cards='\n'.join(cards), rows='\n'.join(rows), zmap=ZMAP, world=esc(t['world'].format(km2=n(km2))), worldp=esc(t['worldp'].format(km=n(km), houses=n(len(qa['buildings'])))),
             steps=''.join('<li><span>%d</span><svg viewBox="0 0 100 100" aria-hidden="true">%s</svg><div><h3>%s</h3><p>%s</p></div></li>' % (k + 1, TULIP[k], esc(a), esc(b)) for k, (a, b) in enumerate(t['steps'])),
             dl=''.join('<li><b>%s</b><span>%s</span></li>' % (esc(a), esc(b)) for a, b in t['dl']), el=''.join('<li><b>%s</b><span>%s</span></li>' % (esc(a), esc(b)) for a, b in t['el']),
             sourcep=esc(t['sourcep']).format(url='<code>http://127.0.0.1:8765</code>', readme='<a href="https://github.com/andreadebortoli01/ac-stage-builder#readme">README</a>'),
             langs=''.join('<a href="%s%s" lang="%s" hreflang="%s"%s>%s</a>' % (root, '?lang=en' if l == 'en' else l + '/', l, l, ' aria-current="true"' if l == lang else '', LANGS[l]) for l in LANGS),
             alternates=''.join('<link rel="alternate" hreflang="%s" href="%s">' % (l, at(l)) for l in LANGS) + '<link rel="alternate" hreflang="x-default" href="%s">' % URL,
             redirect='' if lang != 'en' else "<script>try{var l=/[?&]lang=en/.test(location.search)?'en':localStorage.lang||(navigator.language||'').slice(0,2);if(/^(%s)$/.test(l))location.replace(l+'/'+location.hash)}catch(e){}</script>" % '|'.join(order[1:]))
    page = re.sub(r'@([a-z]+\d?)@', lambda m: V[m[1]], tpl); o = os.path.join(DOCS, '' if lang == 'en' else lang); os.makedirs(o, exist_ok=True)
    with open(os.path.join(o, 'index.html'), 'w', encoding='utf8', newline='\n') as g: g.write(page)
print('pages', ', '.join(LANGS), len(page) // 1024, 'KB; pictures', len(os.listdir(IMG)), sum(os.path.getsize(os.path.join(IMG, x)) for x in os.listdir(IMG)) // 1024, 'KB')
