"""project page (docs/): one page for each language of site/texts.py, from site/template.html, site/pictures.json and the finished tracks.
  python site/build.py                  pages only: pictures and numbers stay as they are where nothing new is found
  python site/build.py --shots          also takes the pictures again with the renderer of the program (site/shots.py; needs OpenGL 3.3)
  python site/build.py --cameras        only prints where every camera stands, to take the same view in the game
docs/3d (the model that can be turned) comes from site/view3d.py, docs/3d/film.mp4 (the film at the top) is drawn by hand with tools/cover.py.
The finished tracks are looked for in build/tracks of ACSB_HOME (without it: of this folder). A track that is not there keeps what
site/numbers.json and docs/img already have, so the pages can always be built again.

site/pictures.json: "hero" ("file_of" = the stage of the height profile under it), "compare", "zone" and "stages" (id of the track, name of its files, title, "first" = the photo shown first, "photos").
A picture is   {"camera": [...]}                                               taken by --shots; the camera is explained in site/shots.py
          or   {"file": "cevo_1.png", "origin": "game" or "render", "km": 2.98}      a file of "folder" (from site/, or an absolute path; --folder <path> wins)
A file wins over the camera. "origin" is what the caption says, and it is kept in numbers.json next to the picture it belongs to: if a file is not
there the old picture stays, with its own caption. "compare" lays the data of the program over its picture, seen by "camera": a screenshot
of the game must be taken from that very camera (see --cameras) and say "matched": true."""
import sys, os, re, json, html, base64, hashlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from texts import LANGS, T
import legal, view3d

REPO = os.path.dirname(HERE); DOCS = os.path.join(REPO, 'docs'); IMG = os.path.join(DOCS, 'img'); URL = 'https://andreadebortoli01.github.io/ac-stage-builder/'; GIT = 'https://github.com/andreadebortoli01/ac-stage-builder'; CSP = 'https://acstuff.club/patch/'
TRACKS = os.path.join(os.environ.get('ACSB_HOME') or REPO, 'build', 'tracks'); C = json.load(open(os.path.join(HERE, 'pictures.json'), encoding='utf8')); NUM = os.path.join(HERE, 'numbers.json')
N = json.load(open(NUM, encoding='utf8')) if os.path.exists(NUM) else dict(stages={}, zone={}, pictures={}); esc = html.escape
FOLDER = os.path.join(HERE, sys.argv[sys.argv.index('--folder') + 1] if '--folder' in sys.argv else C.get('folder', 'shots')); trk = lambda s: os.path.join(TRACKS, s); built = lambda s: os.path.exists(trk(s) + '_centerline.npz')
for l in LANGS: assert T[l].keys() == T['en'].keys() and l in legal.L, l
def tie(v): return re.sub(r'(\d) (?=(km|m|cm)\b)', '\\1\u00a0', v) if isinstance(v, str) else {k: tie(q) for k, q in v.items()} if isinstance(v, dict) else tuple(map(tie, v))          # no line break between a number and its unit
T = tie(T)
SIZES = dict(photo=(1280, 800, 320), wide=(1920, 1200)); kept = []; used = {'creator': (1400, 800)}


# ---- numbers of the tracks
def path(x, y): return 'M' + 'L'.join('%.1f %.1f' % p for p in zip(x, y))


def numbers(s):
    d = np.load(trk(s) + '_centerline.npz'); a, b = int(d['I_START']), int(d['I_FINISH']) + 1; X, Z, H, S = (d[c][a:b].astype(float) for c in ('CX', 'CZ', 'H', 'S')); S = S - S[0]; r = open(trk(s) + '_roads_report.txt', encoding='utf8').read()
    g = lambda n: [float(v) for v in re.search(re.escape(n) + r'\s+([\d.]+) km driven:\s+(\d+) interruptions \((\d+) m\),\s+(\d+) steps over 3 cm \(highest (\d+) cm\)', r).groups()]
    m = min(340 / max(np.ptp(X), 1), 210 / max(np.ptp(Z), 1)); x = 180 + (X - (X.min() + X.max()) / 2) * m; z = 115 + (Z - (Z.min() + Z.max()) / 2) * m; i = np.r_[np.arange(0, len(X), 12), len(X) - 1]; q = np.linspace(0, S[-1], 160); f = lambda v, n: [round(float(k), n) for k in np.interp(q, S, v)]
    return dict(km=round(S[-1] / 1000, 3), up=round(float(np.maximum(np.diff(H), 0).sum()), 1), low=round(float(H.min()), 1), high=round(float(H.max()), 1), plan=path(x[i], z[i]), h=f(H, 1), x=f(x, 1), z=f(z, 1), course=g('course'), side=g('side roads, middle'))


def zone(s):
    qa = json.load(open(trk(s) + '_qa.json')); d = np.load(trk(s) + '_centerline.npz'); x0, x1, z0, z1 = qa['zone']; u = 600 / (x1 - x0); f = lambda q: path((q[:, 0] - x0) * u, (q[:, 1] - z0) * u); main = f(np.c_[d['CX'], d['CZ']][::5])
    roads = ''.join('<path d="%s" stroke-width="%s"/>' % (f(q[np.r_[np.arange(0, len(q), 8), len(q) - 1]]), 1.8 if a < 2.4 else 2.8) for q, a in ((np.array(r['q']), r['wdt']) for r in qa['side_roads']) if len(q) > 1)
    ui = json.load(open(os.path.join(trk(s), 'ui', 'ui_track.json'), encoding='utf8'))
    return dict(id=s, km=round(float(ui['length']) / 1000, 2), houses=len(qa['buildings']), km2=round((x1 - x0) * (z1 - z0) / 1e6, 2), map='<svg viewBox="-6 -6 612 612" aria-hidden="true">%s<path class="m0" d="%s" stroke-width="11"/><path class="m" d="%s" stroke-width="5.5"/></svg>' % (roads, main, main))


for q in C['stages']:
    if built(q['id']): N['stages'][q['file']] = numbers(q['id'])
    elif q['file'] in N['stages']: kept.append('numbers of ' + q['file'])
    else: sys.exit('no build and no numbers for ' + q['id'])
if built(C['zone']['id']): N['zone'] = zone(C['zone']['id'])
else: kept.append('numbers of the zone')


# ---- pictures: (name, track, what pictures.json says, sizes)
L = [('hero', C['hero']['id'], C['hero'], 'wide'), ('compare', C['compare']['id'], C['compare'], 'wide'), ('zone', C['zone']['id'], C['zone'], 'wide')]
for q in C['stages']: L += [('%s_%d' % (q['file'], i + 1), q['id'], p, 'photo') for i, p in enumerate(q['photos'])]
os.makedirs(IMG, exist_ok=True); fname = lambda n, w: os.path.join(IMG, '%s-%d.webp' % (n, w)); todo = {}


def save(im, name, kind, q=76):
    im = im.convert('RGB'); w, h = im.size
    if w * 9 > h * 16: im = im.crop(((w - h * 16 // 9) // 2, 0, (w + h * 16 // 9) // 2, h))          # everything is 16:9
    elif w * 9 < h * 16: im = im.crop((0, (h - w * 9 // 16) // 2, w, (h + w * 9 // 16) // 2))
    for s in SIZES[kind]: im.resize((s, s * 9 // 16), Image.LANCZOS).save(fname(name, s), quality=q, method=6)


if '--cameras' in sys.argv:
    import shots
    for name, tid, p, kind in L:
        if 'camera' in p and built(tid):
            d = dict(np.load(trk(tid) + '_centerline.npz')); e, f = shots.camera(d, p['camera']); print('%-12s %-24s eye %8.1f %7.1f %8.1f   direction %6.3f %6.3f %6.3f   heading %3.0f, pitch %5.1f deg' % (name, tid, *e, *f, np.degrees(np.arctan2(f[0], -f[2])) % 360, np.degrees(np.arcsin(f[1]))))
    print('axes of the track file: x east, y up, z south; heading clockwise from north; field of view 58 deg across, 34.6 deg up and down (16:9)'); sys.exit()

for name, tid, p, kind in L:
    used[name] = SIZES[kind]; src = os.path.join(FOLDER, p['file']) if 'file' in p else ''
    if src and p.get('origin') not in ('game', 'render'): sys.exit('%s: "origin" must be "game" or "render"' % name)
    if name == 'compare' and p.get('origin') == 'game' and not p.get('matched'): sys.exit('compare: a screenshot must be taken from the camera of the data; then write "matched": true')
    if src and os.path.exists(src):
        im = Image.open(src)
        if im.width < SIZES[kind][0]: print('%s: %s is only %d pixels wide, better %d' % (name, p['file'], im.width, SIZES[kind][0]))
        save(im, name, kind); N['pictures'][name] = dict(origin=p['origin'], km=p.get('km', p['camera'][0] if 'camera' in p and tid != C['zone']['id'] else None))
    elif 'camera' in p and not src and '--shots' in sys.argv and built(tid): todo.setdefault(tid, []).append((name, p, kind))
    elif name in N['pictures'] and all(os.path.exists(fname(name, s)) for s in SIZES[kind]): kept.append(name + (' (%s not found)' % p['file'] if src else ''))
    else: sys.exit('%s: no picture yet (run with --shots, or put the file in %s)' % (name, FOLDER))
used['data'] = SIZES['wide']
if '--shots' in sys.argv and built(C['compare']['id']): todo.setdefault(C['compare']['id'], []).append(('data', C['compare'], 'data'))
for tid, jobs in todo.items():
    import shots
    for (name, p, kind), im in zip(jobs, shots.take(tid, [(p['camera'], (1600, 900) if kind == 'photo' else (1920, 1080), kind) for _, p, kind in jobs])):
        save(im, name, 'wide' if kind == 'data' else kind, 84 if kind == 'data' else 76)
        if kind != 'data': N['pictures'][name] = dict(origin='render', km=p['camera'][0] if tid != C['zone']['id'] else None)
    print('pictures of', tid, ', '.join(j[0] for j in jobs), flush=True)
im = Image.open(os.path.join(HERE, C['creator'])).convert('RGB'); CREATOR = im.size
for s in used['creator']: im.resize((s, im.height * s // im.width), Image.LANCZOS).save(fname('creator', s), quality=86, method=6)
want = {'%s-%d.webp' % (n, s) for n, w in used.items() for s in w}; [os.remove(os.path.join(IMG, f)) for f in os.listdir(IMG) if f not in want]; N['pictures'] = {k: v for k, v in N['pictures'].items() if k in used}
json.dump(N, open(NUM, 'w', encoding='utf8', newline='\n'), indent=0, ensure_ascii=False)


# ---- height profiles
def profile(q, w, top, height, least=60): h = np.array(q['h']); return path(np.linspace(0, w, len(h)), top + height - (h - q['low']) / max(q['high'] - q['low'], least) * height)
def at(q, km): i = km / q['km'] * (len(q['h']) - 1); return [float(np.interp(i, range(len(q['h'])), q[c])) for c in 'xzh']


HQ = N['stages'][C['hero']['file_of']]; l_ = profile(HQ, 1000, 6, 86); EDGE = '<svg viewBox="0 0 1000 100" preserveAspectRatio="none"><path class="a" d="%sL1000 101L0 101Z"/><path class="l" d="%s"/></svg>' % (l_, l_)

# ---- picture for the links on the social networks, from the hero
W, H = 1280, 640; im = Image.open(fname('hero', 1920)).convert('RGB').resize((2 * W, 1440), Image.LANCZOS).crop((0, 80, 2 * W, 80 + 2 * H)); g = ImageDraw.Draw(im); h = np.array(HQ['h']); y = 452 - (h - HQ['low']) / max(HQ['high'] - HQ['low'], 60) * 74; P = list(zip(np.linspace(-8, 2 * W + 8, len(h)), 2 * y))
g.polygon([*P, (2 * W, 2 * H), (0, 2 * H)], fill='#15181b'); g.line(P, fill='#ffd21e', width=13, joint='curve'); im = im.resize((W, H), Image.LANCZOS); g = ImageDraw.Draw(im); f = ImageFont.truetype(os.path.join(DOCS, 'fonts', 'archivo.woff2'), 57); f.set_variation_by_axes([850, 116]); g.text((56, 548), T['en']['h1'], font=f, fill='white', anchor='ls')
f = ImageFont.truetype(os.path.join(DOCS, 'fonts', 'archivo.woff2'), 29); f.set_variation_by_axes([700, 108]); g.text((108, 601), 'AC Stage Builder', font=f, fill='#ffd21e', anchor='ls'); logo = Image.open(os.path.join(DOCS, 'logo.png')).convert('RGBA').resize((40, 40), Image.LANCZOS); im.paste(logo, (56, 571), logo)
im.save(os.path.join(DOCS, 'social-preview.jpg'), quality=88)

# ---- the model that can be turned
if not view3d.build(DOCS, os.environ.get('ACSB_HOME') or REPO, C['model']): kept.append('3D model')

# ---- pages
tpl = open(os.path.join(HERE, 'template.html'), encoding='utf8').read(); order = ['en'] + [l for l in LANGS if l != 'en']; addr = lambda l: URL + ('' if l == 'en' else l + '/')


def policy(p):
    """what the page may load, for the browser to enforce: only this site, and only its own scripts"""
    own = ' '.join("'sha256-%s'" % base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() for s in re.findall(r'<script>(.*?)</script>', p, re.S))
    return '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; script-src \'self\' %s; style-src \'unsafe-inline\'; img-src \'self\' data:; font-src \'self\'; media-src \'self\'; connect-src \'self\'; base-uri \'none\'; form-action \'none\'">' % own


def privacy(page, lang):
    """the page of site/legal.py: head, bar and footer are those of the main page"""
    q = legal.L[lang]; home = './?lang=en' if lang == 'en' else './'; root = '' if lang == 'en' else '../'
    p = re.sub(r'<main>.*</main>', lambda m: '\0', page, flags=re.S); p = re.sub(r'\n<script>try\{.*?</script>', '', p)
    p = re.sub(r'<script>\ndocument.*?</script>', lambda m: "<script>\nconst la=document.querySelector('.lang'); document.addEventListener('click',e=>{ if(!la.contains(e.target)) la.open=false; }); la.addEventListener('keydown',e=>{ if(e.key=='Escape'){ la.open=false; la.firstElementChild.focus(); } });\ndocument.querySelectorAll('.lang a,.langs a').forEach(a=>a.addEventListener('click',()=>{ try{ localStorage.lang=a.lang; }catch(e){} }));\n</script>", p, flags=re.S)
    p = re.sub(r'href="#(top|map|world|how|get|model)"', lambda m: 'href="%s#%s"' % (home, m[1]), p); p = re.sub(r'<a href="#stages">', '<a href="%s#stages">' % home, p)          # the skip link stays on this page
    for l in LANGS: p = p.replace('href="%s" lang="%s"' % (root + ('?lang=en' if l == 'en' else l + '/'), l), 'href="%s" lang="%s"' % (root + ('' if l == 'en' else l + '/') + 'privacy.html', l)).replace('hreflang="%s" href="%s"' % (l, addr(l)), 'hreflang="%s" href="%sprivacy.html"' % (l, addr(l)))
    p = p.replace('hreflang="x-default" href="%s"' % URL, 'hreflang="x-default" href="%sprivacy.html"' % URL).replace('rel="canonical" href="%s"' % addr(lang), 'rel="canonical" href="%sprivacy.html"' % addr(lang)).replace('property="og:url" content="%s"' % addr(lang), 'property="og:url" content="%sprivacy.html"' % addr(lang))
    p = p.replace('<title>AC Stage Builder', '<title>%s - AC Stage Builder' % esc(q['title'])).replace(esc(T[lang]['desc']), esc(q['lead'])).replace('property="og:title" content="AC', 'property="og:title" content="%s - AC' % esc(q['title']))
    return p.replace('\0', legal.body(lang))


for lang in LANGS:
    t = T[lang]; root = '' if lang == 'en' else '../'; num = lambda v, d=0: ('%.*f' % (d, v)).replace('.', '.' if lang == 'en' else ','); cards, tabs, rows = [], [], []
    org = lambda n: t[N['pictures'][n]['origin']]; src = lambda n, w: '%simg/%s-%d.webp' % (root, n, w); srcset = lambda n, ws: ', '.join('%s %dw' % (src(n, w), w) for w in ws)
    for k, c in enumerate(C['stages']):
        q = N['stages'][c['file']]; place, words = t['st'][c['file']]; title = esc(c['title']); names = ['%s_%d' % (c['file'], i + 1) for i in range(len(c['photos']))]; one = c.get('first', 1) - 1; km = [N['pictures'][n].get('km') for n in names]
        cap = [('km %s. ' % num(m, 1) if m is not None else '') + org(n) + '.' for n, m in zip(names, km)]
        tabs.append('<button role="tab" id="t%d" aria-controls="p%d" type="button"><span><b>%s</b><span>%s km</span></span><svg viewBox="0 0 360 230" aria-hidden="true"><path d="%s"/></svg></button>' % (k, k, title, num(q['km'], 1), q['plan']))
        th = ''.join('<button type="button" data-n="%d" data-big="%s" data-set="%s" data-cap="%s"%s aria-pressed="%s" aria-label="%s %d, %s"><img src="%s" width="320" height="180" alt="" loading="lazy">%s</button>' % (i, src(n, 1280), srcset(n, (1280, 800)), esc(cap[i]), '' if km[i] is None else ' data-km="%s"' % km[i], 'true' if i == one else 'false', t['photo'], i + 1, title, src(n, 320), '' if km[i] is None else '<b>%d</b>' % (i + 1)) for i, n in enumerate(names))
        pins = [(i + 1, m, *at(q, m)) for i, m in enumerate(km) if m is not None]; span = max(q['high'] - q['low'], 60); step = next(s for s in (.5, 1, 2, 5, 10) if q['km'] / s <= 10)
        dots = ''.join('<g data-n="%d"><circle cx="%.1f" cy="%.1f" r="13"/><text x="%.1f" y="%.1f">%d</text></g>' % (i - 1, x, z, x, z + 5.5, i) for i, m, x, z, h in pins)
        flags = ''.join('<button type="button" tabindex="-1" data-n="%d" style="left:%.2f%%;bottom:%.1f%%">%d</button>' % (i - 1, m / q['km'] * 100, (h - q['low']) / span * 70 + 7, i) for i, m, x, z, h in pins)
        ticks = ''.join('<span style="left:%.2f%%">%s</span>' % (v / q['km'] * 100, num(v, 1 if step < 1 else 0)) for v in np.arange(step, q['km'] * .96, step)); line = profile(q, 1000, 23, 70)
        pts = json.dumps([q['km'], q['h'], q['x'], q['z']], separators=(',', ':'))
        cards.append(f'''<article class="stage" role="tabpanel" id="p{k}" aria-labelledby="t{k}">
 <div class="view"><img src="{src(names[one], 1280)}" srcset="{srcset(names[one], (1280, 800))}" sizes="(max-width:1000px) 100vw, 62vw" width="1280" height="720" alt="{title}, {esc(place)}" loading="lazy"><p class="cap">{esc(cap[one])}</p><div class="thumbs">{th}</div></div>
 <div class="card"><h3>{title}</h3><p>{esc(place)}</p><p class="words">{esc(words)}</p>
  <svg class="plan" viewBox="0 0 360 230" role="img" aria-label="{title}: {t['start']}, {t['finish']}"><path d="{q['plan']}"/><circle class="s" cx="{q['x'][0]}" cy="{q['z'][0]}" r="8"/><circle class="f" cx="{q['x'][-1]}" cy="{q['z'][-1]}" r="8"/>{dots}<circle class="here" r="9"/></svg>
  <dl><div><dt>{t['length']}</dt><dd>{num(q['km'], 2)} km</dd></div><div><dt>{t['climb']}</dt><dd>{num(q['up'])} m</dd></div><div><dt>{t['low']}</dt><dd>{num(q['low'])} m</dd></div><div><dt>{t['high']}</dt><dd>{num(q['high'])} m</dd></div></dl></div>
 <div class="prof" data-p='{pts}'><output data-hint="{esc(t['hint'])}">{esc(t['hint'])}</output>
  <div class="run"><svg viewBox="0 0 1000 100" preserveAspectRatio="none" aria-hidden="true"><path class="a" d="{line}L1000 100L0 100Z"/><path class="l" d="{line}"/></svg><i></i><input type="range" min="0" max="159" value="0" aria-label="{esc(t['profile'])}, {title}">{flags}</div>
  <div class="ticks" aria-hidden="true"><span class="u">km</span>{ticks}</div></div>
</article>''')
        cell = lambda v: '<b>%s</b><br>%s<br>%s' % (esc(t['driven'].format(km=num(v[0]))), esc(t['gaps'].format(n=num(v[1])) + (' ' + t['total'].format(m=num(v[2])) if v[1] else '')), esc(t['bumps'].format(n=num(v[3])) + (' ' + t['highest'].format(m=num(v[4])) if v[3] else '')))
        rows.append('<tr><th scope="row">%s</th><td>%s</td><td>%s</td></tr>' % (title, cell(q['course']), cell(q['side'])))
    V = {k: esc(v) for k, v in t.items() if isinstance(v, str)}; V['langlabel'] = V.pop('lang'); li = lambda q: ''.join('<li><b>%s</b><span>%s</span></li>' % (esc(a), esc(b)) for a, b in q); Z = N['zone']
    V.update({'nav%d' % k: esc(v) for k, v in enumerate(t['nav'])}); V.update({'th%d' % k: esc(v) for k, v in enumerate(t['th'])}); V.update({n + 'cap': esc('%s. %s.' % (t[k], org(n))) for n, k in (('hero', 'heroplace'), ('compare', 'cmpplace'), ('zone', 'worldplace'))})
    V.update({n + 'img': 'src="%s" srcset="%s" sizes="%s" width="1920" height="1080"' % (src(n, 1920), srcset(n, (1920, 1200)), '(max-width:760px) 60vw, 100vw') for n in ('hero', 'compare', 'data', 'zone')})
    V.update(lang=lang, url=addr(lang), root=root, edge=EDGE, tabs=''.join(tabs), cards='\n'.join(cards), rows='\n'.join(rows), zmap=Z['map'], world=esc(t['world'].format(km2=num(Z['km2']))), worldp=esc(t['worldp'].format(km=num(Z['km']), houses=num(Z['houses']))),
             creatorimg='src="%s" srcset="%s" sizes="(max-width:1000px) 100vw, 760px" width="%d" height="%d"' % (src('creator', 1400), srcset('creator', (1400, 800)), 1400, CREATOR[1] * 1400 // CREATOR[0]), code=lang.upper(), git=GIT,
             steps=''.join('<li><h3>%s</h3><p>%s</p></li>' % (esc(a), esc(b)) for a, b in t['steps']), dls=li(t['dls']), els=li(t['els']),
             sourcep=esc(t['sourcep']).format(readme='<a href="%s#readme">README</a>' % GIT), csp=esc(t['csp']).format(csp='<a href="%s">%s</a>' % (CSP, CSP.split('//')[1].strip('/'))),
             manp=esc(t['manp']).format(manual='<a href="%smanuale.html" hreflang="it">%s</a>' % (root, esc(t['manl']))),
             langs=''.join('<a href="%s%s" lang="%s" hreflang="%s"%s>%s</a>' % (root, '?lang=en' if l == 'en' else l + '/', l, l, ' aria-current="true"' if l == lang else '', LANGS[l]) for l in LANGS),
             alternates=''.join('<link rel="alternate" hreflang="%s" href="%s">' % (l, addr(l)) for l in LANGS) + '<link rel="alternate" hreflang="x-default" href="%s">' % URL,
             redirect='' if lang != 'en' else "<script>try{var l=/[?&]lang=en/.test(location.search)?'en':localStorage.lang||(navigator.language||'').slice(0,2);if(/^(%s)$/.test(l))location.replace(l+'/'+location.hash)}catch(e){}</script>" % '|'.join(order[1:]))
    V['modelt'] = esc(json.dumps(t['modelt'], ensure_ascii=False)); V.update(privacy='privacy.html', near=esc(legal.L[lang]['near']), short=esc(legal.L[lang]['short']), policy='@policy@'); o = os.path.join(DOCS, '' if lang == 'en' else lang); os.makedirs(o, exist_ok=True)
    page = re.sub(r'@([a-z]+\d?)@', lambda m: V[m[1]], tpl)
    for name, p in (('index.html', page), ('privacy.html', privacy(page, lang))):
        with open(os.path.join(o, name), 'w', encoding='utf8', newline='\n') as g: g.write(p.replace('@policy@', policy(p)))

# ---- the two pictures of the README say where they come from too
p = os.path.join(REPO, 'README.md'); a = open(p, encoding='utf8').read(); o = {N['pictures'][n]['origin'] for n in re.findall(r'docs/img/(\w+)-\d+\.webp', a) if n in N['pictures']}
say = {'game': 'Tracks built by the tool: screenshots from Assetto Corsa with Custom Shaders Patch (optional, a separate project).', 'render': 'Tracks built by the tool, drawn by its own renderer (<code>tools/cover.py</code>), not screenshots of the game.'}
b = re.sub(r'(<!-- pictures -->).*?(<!-- /pictures -->)', lambda m: m[1] + (say[o.pop()] if len(o) == 1 else 'Tracks built by the tool: some pictures are drawn by its own renderer, others are screenshots from Assetto Corsa with Custom Shaders Patch.') + m[2], a, flags=re.S)
if b != a: open(p, 'w', encoding='utf8', newline='\n').write(b)
if kept: print('kept as they were:', ', '.join(kept))
print('pages', ', '.join(LANGS), len(page) // 1024, 'KB; pictures', len(os.listdir(IMG)), sum(os.path.getsize(os.path.join(IMG, x)) for x in os.listdir(IMG)) // 1024, 'KB; from the game:', ', '.join(k for k, v in N['pictures'].items() if v['origin'] == 'game') or 'none')
