"""A track as a short text to paste in a chat: ACSB1-<base64url of the deflated settings>. It holds only what the page can set (points, names, side, official
length, race equipment): no path, no user name, no id. A code comes from somebody else: decode() believes nothing and writes nothing."""
import base64, json, math, re, unicodedata, zlib
import race

HEAD = 'ACSB1-'
MAX_CODE, MAX_JSON, MAX_POINTS = 40000, 120000, 100          # characters of a code, bytes once open, points of a route
NAMES = (('name', 'n', 80), ('city', 'c', 80), ('subtitle', 's', 120))
KEYS = {'t', 'n', 'c', 's', 'p', 'l', 'z', 'q', 'e', 'v', 'a'}
BROKEN = 'Il codice non \u00e8 valido: forse ne manca un pezzo. Copialo di nuovo per intero.'


class Bad(ValueError):
    """message for the user, in Italian"""


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and abs(v) < 1e9          # (false for nan and inf)


def _points(l):
    if not isinstance(l, list) or len(l) > MAX_POINTS: raise Bad('Il codice ha troppi punti: al massimo %d.' % MAX_POINTS)
    for p in l:
        if not (isinstance(p, list) and len(p) == 2 and all(map(_num, p))): raise Bad('Il codice contiene punti non validi.')
        if not (35 < p[0] < 48 and 6 < p[1] < 19): raise Bad('Il codice porta fuori dall\u2019Italia.')
    return [[round(float(v), 6) for v in p] for p in l]


def _text(v, name, most):
    if not isinstance(v, str) or len(v) > most: raise Bad('%s: al massimo %d caratteri.' % (name, most))
    if any(unicodedata.category(c) in ('Cc', 'Cf', 'Cs', 'Co', 'Zl', 'Zp') or c in '<>' for c in v): raise Bad('%s: contiene caratteri non ammessi.' % name)
    return v.strip()


def _clean(d, sizes):
    """settings (short keys) with everything checked, as a request of the page"""
    if not isinstance(d, dict) or set(d) - KEYS: raise Bad('Il codice contiene impostazioni sconosciute.')
    if d.get('t') not in ('s', 'z'): raise Bad('Il codice non dice se \u00e8 una prova o una zona.')
    zone = d['t'] == 'z'; o = {'type': 'zone' if zone else ''}
    for (k, s, most), it in zip(NAMES, ('Nome', 'Localit\u00e0', 'Sottotitolo')): o[k] = _text(d.get(s, ''), it, most)
    o['points'] = _points(d.get('p')); ev = d.get('e', [])
    if zone:
        if len(o['points']) != 1: raise Bad('Nel codice manca il centro della zona.')
        if not _num(d.get('z')) or d['z'] not in sizes: raise Bad('Il lato di questa zona non \u00e8 fra quelli del programma (%s km).' % ', '.join('%g' % (s / 1000) for s in sizes))
        o['size_m'] = int(d['z']); o['tappe'] = _points(d.get('q', [])); la, lo = o['points'][0]; h = o['size_m'] / 2
        if any(abs(p[0] - la) * 110574 > h or abs(p[1] - lo) * 111320 * math.cos(math.radians(la)) > h for p in o['tappe']): raise Bad('Una tappa \u00e8 fuori dalla zona.')
    elif len(o['points']) < 2: raise Bad('Servono almeno partenza e arrivo.')
    if 'l' in d:
        if zone or not (_num(d['l']) and 1 <= d['l'] <= 200000): raise Bad('La lunghezza ufficiale non \u00e8 valida.')
        o['length'] = d['l']
    if not isinstance(ev, list) or len(ev) > 200: raise Bad('Allestimento gara: al massimo 200 oggetti.')
    if any(not isinstance(d.get(k, 0), int) or d.get(k, 0) not in (0, 1) for k in 'va'): raise Bad('Allestimento gara: scelta non valida.')
    o['event'], o['event_on'], o['event_auto'] = [], bool(d.get('v', 0)), bool(d.get('a', 0))
    for i, e in enumerate(ev, 1):
        try:
            if not isinstance(e, dict) or not isinstance(e.get('type'), str) or set(e) - {'type', 'at', 'km'} - set(race.OPT.get(e['type'], ())): raise ValueError('impostazioni sconosciute')
            if 'at' in e: _points([e['at']] if isinstance(e['at'], list) else [0])
            if 'km' in e and not (_num(e['km']) and 0 <= e['km'] <= 200): raise ValueError('posizione non valida')
            if any(isinstance(v, (list, dict)) for k, v in e.items() if k != 'at'): raise ValueError('valore non valido')
            o['event'].append(race.check_item(e))
        except Bad: raise
        except (ValueError, TypeError, OverflowError) as x: raise Bad('Allestimento gara, oggetto %d: %s.' % (i, x))
    return o


def encode(d, sizes):
    """the code of a request of the page (the one of /api/build): only the settings that differ from the defaults"""
    if not isinstance(d, dict) or d.get('type') not in ('', 'zone'): raise Bad('Questo tipo di pista non si condivide con un codice.')
    zone = d['type'] == 'zone'; c = {'t': 'z' if zone else 's', 'p': d.get('points')}
    c.update((s, d[k]) for k, s, _ in NAMES if d.get(k))
    if zone:
        c['z'] = d.get('size_m')
        if d.get('tappe'): c['q'] = d['tappe']
    elif d.get('length'): c['l'] = d['length']
    if d.get('event'): c['e'] = d['event']
    if d.get('event_on'): c['v'] = 1
    if d.get('event_auto'): c['a'] = 1
    o = _clean(c, sizes); c['p'] = o['points']
    if zone and 'q' in c: c['q'] = o['tappe']
    c.update((s, o[k]) for k, s, _ in NAMES if s in c)
    if 'e' in c:
        base = lambda k, a: a[0] if isinstance(a[0], str) else a[2]
        c['e'] = [{k: v for k, v in e.items() if k in ('type', 'at', 'km') or k == 'side' or v != base(k, race.OPT[e['type']][k])} for e in o['event']]
    z = zlib.compressobj(9, zlib.DEFLATED, 15); b = json.dumps(c, ensure_ascii=False, separators=(',', ':')).encode('utf8')
    if len(b) > MAX_JSON: raise Bad('Questa pista \u00e8 troppo grande per un codice.')
    return HEAD + base64.urlsafe_b64encode(z.compress(b) + z.flush()).decode().rstrip('=')


def decode(text, sizes):
    """a pasted text (blanks and line breaks of a chat are fine) back to a request of the page; Bad = says why it is refused"""
    if not isinstance(text, str) or not text.strip(): raise Bad('Incolla qui un codice che comincia con %s.' % HEAD)
    if len(text) > MAX_CODE: raise Bad('Il testo \u00e8 troppo lungo per essere un codice di pista.')
    t = re.sub(r'\s+', '', text); m = re.match(r'ACSB(\d{1,4})-(.*)$', t)
    if not m: raise Bad('Questo non \u00e8 un codice di pista: deve cominciare con %s.' % HEAD)
    if m.group(1) != '1': raise Bad('Questo codice viene da una versione pi\u00f9 nuova del programma: aggiornalo per aprirlo.')
    if not re.fullmatch(r'[A-Za-z0-9_-]+', m.group(2)): raise Bad(BROKEN)
    try:
        b = base64.urlsafe_b64decode(m.group(2) + '=' * (-len(m.group(2)) % 4)); z = zlib.decompressobj(); j = z.decompress(b, MAX_JSON + 1)
    except (ValueError, zlib.error): raise Bad(BROKEN)
    if len(j) > MAX_JSON: raise Bad('Il codice contiene troppi dati.')
    if not z.eof or z.unused_data: raise Bad(BROKEN)          # the whole text arrived and its checksum is right

    def no(_): raise ValueError
    try: d = json.loads(j.decode('utf8'), parse_constant=no)
    except (ValueError, RecursionError): raise Bad(BROKEN)
    return _clean(d, sizes)


PAGE = r'''<style>#cd textarea{width:100%;height:132px;padding:10px 11px;border:1px solid #8b949a;border-radius:4px;background:#fff;color:var(--ink);font:13px/1.45 Consolas,monospace;resize:vertical;overflow-wrap:anywhere;margin-top:14px} #cd textarea:focus-visible{outline:3px solid var(--ink);outline-offset:2px;box-shadow:0 0 0 2px var(--yel)} #cd .res{margin-top:12px} #cd{width:min(600px,92vw)}</style>
<dialog id="cd" aria-labelledby="cdt"><div class="ch"><h2 id="cdt"></h2><button type="button" onclick="$('cd').close()">Chiudi</button></div><div class="cb"><p id="cdp"></p><textarea id="cdx" spellcheck="false" autocomplete="off" aria-label="Codice della pista"></textarea><div class="res" id="cdr" role="status" hidden></div>
<div class="row" id="cdo"><button type="button" onclick="codeCopy()">Copia</button><button type="button" onclick="codeSave()">Salva in un file</button></div><div class="row" id="cdi"><button type="button" onclick="codeLoad()">Carica nella pagina</button><button type="button" onclick="$('cdf').click()">Apri un file</button><input type="file" id="cdf" accept=".acsb,.txt,text/plain" hidden onchange="codeFile(this)"></div></div></dialog>
<script>
// ---- a track as a text: made and checked by the program, nothing leaves this computer
function codeSay(t,bad){ $('cdr').textContent=t; $('cdr').className='res '+(bad?'err':'ok'); $('cdr').hidden=!t; }
function codeBox(out,text){ $('cdt').textContent=out?'Codice della pista':'Incolla un codice'; $('cdp').textContent=out?'Chi lo incolla nel suo programma ritrova percorso, nome e allestimento gara. Vede anche il punto esatto della partenza: se \u00e8 casa tua, spostala prima.':'Il codice riempie la pagina. La pista si crea solo quando premi il pulsante giallo.'; $('cdx').value=text; $('cdx').readOnly=out; $('cdo').hidden=!out; $('cdi').hidden=out; codeSay(''); if(!$('cd').open) $('cd').showModal(); $('cdx').focus(); if(out) $('cdx').select(); }
const codeAsk=async(u,b)=>{ try{ return await api(u,b); }catch(e){ return {error:'Il programma non risponde: controlla che la sua finestra sia aperta.'}; } };
async function codeCopy(){ let ok=false; $('cdx').focus(); $('cdx').select(); try{ ok=document.execCommand('copy'); }catch(e){} if(!ok) try{ await navigator.clipboard.writeText($('cdx').value); ok=true; }catch(e){} codeSay(ok?'Codice copiato.':'Non riesco a copiarlo da solo: premi Ctrl+C.',!ok); }
async function codeOut(){ say(''); if(mode=='stage'&&S.pts.length<2) return say('Metti sulla mappa almeno la partenza e l\'arrivo.'); if(!S.pts.length) return say('Fai clic sulla mappa per scegliere il centro della zona.');
  const r=await codeAsk('/api/code',request()); if(r.error) return say(r.error); codeBox(true,r.code); await codeCopy(); if(S.extra) $('cdp').textContent+=' Le modifiche scritte a mano nel file di questa pista non entrano nel codice.'; }
function codeSave(){ const a=document.createElement('a'), u=URL.createObjectURL(new Blob([$('cdx').value+'\n'],{type:'text/plain'})); a.href=u; a.download=($('name').value.normalize('NFD').replace(/[^A-Za-z0-9 _-]/g,'').trim().replace(/\s+/g,'_').slice(0,60)||'pista')+'.acsb'; a.click(); setTimeout(()=>URL.revokeObjectURL(u),60000); }
async function codeFile(inp){ const f=inp.files[0]; inp.value=''; if(!f) return; if(f.size>40000) return codeSay('Il file \u00e8 troppo grande per essere un codice di pista.',true); $('cdx').value=(await f.text()).trim(); codeLoad(); }
async function codeLoad(){ const r=await codeAsk('/api/decode',{code:$('cdx').value}); if(r.error) return codeSay(r.error,true);
  const m=r.type=='zone'?'zone':'stage', n=state[m]=blank(); n.pts=r.points; n.tappe=r.tappe||[]; n.ev=r.event; n.on=r.event_on; n.auto=r.event_auto; if(r.size_m) n.size=r.size_m; n.form={name:r.name,city:r.city,sub:r.subtitle,len:r.length||''}; ['name','city','sub'].forEach(k=>{ n.touched[k]=!!n.form[k]; });
  setMode(m); $('cd').close(); gjsay(`Codice caricato${r.name?': '+r.name:''}. Controlla la mappa, poi premi il pulsante giallo per creare la pista.`); }
</script>'''
