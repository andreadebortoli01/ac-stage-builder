"""the 3D of the page: the viewer of the program (tools/scene3d.py), fed with one track written on the disk instead of the answers of the program.
docs/3d/viewer.js is made from the script of scene3d.PAGE, so the page and the program always show the same thing."""
import os, sys, json, re
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'tools'))

HEAD = r'''// made by site/view3d.py from tools/scene3d.py: do not edit
(()=>{
const $=id=>document.getElementById(id), box=$('pv'), TXT=JSON.parse(box.dataset.t), L_=document.documentElement.lang, esc=s=>String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
const num=(v,d=0)=>(+v).toLocaleString(L_,{minimumFractionDigits:d,maximumFractionDigits:d}), GREEN='#1f9d55', mode='stage', S={size:0};
const stopLook=(i,n)=>i==0?[GREEN,TXT.marks[0]]:[i==n-1?'#d8262b':'#2f66c4',i==n-1?TXT.marks[1]:i];
'''
TAIL = r'''
document.querySelectorAll('input[name=pvm]').forEach(e=>e.addEventListener('change',()=>pv.guide(e.value=='guide')));
document.querySelectorAll('input[name=pvv]').forEach(e=>e.addEventListener('change',()=>pv.speed(+e.value)));
$('pgR').addEventListener('input',e=>pv.jump(e.target.value/1000)); $('pgP').addEventListener('click',()=>pv.play());
box.open=true; pv.show(box.dataset.src);
})();
'''


def script():
    import scene3d
    s = re.search(r'<script>(.*?)</script>', scene3d.PAGE, re.S)[1]
    def r(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (s.count(a), a); s = s.replace(a, b)
    r("'Pendenza del percorso':'Pendenza delle strade'", "TXT.slope:TXT.slope"); r("'oltre '+a+' %'", "TXT.over+' '+a+' %'")
    r("const N_=[...r.notes]; if(!r.osm) N_.push('Strade attorno e case compaiono dopo il primo download della pista.'); if(shown<Math.min(r.houses_all,r.houses.length)||r.houses.length<r.houses_all) N_.push(`Disegnate ${num(shown)} case su ${num(r.houses_all)}, le pi\\u00f9 vicine.`);", "")
    r("N_.map(t=>`<p>${esc(t)}</p>`).join('')+`Quote: ${esc(r.source)}. Strade${r.osm?' e case':''}: \\u00a9 OpenStreetMap contributors`", "`${esc(r.source)} \\u00b7 \\u00a9 OpenStreetMap contributors`")
    r("$('pvgo').parentNode.title=C?'':'Serve un percorso: in una zona aggiungi almeno due tappe'; ", ""); r("run.on?'Ferma':run.d>=G.s[G.s.length-1]?'Da capo':'Riprendi'", "run.on?TXT.go[0]:run.d>=G.s[G.s.length-1]?TXT.go[2]:TXT.go[1]")
    r("'La scheda video ha interrotto l\\u2019anteprima. Chiudi e riaprila.'", "TXT.no")
    r("cv.addEventListener('wheel',e=>{ e.preventDefault();", "cv.addEventListener('wheel',e=>{ if(document.activeElement!=cv&&!e.ctrlKey) return; e.preventDefault();")          # the wheel goes on scrolling the page until the model is clicked
    s = re.sub(r"\$\('pv'\)\.addEventListener\('close'.*?\n", '', s)
    a, b = s.index('async function open(){'), s.index('return {open,')
    s = s[:a] + '''async function show(src){ if(!start()) return wait(TXT.no); wait(TXT.wait,true);
  try{ const q=await fetch(src); if(!q.ok) throw 0; const r=await q.json(); build3(r); G.low=r.low; cam.y=.9; wait(''); ask(); let on=true, was=0; const stop=()=>{ on=false; }; ['pointerdown','keydown','wheel'].forEach(n=>cv.addEventListener(n,stop,{passive:true,once:true}));
    const slow=t=>{ if(!on||run) return; const v=cv.getBoundingClientRect(); if(v.bottom>0&&v.top<innerHeight&&!document.hidden){ cam.y+=Math.min(.05,(t-(was||t))/1000)*.07; ask(); } was=t; requestAnimationFrame(slow); }; if(!matchMedia('(prefers-reduced-motion:reduce)').matches) requestAnimationFrame(slow);      // turns slowly until somebody touches it
  }catch(e){ wait(TXT.no); } }
''' + s[b:].replace('return {open,', 'return {show,')
    return HEAD + s + TAIL


def data(home, track):
    """the scene of the track, None where its data are not on this computer"""
    f = os.path.join(home, 'stages', track + '.json')
    if not os.path.exists(f) or not os.path.exists(os.path.join(home, 'data', 'stages', track, 'tinitaly.npz')): return None
    import scene3d
    c = json.load(open(f, encoding='utf8')); r = scene3d.scene(dict(zone=False, pts=[c['start']] + c.get('waypoints', []) + [c['finish']], line=[], id=track, length=c.get('official_length_m') or 0))
    r['marks'] = [r['marks'][0], r['marks'][-1]]; r['notes'] = []; return json.dumps(r, separators=(',', ':'), ensure_ascii=False)


def build(docs, home, track):
    d = os.path.join(docs, '3d'); os.makedirs(d, exist_ok=True); t = data(home, track); f = os.path.join(d, track + '.json')
    if t:
        with open(f, 'w', encoding='utf8', newline='\n') as g: g.write(t)
    elif not os.path.exists(f): sys.exit('no data for the 3D of ' + track)
    with open(os.path.join(d, 'viewer.js'), 'w', encoding='utf8', newline='\n') as g: g.write(script())
    return bool(t)
