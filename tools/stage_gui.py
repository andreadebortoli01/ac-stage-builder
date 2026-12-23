"""Map GUI to create Assetto Corsa stages: click start / waypoints / finish, then build & install.
usage: python tools/stage_gui.py      (opens http://127.0.0.1:8765 in the browser)"""
import os, sys, json, re, threading, subprocess, webbrowser, urllib.parse, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WORK as ROOT, APP, py_cmd, find_ac, save_config, first_run
first_run()
STAGES = os.path.join(ROOT, 'stages')
LOGS = os.path.join(ROOT, 'build', 'gui_logs'); os.makedirs(LOGS, exist_ok=True)
JOBS = {}

HTML = r'''<!doctype html><html lang="it"><head><meta charset="utf-8"><title>Creatore PS per Assetto Corsa</title><link rel="icon" href="/logo.svg">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 :root{--bg:#171a1f;--panel:#20242b;--card:#272c34;--line:#363c46;--txt:#e9ecf0;--mut:#9aa3ae;--acc:#f5b400;--blue:#3d7be0;--red:#e8413a;--green:#2ecc71}
 *{box-sizing:border-box} html,body{margin:0;height:100%;font-family:'Segoe UI',Arial,sans-serif;background:var(--bg);color:var(--txt)}
 #map{position:absolute;left:380px;right:0;top:0;bottom:0}
 #side{position:absolute;left:0;top:0;bottom:0;width:380px;overflow:auto;background:var(--panel);border-right:1px solid var(--line)}
 header{padding:16px 18px 12px;border-bottom:1px solid var(--line);background:linear-gradient(135deg,#2a2f38,#1e2228)}
 header h1{margin:0;font-size:19px;letter-spacing:.3px} header h1 b{color:var(--acc)} header div{font-size:12px;color:var(--mut);margin-top:3px}
 .card{margin:12px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
 .card h2{margin:0 0 8px;font-size:13.5px;text-transform:uppercase;letter-spacing:.8px;color:var(--acc);display:flex;align-items:center;gap:8px}
 .num{display:inline-grid;place-items:center;width:20px;height:20px;border-radius:50%;background:var(--acc);color:#111;font-size:12px;font-weight:700}
 .hint{font-size:12.5px;color:var(--mut);line-height:1.5} .dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin:0 5px 0 0;vertical-align:-1px;border:1px solid #fff8}
 label{display:block;font-size:11.5px;color:var(--mut);margin:9px 0 3px}
 input[type=text],input[type=number],select{width:100%;padding:8px 9px;border-radius:7px;border:1px solid var(--line);background:#171a1f;color:#fff;font-size:13.5px}
 input:focus{outline:1px solid var(--acc)}
 button{padding:9px 12px;border:0;border-radius:7px;background:var(--blue);color:#fff;font-weight:600;cursor:pointer;font-size:13px}
 button:hover{filter:brightness(1.12)} button.sec{background:#3a404a} button.big{width:100%;padding:12px;font-size:15px;background:var(--acc);color:#111;margin-top:10px}
 button.stop{background:var(--red);width:100%;margin-top:8px} button:disabled{opacity:.45;cursor:default;filter:none}
 .row{display:flex;gap:7px;margin-top:8px} .row>*{flex:1}
 .stats{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;margin-top:8px}
 .stat{background:#1b1f25;border-radius:7px;padding:7px 8px;text-align:center} .stat b{display:block;font-size:16px;color:#fff} .stat span{font-size:10.5px;color:var(--mut)}
 #prof{width:100%;height:110px;margin-top:8px;background:#1b1f25;border-radius:7px}
 .bar{height:10px;background:#1b1f25;border-radius:6px;overflow:hidden;margin-top:10px} .bar div{height:100%;width:0;background:linear-gradient(90deg,var(--acc),#ffd75e);transition:width .6s}
 .phases{margin-top:8px;font-size:12.5px} .ph{display:flex;align-items:center;gap:7px;padding:2px 0;color:var(--mut)} .ph.on{color:#fff} .ph.ok{color:var(--green)}
 .spin{width:12px;height:12px;border:2px solid #fff3;border-top-color:var(--acc);border-radius:50%;animation:sp 0.8s linear infinite;display:inline-block}
 @keyframes sp{to{transform:rotate(360deg)}}
 details{margin-top:8px} summary{cursor:pointer;font-size:12px;color:var(--mut)}
 #log{white-space:pre-wrap;font:11px Consolas,monospace;background:#0f1114;color:#9fe39f;border-radius:7px;padding:8px;margin-top:6px;max-height:220px;overflow:auto}
 .res{margin-top:10px;font-size:13px;padding:9px;border-radius:7px;display:none} .res.ok{background:#1f3a2a;color:#9ff0bd;display:block} .res.err{background:#3d1f1f;color:#ffb3b3;display:block}
 .leaflet-container{background:#1b1f25}
</style></head><body>
<div id="side">
 <header><img src="/logo.svg" width="46" height="46" style="float:left;margin:0 12px 0 0"><h1>Creatore <b>PS</b> &rarr; Assetto Corsa</h1><div>Strade reali da OpenStreetMap, quote TINITALY, installazione automatica</div><div style="margin-top:4px">&copy; Andrea De Bortoli &middot; <a style="color:#f5b400" href="https://github.com/andreadebortoli01" target="_blank">github.com/andreadebortoli01</a></div></header>
 <div class="card"><h2><span class="num">1</span>Percorso</h2>
  <div class="hint"><span class="dot" style="background:var(--green)"></span>1&ordm; clic: partenza &nbsp; <span class="dot" style="background:var(--blue)"></span>passaggi &nbsp; <span class="dot" style="background:var(--red)"></span>ultimo: arrivo<br>
  Trascina i punti per correggerli, clic destro per toglierli.</div>
  <div class="row"><input type="text" id="q" placeholder="Cerca località (es. Pedavena)" onkeydown="if(event.key=='Enter')search()"><button class="sec" style="flex:0 0 60px" onclick="search()">Vai</button></div>
  <div class="row"><button class="sec" onclick="undo()">&#8630; Annulla</button><button class="sec" onclick="clearAll()">Ricomincia</button></div>
  <div class="stats"><div class="stat"><b id="sLen">&ndash;</b><span>lunghezza</span></div><div class="stat"><b id="sGain">&ndash;</b><span>dislivello</span></div><div class="stat"><b id="sMax">&ndash;</b><span>pendenza max</span></div></div>
  <svg id="prof" viewBox="0 0 340 110" preserveAspectRatio="none"></svg>
 </div>
 <div class="card"><h2><span class="num">2</span>Dettagli</h2>
  <div class="hint">Si compilano da soli quando il percorso &egrave; pronto: puoi modificarli.</div>
  <label>Nome della prova</label><input type="text" id="name" placeholder="es. Pedavena - Croce d'Aune">
  <label>Localit&agrave;</label><input type="text" id="city" placeholder="es. Pedavena (BL)">
  <label>Tratto</label><input type="text" id="sub" placeholder="es. SP473 Via Croce d'Aune">
  <label>Lunghezza ufficiale in metri (facoltativa: la partenza viene ricalcolata a ritroso dall'arrivo)</label><input type="number" id="len" placeholder="es. 7785">
  <label>Prove gi&agrave; create (per modificarle)</label><select id="stages" onchange="loadStage(this.value)"><option value="">&mdash;</option></select>
  <label>Cartella Assetto Corsa</label><div style="display:flex;gap:6px"><input type="text" id="acdir" style="flex:1" placeholder="...\steamapps\common\assettocorsa"><button type="button" onclick="saveAc()">Salva</button></div><div id="acst" style="font-size:12px;margin-top:3px"></div>
 </div>
 <div class="card"><h2><span class="num">3</span>Crea</h2>
  <button class="big" id="go" onclick="build()">&#9873; Crea pista e installa in AC</button>
  <div id="prog" style="display:none">
   <div class="bar"><div id="barf"></div></div>
   <div class="hint" style="margin-top:6px"><span class="spin" id="spin"></span> <span id="phase">Avvio...</span> &middot; <span id="elapsed">0:00</span></div>
   <div class="phases" id="phases"></div>
   <button class="stop" id="stop" onclick="stopJob()">&#9632; Ferma</button>
  </div>
  <div class="res" id="res"></div>
  <details><summary>Dettagli tecnici (registro)</summary><div id="log"></div></details>
 </div>
</div>
<div id="map"></div>
<script>
const map=L.map('map').setView([45.95,11.9],10);
const osm=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap'}).addTo(map);
const sat=L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',{maxZoom:19,attribution:'Esri World Imagery'});
const topo=L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png',{maxZoom:17,attribution:'OpenTopoMap'});
L.control.layers({'Mappa':osm,'Satellite':sat,'Topografica':topo}).addTo(map);
let pts=[],markers=[],line=null,geom=[],editId=null,job=null,t0=0,timer=null;
let touched={name:false,city:false,sub:false},descTimer=null,profTimer=null;
['name','city','sub'].forEach(id=>document.getElementById(id).addEventListener('input',()=>touched[id]=true));
const icon=c=>L.divIcon({className:'',html:`<div style="width:18px;height:18px;border-radius:50%;background:${c};border:3px solid #fff;box-shadow:0 0 6px #000"></div>`,iconSize:[18,18],iconAnchor:[9,9]});
function redraw(){
  markers.forEach(m=>map.removeLayer(m)); markers=[];
  pts.forEach((p,i)=>{
    const c=i==0?'#2ecc71':(i==pts.length-1&&pts.length>1?'#e8413a':'#3d7be0');
    const m=L.marker(p,{draggable:true,icon:icon(c)}).addTo(map);
    m.bindTooltip(i==0?'Partenza':(i==pts.length-1?'Arrivo':'Passaggio '+i));
    m.on('dragend',e=>{const ll=e.target.getLatLng();pts[i]=[ll.lat,ll.lng];redraw();});
    m.on('contextmenu',()=>{pts.splice(i,1);redraw();});
    markers.push(m);
  });
  route();
}
map.on('click',e=>{pts.push([e.latlng.lat,e.latlng.lng]);redraw();});
function undo(){pts.pop();redraw();}
function clearAll(){pts=[];editId=null;touched={name:false,city:false,sub:false};['name','city','sub','len'].forEach(i=>document.getElementById(i).value='');document.getElementById('stages').value='';redraw();}
function setStats(l,g,m){document.getElementById('sLen').textContent=l;document.getElementById('sGain').textContent=g;document.getElementById('sMax').textContent=m;}
async function route(){
  if(line){map.removeLayer(line);line=null;} document.getElementById('prof').innerHTML='';
  if(pts.length<2){setStats('\u2013','\u2013','\u2013');return;}
  setStats('...','...','...');
  const c=pts.map(p=>p[1].toFixed(6)+','+p[0].toFixed(6)).join(';');
  try{
    const r=await (await fetch('/api/route?c='+encodeURIComponent(c))).json(); const g=r.routes[0];
    geom=g.geometry.coordinates.map(x=>[x[1],x[0]]);
    line=L.polyline(geom,{color:'#f5b400',weight:6,opacity:.95}).addTo(map);
    setStats((g.distance/1000).toFixed(2)+' km','...','...');
    describe(); clearTimeout(profTimer); profTimer=setTimeout(()=>profile(g.distance),900);
  }catch(e){setStats('errore','','');}
}
async function profile(dist){
  // ~120 samples along the route
  const cum=[0]; for(let i=1;i<geom.length;i++){cum.push(cum[i-1]+map.distance(geom[i-1],geom[i]));}
  const n=120, tot=cum[cum.length-1], sm=[];
  for(let k=0;k<n;k++){const d=tot*k/(n-1); let i=cum.findIndex(v=>v>=d); if(i<1)i=1; const t=(d-cum[i-1])/Math.max(cum[i]-cum[i-1],1e-6);
    sm.push([geom[i-1][0]+(geom[i][0]-geom[i-1][0])*t, geom[i-1][1]+(geom[i][1]-geom[i-1][1])*t]);}
  const r=await (await fetch('/api/elev',{method:'POST',body:JSON.stringify(sm)})).json(); if(!r.h) return;
  const h=r.h, mn=Math.min(...h), mx=Math.max(...h), step=tot/(n-1);
  let gain=0,gmax=0; for(let i=1;i<n;i++){const dh=h[i]-h[i-1]; if(dh>0)gain+=dh; if(i>2){const g=Math.abs((h[i]-h[i-3])/(3*step))*100; gmax=Math.max(gmax,g);}}
  setStats((tot/1000).toFixed(2)+' km','+'+Math.round(gain)+' m',gmax.toFixed(0)+' %');
  const X=i=>i/(n-1)*340, Y=v=>100-(v-mn)/Math.max(mx-mn,1)*88;
  let d='M0,110 '+h.map((v,i)=>'L'+X(i).toFixed(1)+','+Y(v).toFixed(1)).join(' ')+' L340,110 Z';
  document.getElementById('prof').innerHTML=`<path d="${d}" fill="#f5b40033" stroke="#f5b400" stroke-width="1.5"/><text x="4" y="12" fill="#9aa3ae" font-size="10">${Math.round(mx)} m</text><text x="4" y="106" fill="#9aa3ae" font-size="10">${Math.round(mn)} m</text>`;
}
function describe(){ clearTimeout(descTimer); descTimer=setTimeout(async()=>{
  const mid=geom.length?geom[Math.floor(geom.length/2)]:null;
  const r=await (await fetch('/api/describe?p='+encodeURIComponent(JSON.stringify(pts))+(mid?'&m='+encodeURIComponent(JSON.stringify(mid)):''))).json(); if(r.error) return;
  if(!touched.name&&r.name) document.getElementById('name').value=r.name;
  if(!touched.city&&r.city) document.getElementById('city').value=r.city;
  if(!touched.sub&&r.subtitle) document.getElementById('sub').value=r.subtitle; },1200); }
async function search(){ const q=document.getElementById('q').value; if(!q) return;
  const r=await (await fetch('/api/search?q='+encodeURIComponent(q))).json(); if(r.length) map.setView([+r[0].lat,+r[0].lon],14); }
const PH=[['dati','Scarico strade, case e boschi (OSM)'],['dtm','Scarico le quote (DTM 10 m)'],['far','Scarico il rilievo all\'orizzonte'],['sat','Immagine satellitare'],
          ['route','Calcolo il tracciato'],['terrain','Terreno'],['houses','Case'],['trees','Alberi e vigneti'],['built','Salvataggio pista'],['check','Controllo qualit\u00e0'],['cover','Copertina'],['inst','Installazione in AC']];
function progress(log){
  const has=s=>log.indexOf(s)>=0; let p=2, cur='dati';
  const m=[...log.matchAll(/OSM (\d+)\/(\d+)/g)].pop(); if(m){p=2+8*m[1]/m[2];}
  if(has('tinitaly')){p=12;cur='dtm';}
  const f=[...log.matchAll(/far dem (\d+)\/6561/g)].pop(); if(f){p=15+25*f[1]/6561;cur='far';}
  if(has('far dem ')&&has('far: cached')||/far dem [\d.]+ [\d.]+/.test(log)){p=40;cur='sat';}
  if(has('s2 mosaic')||has('s2: cached')){p=45;cur='route';}
  if(has('route total')){p=52;cur='terrain';} if(has('terrain points')){p=62;cur='houses';}
  if(has('buildings ')){p=70;cur='trees';} if(has('vine rows')){p=85;cur='built';}
  if(has('track built')){p=90;cur='check';} if(has('@@FASE copertina')){p=94;cur='cover';} if(has('@@FASE installazione')){p=96;cur='inst';} if(has('installed ->')){p=100;cur='';}
  const ci=PH.findIndex(x=>x[0]==cur);
  document.getElementById('phases').innerHTML=PH.map((x,i)=>`<div class="ph ${i<ci||cur==''?'ok':(i==ci?'on':'')}">${i<ci||cur==''?'&#10004;':(i==ci?'<span class="spin"></span>':'&#9675;')} ${x[1]}</div>`).join('');
  document.getElementById('barf').style.width=p+'%'; document.getElementById('phase').textContent=ci>=0?PH[ci][1]:'Fatto';
}
async function build(){
  const name=document.getElementById('name').value.trim();
  if(pts.length<2){alert('Metti almeno partenza e arrivo');return;} if(!name){alert('Dai un nome alla prova');return;}
  const body={name,city:document.getElementById('city').value.trim(),subtitle:document.getElementById('sub').value.trim(),length:+document.getElementById('len').value||null,points:pts,edit_id:editId};
  document.getElementById('go').disabled=true; document.getElementById('res').className='res';
  const r=await (await fetch('/api/build',{method:'POST',body:JSON.stringify(body)})).json(); job=r.id; attach(r.name);
}
function attach(rname){
  const r={name:rname}; document.getElementById('go').disabled=true;
  document.getElementById('prog').style.display='block'; document.getElementById('stop').disabled=false; t0=Date.now();
  timer=setInterval(()=>{const s=Math.round((Date.now()-t0)/1000);document.getElementById('elapsed').textContent=Math.floor(s/60)+':'+String(s%60).padStart(2,'0');},1000);
  const poll=setInterval(async()=>{
    const s=await (await fetch('/api/log?id='+job)).json(); const lg=document.getElementById('log');
    lg.textContent=s.log; lg.scrollTop=lg.scrollHeight; progress(s.log);
    if(!s.running){clearInterval(poll);clearInterval(timer);document.getElementById('go').disabled=false;document.getElementById('stop').disabled=true;document.getElementById('spin').style.display='none';
      const res=document.getElementById('res');
      if(s.stopped){res.className='res err';res.textContent='Fermato.';}
      else if(s.ok){res.className='res ok';const rep=(s.log.match(/^.*km, elevation.*$/m)||[''])[0];
        const w=(s.log.match(/WARNING/g)||[]).length, sid=job.replace(/_\d+$/,'');
        const rd=k=>{const m=s.log.match(new RegExp('^'+k+'.*?(\\d+) interruptions.*?(\\d+) steps','m')); return m?[+m[1],+m[2]]:null;}, a=rd('course'), b=rd('side roads, middle');
        const txt=(n,x)=>x?`${n}: ${x[0]+x[1]?x[0]+' interruzioni, '+x[1]+' scalini':'nessuna interruzione, nessuno scalino'}<br>`:'';
        res.innerHTML=`<img src="/api/cover?id=${sid}&t=${Date.now()}" style="width:100%;border-radius:8px;margin-bottom:8px" onerror="this.remove()">&#10004; <b>${r.name}</b> installata: in Content Manager cerca &laquo;${r.name}&raquo;.<br>${rep}<br>${txt('Strada della prova',a)}${txt('Strade laterali',b)}${w?w+' punti da controllare (vedi registro)':''}`;}
      else{res.className='res err';res.textContent='Errore: apri "Dettagli tecnici" per il messaggio.';}
      loadList();}
  },1500);
}
async function stopJob(){ if(!job) return; if(!confirm('Fermare la creazione?')) return; await fetch('/api/stop?id='+job); }
async function loadList(){ const r=await (await fetch('/api/stages')).json(); const s=document.getElementById('stages');
  s.innerHTML='<option value="">&mdash;</option>'+r.map(x=>`<option value="${x.id}">${x.name}</option>`).join(''); }
async function loadStage(id){ if(!id) return; const c=await (await fetch('/api/stage?id='+id)).json();
  pts=[...c.waypoints,c.finish]; editId=c.id;
  document.getElementById('name').value=c.name; document.getElementById('city').value=c.city||''; document.getElementById('sub').value=c.subtitle||'';
  document.getElementById('len').value=c.start?'':(c.length||''); touched={name:true,city:true,sub:true};
  redraw(); map.fitBounds(L.latLngBounds(pts),{padding:[60,60]}); }
async function loadAc(){ const r=await (await fetch('/api/config')).json(); document.getElementById('acdir').value=r.ac_root||'';
 const st=document.getElementById('acst'); st.textContent=r.ac_root?'Trovata: le prove vengono installate qui':'Non trovata: scrivi il percorso della cartella di Assetto Corsa'; st.style.color=r.ac_root?'#7c7':'#f66'; }
async function saveAc(){ const r=await (await fetch('/api/config',{method:'POST',body:JSON.stringify({ac_root:document.getElementById('acdir').value})})).json();
 if(r.error){ const st=document.getElementById('acst'); st.textContent=r.error; st.style.color='#f66'; } else loadAc(); }
loadAc();
loadList();
(async()=>{ const r=await (await fetch('/api/jobs')).json(); if(r.length){ job=r[0]; attach(job.replace(/_\d+$/,'')); } })();
</script></body></html>'''


def slug(s):
    s = s.lower()
    for a, b in (('à', 'a'), ('è', 'e'), ('é', 'e'), ('ì', 'i'), ('ò', 'o'), ('ù', 'u'), ("'", '')):
        s = s.replace(a, b)
    return re.sub(r'[^a-z0-9]+', '_', s).strip('_')[:40] or 'stage'


def run_job(jid, cfg_path):
    logp = os.path.join(LOGS, jid + '.txt')
    with open(logp, 'w', encoding='utf8') as lf:
        p = subprocess.Popen(py_cmd('make_stage.py', cfg_path), stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT,
                             env=dict(os.environ, PYTHONUNBUFFERED='1'))
        JOBS[jid]['proc'] = p
        p.wait()
    JOBS[jid]['running'] = False; JOBS[jid]['ok'] = p.returncode == 0


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype='application/json'):
        b = body.encode('utf8') if isinstance(body, str) else body
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        if u.path == '/':
            return self.send(200, HTML, 'text/html; charset=utf-8')
        if u.path == '/logo.svg':
            return self.send(200, open(os.path.join(APP, 'docs', 'logo.svg'), 'rb').read(), 'image/svg+xml')
        if u.path == '/api/config':
            return self.send(200, json.dumps({'ac_root': find_ac()}))
        if u.path == '/api/route':
            r = requests.get('https://router.project-osrm.org/route/v1/driving/' + q['c'][0], params={'overview': 'full', 'geometries': 'geojson'},
                             headers={'User-Agent': 'ac-track-builder/1.0'}, timeout=60)
            return self.send(r.status_code, r.text)
        if u.path == '/api/search':
            r = requests.get('https://nominatim.openstreetmap.org/search', params={'q': q['q'][0], 'format': 'json', 'limit': 1},
                             headers={'User-Agent': 'ac-track-builder/1.0'}, timeout=30)
            return self.send(200, r.text)
        if u.path == '/api/describe':
            pts = json.loads(q['p'][0])
            H_ = {'User-Agent': 'ac-track-builder/1.0'}
            def rev(lat, lon, zoom):
                r = requests.get('https://nominatim.openstreetmap.org/reverse', params={'lat': lat, 'lon': lon, 'format': 'json', 'zoom': zoom,
                                 'addressdetails': 1, 'accept-language': 'it'}, headers=H_, timeout=30)
                time.sleep(1.05); return r.json()
            def town(a):
                ad = a.get('address', {})
                return ad.get('village') or ad.get('town') or ad.get('city') or ad.get('municipality') or a.get('name') or ''
            def landmark(lat, lon):
                """named mountain pass / saddle / peak within ~400 m (OSM API, small box)"""
                try:
                    d = 0.004
                    r = requests.get('https://api.openstreetmap.org/api/0.6/map', params={'bbox': '%f,%f,%f,%f' % (lon - d * 1.4, lat - d, lon + d * 1.4, lat + d)}, headers=H_, timeout=40)
                    import xml.etree.ElementTree as ET, math as m_
                    best = None
                    for n in ET.fromstring(r.content).iter('node'):
                        t = {x.get('k'): x.get('v') for x in n.iter('tag')}
                        if 'name' in t and (t.get('mountain_pass') == 'yes' or t.get('natural') in ('saddle', 'peak')):
                            dd = m_.hypot(float(n.get('lat')) - lat, (float(n.get('lon')) - lon) * 0.7)
                            if t.get('natural') == 'peak' and t.get('mountain_pass') != 'yes' and dd > 0.0013: continue   # peaks only if ~on the finish
                            if best is None or dd < best[0]: best = (dd, t['name'])
                    return best[1] if best else ''
                except Exception:
                    return ''
            out = {}
            try:
                a0 = rev(pts[0][0], pts[0][1], 14); a1 = rev(pts[-1][0], pts[-1][1], 14)
                st = town(a0); fi = landmark(*pts[-1]) or town(a1)
                if fi == st:   # same village: use the hamlets
                    ad1 = a1.get('address', {}); ad0 = a0.get('address', {})
                    fi = ad1.get('hamlet') or ad1.get('isolated_dwelling') or ad1.get('suburb') or fi
                    st = ad0.get('hamlet') or ad0.get('suburb') or st
                prov = a0.get('address', {}).get('ISO3166-2-lvl6', '').replace('IT-', '')
                comune = a0.get('address', {}).get('city') or a0.get('address', {}).get('town') or town(a0)
                mid = json.loads(q['m'][0]) if 'm' in q else (pts[len(pts) // 2] if len(pts) > 2 else [(pts[0][0] + pts[-1][0]) / 2, (pts[0][1] + pts[-1][1]) / 2])
                road = rev(mid[0], mid[1], 17).get('address', {}).get('road', '')
                out = {'name': '%s - %s' % (st, fi) if fi and fi != st else st, 'city': '%s (%s)' % (comune, prov) if prov else comune, 'subtitle': road}
            except Exception as e:
                out = {'error': str(e)}
            return self.send(200, json.dumps(out, ensure_ascii=False))
        if u.path == '/api/stop':
            jid = q['id'][0]; j = JOBS.get(jid)
            if j and j.get('proc') and j['running']:
                subprocess.call(['taskkill', '/T', '/F', '/PID', str(j['proc'].pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                j['stopped'] = True
            return self.send(200, '{}')
        if u.path == '/api/jobs':
            out = []
            for f in sorted(os.listdir(LOGS), key=lambda f: -os.path.getmtime(os.path.join(LOGS, f)))[:5]:
                lp = os.path.join(LOGS, f); log = open(lp, encoding='utf8', errors='replace').read()
                if 'installed ->' not in log and 'Traceback' not in log and time.time() - os.path.getmtime(lp) < 600:
                    out.append(f[:-4])
            return self.send(200, json.dumps(out))
        if u.path == '/api/stages':
            out = []
            for f in sorted(os.listdir(STAGES)):
                if f.endswith('.json'):
                    c = json.load(open(os.path.join(STAGES, f), encoding='utf8')); out.append({'id': c['id'], 'name': c['name']})
            return self.send(200, json.dumps(out))
        if u.path == '/api/stage':
            return self.send(200, open(os.path.join(STAGES, slug(q['id'][0]) + '.json'), encoding='utf8').read())
        if u.path == '/api/cover':
            fp = os.path.join(ROOT, 'build', 'tracks', slug(q['id'][0]), 'ui', 'preview.png')
            return self.send(200, open(fp, 'rb').read(), 'image/png') if os.path.exists(fp) else self.send(404, '{}')
        if u.path == '/api/log':
            jid = q['id'][0]; j = JOBS.get(jid, {})
            lp = os.path.join(LOGS, jid + '.txt')
            try: log = open(lp, encoding='utf8', errors='replace').read()[-12000:]
            except Exception: log = ''
            if not j and os.path.exists(lp):   # job started by a previous run of this app: infer its state from the log
                done = 'installed ->' in log; failed = 'Traceback' in log or 'Error' in log
                j = {'running': not done and not failed and time.time() - os.path.getmtime(lp) < 600, 'ok': done}
            return self.send(200, json.dumps({'log': log, 'running': j.get('running', False), 'ok': j.get('ok', False), 'stopped': j.get('stopped', False)}))
        self.send(404, '{}')

    def do_POST(self):
        if self.path == '/api/config':
            d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            r_ = os.path.normpath((d.get('ac_root') or '').strip().strip('"'))
            if not os.path.isdir(os.path.join(r_, 'content', 'tracks')):
                return self.send(200, json.dumps({'error': 'In questa cartella non c\'\u00e8 content\\tracks: scegli la cartella assettocorsa'}))
            save_config(ac_root=r_)
            return self.send(200, '{}')
        if self.path == '/api/elev':
            pts = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            h = []
            try:
                for k in range(0, len(pts), 100):
                    r = requests.get('https://api.opentopodata.org/v1/eudem25m', params={'locations': '|'.join('%.5f,%.5f' % tuple(p) for p in pts[k:k + 100])},
                                     headers={'User-Agent': 'ac-track-builder/1.0'}, timeout=30).json()
                    h += [x['elevation'] or 0 for x in r['results']]; time.sleep(1.05)
                return self.send(200, json.dumps({'h': h}))
            except Exception as e:
                return self.send(200, json.dumps({'error': str(e)}))
        if self.path != '/api/build': return self.send(404, '{}')
        d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        pts = d['points']; sid = slug(d['name'])
        if d.get('edit_id') != sid:            # a new stage never overwrites an existing one
            base, k = sid, 2
            while os.path.exists(os.path.join(STAGES, sid + '.json')): sid = '%s_%d' % (base, k); k += 1
        cfg = {'id': sid, 'name': d['name'], 'banner': d['name'].upper(), 'subtitle': d.get('subtitle') or d.get('city', ''),
               'description': '%s%s. Tracciato da OpenStreetMap, quote DTM TINITALY 10 m.' % (d['name'], (' - ' + d['subtitle']) if d.get('subtitle') else ''),
               'city': d.get('city', ''), 'country': 'Italy', 'year': time.localtime().tm_year,
               'tags': ['A2B', 'point to point', 'Italy', 'tarmac'], 'finish': pts[-1], 'margin_m': 1500}
        if d.get('length'):
            cfg['waypoints'] = pts[:-1]; cfg['length'] = float(d['length'])
        else:
            cfg['waypoints'] = pts[:-1]; cfg['start'] = pts[0]
        old = os.path.join(STAGES, sid + '.json')
        if os.path.exists(old):   # keep hand-made extras (pads, widths, ...)
            prev = json.load(open(old, encoding='utf8'))
            for k in ('pads', 'widths', 'approach', 'beyond', 'start_offset', 'min_radius', 'guardrails'):
                if k in prev and k not in cfg: cfg[k] = prev[k]
            # new points -> data must be re-downloaded if the area changed
            meta = os.path.join(ROOT, 'data', 'stages', sid, 'meta.json')
            if prev.get('finish') != cfg['finish'] or prev.get('waypoints') != cfg['waypoints']:
                if os.path.exists(meta): os.remove(meta)
                for f in ('osm_all.json', 'tinitaly.npz', 'far.npz', 's2_mosaic.jpg', 'far_photo.jpg', 'canopy.npz'):
                    fp = os.path.join(ROOT, 'data', 'stages', sid, f)
                    if os.path.exists(fp): os.remove(fp)
        json.dump(cfg, open(old, 'w', encoding='utf8'), indent=2, ensure_ascii=False)
        jid = sid + '_%d' % int(time.time())
        JOBS[jid] = {'running': True, 'ok': False}
        threading.Thread(target=run_job, args=(jid, old), daemon=True).start()
        self.send(200, json.dumps({'id': jid, 'name': d['name'], 'stage': sid}))


def main():
    try:
        srv = ThreadingHTTPServer(('127.0.0.1', 8765), H)
    except OSError:      # already running: just open the page
        webbrowser.open('http://127.0.0.1:8765'); return
    print('Creatore PS: http://127.0.0.1:8765  (chiudi questa finestra per fermarlo)')
    threading.Timer(1.0, lambda: webbrowser.open('http://127.0.0.1:8765')).start()
    srv.serve_forever()


if __name__ == '__main__':
    main()
