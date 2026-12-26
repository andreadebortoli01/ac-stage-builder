"""Map GUI to create Assetto Corsa tracks, then build & install them: a stage from A to B (click start / waypoints / finish)
or an open-world zone (click its centre, choose the side).
usage: python tools/stage_gui.py      (opens its own window; the browser when WebView2 or pywebview is missing)
ACSB_PORT=<port> uses another port, ACSB_BROWSER=1 uses the browser, ACSB_NO_BROWSER=1 opens nothing (only the server on http://127.0.0.1:8765).
Links that open the page ready to go: #zona=45.8155,11.966,3 (centre, km)  #prova=45.8095,11.9751;45.8283,11.9400"""
import os, sys, json, math, re, threading, subprocess, webbrowser, urllib.parse, time
import numpy as np
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from paths import WORK as ROOT, APP, py_cmd, find_ac, save_config, first_run, foreign_track
import window, race, scene3d, share
from functools import lru_cache
from stage_data import UA, overpass
first_run()
STAGES = os.path.join(ROOT, 'stages')
LOGS = os.path.join(ROOT, 'build', 'gui_logs'); os.makedirs(LOGS, exist_ok=True)
JOBS = {}
PORT = int(os.environ.get('ACSB_PORT') or 8765); URL = 'http://127.0.0.1:%d' % PORT
ZONE_KM = (2, 3, 4)          # sides (km) offered for an open-world zone: add a bigger one here

HTML = r'''<!doctype html><html lang="it"><head><meta charset="utf-8"><title>Creatore PS</title><link rel="icon" href="/logo.svg">
<meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" integrity="sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=" crossorigin="">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" integrity="sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=" crossorigin=""></script>
<style>
 /* same look as the project page (site/template.html): ink on white, road-sign yellow, Archivo */
 @font-face{font-family:Archivo;src:url(/archivo.woff2) format('woff2');font-weight:400 900;font-stretch:62% 125%;font-display:swap}
 :root{color-scheme:light;--ink:#15181b;--mut:#555d64;--bg:#fff;--soft:#eef1f2;--line:#cfd5d8;--yel:#ffd21e;--blue:#2f66c4;--red:#d8262b;--green:#1f9d55;--font:Archivo,'Segoe UI',Arial,sans-serif}
 *{box-sizing:border-box} html,body{margin:0;height:100%}
 body{display:grid;grid-template-columns:clamp(370px,31vw,430px) minmax(0,1fr);height:100vh;height:100dvh;font:400 14.5px/1.45 var(--font);background:var(--bg);color:var(--ink)}
 #side{overflow:auto;background:var(--bg);border-right:3px solid var(--ink)}
 #mapbox{position:relative;min-width:0;min-height:0} #map{position:absolute;inset:0;background:var(--soft)}
 #tip{position:absolute;z-index:500;top:14px;left:60px;right:60px;margin:auto;width:fit-content;padding:10px 18px;border-radius:4px;background:var(--yel);color:var(--ink);font-weight:700;text-align:center;pointer-events:none;box-shadow:0 4px 16px -6px #0008}
 body[data-mode=stage] :is(.m-zone,.m-fixed),body[data-mode=zone] :is(.m-stage,.m-fixed),body[data-mode=fixed] :is(.m-stage,.m-zone,.m-free),[hidden]{display:none!important}
 h1,h2,h3{font-stretch:112%;font-weight:800;letter-spacing:-.02em}
 header{position:relative;display:flex;gap:14px;align-items:center;padding:14px 20px 32px;background:var(--ink);color:#fff}
 header h1{margin:0;font-size:22px;line-height:1.05;text-wrap:balance} 
 header svg{position:absolute;left:0;bottom:-1px;width:100%;height:24px} header .a{fill:var(--bg)} header .l{fill:none;stroke:var(--yel);stroke-width:4;vector-effect:non-scaling-stroke;stroke-linejoin:round}
 .card{margin:0 20px;padding:20px 0;border-top:3px solid var(--ink)} .act+.card{border-top:0}
 .open{margin:0 20px 20px}
 .card h2{margin:0 0 14px;font-size:20px;display:flex;align-items:center;gap:11px}
 .hint{margin:11px 0 0;font-size:13.5px;color:var(--mut)}
 .edit{margin:11px 0 0;padding:9px 12px;background:var(--soft);border-radius:4px;font-size:13.5px}
 .f{display:block;font-size:13.5px;font-weight:600;color:var(--ink);margin:13px 0 5px}
 input[type=text],input[type=number],select{width:100%;min-width:0;padding:9px 11px;border-radius:4px;border:1px solid #8b949a;background:#fff;color:var(--ink);font:inherit}
 input::placeholder{color:#697178}
 button{padding:9px 14px;border:1px solid #8b949a;border-radius:4px;background:#fff;color:var(--ink);font:650 14px var(--font);cursor:pointer}
 button:hover{border-color:var(--ink);background:var(--soft)} button:disabled{opacity:.45;cursor:default}
 button.big{width:100%;min-height:52px;padding:8px 14px;border:0;font-size:16.5px;font-weight:750;font-stretch:104%;background:var(--yel);color:var(--ink)} button.big:hover:not(:disabled){background:#ffdf5c} button.stop{background:var(--red);border-color:var(--red);color:#fff;width:100%;margin-top:12px} button.stop:hover{background:#b51c21}
 :is(button,input,select,summary,a,#log):focus-visible,.seg input:focus-visible+span,.leaflet-container :focus-visible{outline:3px solid var(--ink);outline-offset:2px;box-shadow:0 0 0 2px var(--yel)}
 .seg{display:flex;border:2px solid var(--ink);border-radius:4px;overflow:hidden} .seg label{flex:1;position:relative;cursor:pointer} .seg label+label{border-left:2px solid var(--ink)}
 .seg input{position:absolute;opacity:0;inset:0;margin:0;cursor:pointer} .seg span{display:block;padding:9px 6px;text-align:center;font-weight:650}
 .seg label:hover span{background:var(--soft)} .seg input:checked+span{background:var(--ink);color:#fff} .seg input:focus-visible+span{outline-offset:-5px;outline-color:var(--yel);box-shadow:none}
 .row{display:flex;gap:8px;margin-top:11px} .row>*{flex:1} .row>.fix{flex:0 0 auto}
 .act{position:sticky;bottom:0;z-index:2;display:flex;flex-wrap:wrap;gap:0 12px;align-items:center;padding:12px 20px;background:var(--bg);border-top:3px solid var(--ink)} .act .big{flex:1} .act .res{flex:0 0 100%;margin-top:9px}
 .stats{display:flex;margin-top:14px;border-top:2px solid var(--ink)} .stat{flex:1;display:flex;flex-direction:column-reverse;padding:8px 0;border-bottom:1px solid var(--line)} .stat b{font-size:21px;font-weight:750;font-stretch:88%;line-height:1.2;font-variant-numeric:tabular-nums} .stat span{font-size:13px;color:var(--mut)}
 #prof{position:relative;height:104px;margin-top:10px;overflow:hidden} #prof svg{width:calc(100% - 56px);height:100%;margin-left:56px;display:block} #prof span{position:absolute;left:0;font-size:13px;color:var(--mut);font-variant-numeric:tabular-nums} #pHi{top:13px} #pLo{bottom:3px}
 .bar{height:12px;background:var(--soft);border-radius:4px;overflow:hidden;margin-top:4px} .bar div{height:100%;width:0;background:var(--yel);transition:width .6s}
 .now{display:flex;gap:8px;align-items:center;margin-top:10px;font-weight:700} .now time{margin-left:auto;font-variant-numeric:tabular-nums}
 .phases{margin-top:9px;font-size:13.5px} .ph{display:flex;align-items:center;gap:8px;padding:2px 0;color:var(--mut)} .ph.on{color:var(--ink);font-weight:650} .ph.ok{color:#0d5a2d}
 .ph i,.spin{flex:none;width:12px;height:12px;border-radius:50%;border:2px solid #aab2b7} .spin,.ph.on i{border-color:var(--line);border-top-color:var(--ink);animation:sp .8s linear infinite}
 .ph.ok i{border:solid var(--green);border-width:0 2px 2px 0;border-radius:0;width:6px;height:11px;margin:0 4px 2px 3px;transform:rotate(45deg)}
 @keyframes sp{to{transform:rotate(360deg)}} @media(prefers-reduced-motion:reduce){.spin,.ph.on i{animation-duration:4s}}
 .tp{margin-top:14px;padding:13px;background:var(--soft);border-radius:4px} .tp h3{margin:0;font-size:15px;display:flex;justify-content:space-between;gap:8px} .tp h3 span{font-weight:400;font-stretch:100%;letter-spacing:0;color:var(--mut)} .tp p{margin:4px 0 0;font-size:13.5px;color:var(--mut)} .tp .seg{margin-top:9px;background:#fff} .tp .seg span{padding:6px 4px;font-size:13.5px}
 .tp ol{list-style:none;margin:9px 0 0;padding:0} .tp li{display:flex;align-items:center;gap:7px;padding:5px 0;border-top:1px solid var(--line)} .tp li>div{flex:1;min-width:0;line-height:1.25} .tp li b{display:block;font-size:14px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap} .tp li small{font-size:13px;color:var(--mut)}
 .tp li button{flex:none;width:30px;height:30px;padding:0;font-size:14px;line-height:1}
 .found{list-style:none;margin:8px 0 0;padding:0;border-top:1px solid var(--line)} .found li{border-bottom:1px solid var(--line)} .found button{width:100%;border:0;border-radius:0;text-align:left;font-weight:400;font-size:14px;line-height:1.3}
 .pn{flex:none;display:grid;place-items:center;width:24px;height:24px;border-radius:50%;border:2px solid #fff;color:#fff;font:750 12px/1 var(--font);box-shadow:0 0 5px #0007}
 .kinds{display:grid;grid-template-columns:repeat(3,1fr);gap:7px;margin-top:9px} .kinds button{padding:8px 4px;font-size:13.5px} .kinds button[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
 .evf{margin-top:11px;padding:13px;border:2px solid var(--ink);border-radius:4px} .evf h3{margin:0;font-size:15px} .evf .g{display:grid;grid-template-columns:1fr 1fr;gap:0 10px} .evf .f{margin-top:9px} .warn{margin:10px 0 0;padding:9px 12px;background:#fff1b8;border-radius:4px;font-size:13.5px} .warn ul{margin:4px 0 0;padding-left:18px}
 .evl{list-style:none;margin:11px 0 0;padding:0;border-top:1px solid var(--line)} .evl li{border-bottom:1px solid var(--line)} .evl button{display:flex;gap:8px;align-items:center;width:100%;padding:6px 2px;border:0;border-radius:0;text-align:left;font-weight:400} .evl [aria-current=true]{background:var(--soft);font-weight:700}
 .leaflet-tooltip.ev{font:650 12.5px var(--font);color:var(--ink);border:2px solid var(--ink);border-radius:4px;padding:3px 7px}
 details+details{margin-top:13px} .res+details{margin-top:13px} summary{cursor:pointer;font-size:13.5px;color:var(--mut)}
 #log{white-space:pre-wrap;overflow-wrap:anywhere;font:12.5px/1.45 Consolas,monospace;background:var(--ink);color:#e6eaec;border-radius:4px;padding:11px;margin-top:8px;max-height:240px;overflow:auto}
 .res{margin-top:13px;font-size:14px;padding:12px;border-radius:4px} .res.ok{background:#dff3e5;color:#0d5a2d} .res.err{background:#fbe3e3;color:#8c1418;overflow-wrap:anywhere} .res img{display:block;width:100%;border-radius:4px;margin-bottom:10px} .res p{margin:5px 0 0} .card .res{margin-top:0}
 footer{padding:4px 20px 22px;font-size:13px;color:var(--mut)} a{color:inherit;text-underline-offset:3px} footer button{margin-top:10px}
 dialog{width:min(760px,92vw);max-height:86vh;padding:0;border:3px solid var(--ink);border-radius:4px;color:var(--ink);background:#fff} dialog::backdrop{background:#0b0e10a8}
 .ch{position:sticky;top:0;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px 22px;background:var(--ink);color:#fff} .ch h2{margin:0;font-size:22px}
 .cb{padding:6px 22px 22px} .cb h3{margin:20px 0 0;padding-bottom:7px;font-size:17px;border-bottom:3px solid var(--ink)} .cb dl{margin:0} .cb dl div{display:grid;grid-template-columns:200px 1fr;gap:4px 16px;padding:8px 0;border-bottom:1px solid var(--line)} .cb dt{font-weight:700} .cb dd{margin:0;color:var(--mut)} .cb p{margin:12px 0 0;color:var(--mut)}
 .leaflet-container{font:12.5px/1.4 var(--font)} .leaflet-container .leaflet-control-attribution{font-size:12px} .leaflet-container a{color:var(--ink)} .leaflet-control-layers label{font-size:13.5px} .leaflet-bar a{color:var(--ink)}
 .pin{width:18px;height:18px;border-radius:50%;border:3px solid #fff;box-shadow:0 0 6px #000a}
 @media(max-width:799px){body{grid-template-columns:minmax(0,1fr);grid-template-rows:minmax(0,56fr) minmax(0,44fr)} #side{border-right:0;border-bottom:3px solid var(--ink)} header{padding:12px 16px 32px} header img{width:36px;height:36px} header h1{font-size:18px} .cb dl div{grid-template-columns:1fr}}
</style></head><body data-mode="stage">
<main id="side">
 <header><img src="/logo.svg" width="38" height="38" alt=""><div><h1>Creatore PS</h1></div><svg viewBox="0 0 400 30" preserveAspectRatio="none" aria-hidden="true"><path class="a" d="M0 30V22L46 17L92 20L150 9L196 14L246 5L300 12L348 6L400 11V30Z"/><path class="l" d="M0 22L46 17L92 20L150 9L196 14L246 5L300 12L348 6L400 11"/></svg></header>
 <div class="open"><label class="f" for="stages">Riprendi una pista gi&agrave; creata</label><select id="stages" onchange="loadStage(this.value)"><option value="">&mdash; nuova &mdash;</option></select></div>
 <section class="card"><h2 id="t1">Percorso</h2>
  <div class="seg" role="radiogroup" aria-label="Che cosa vuoi creare"><label><input type="radio" name="mode" value="stage" checked><span>Prova speciale</span></label><label><input type="radio" name="mode" value="zone"><span>Zona open world</span></label></div>
  <p class="edit" id="editing" hidden></p>
  <p class="hint m-zone">L'auto parte dalla strada pi&ugrave; vicina al punto; la zona &egrave; il quadrato attorno.</p>
  <p class="hint m-fixed">Pista fatta a mano (es. circuito su ghiaccio): posizione e forma restano quelle del suo file. Qui puoi cambiare i testi e ricrearla.</p>
  <div class="row"><input type="text" id="q" aria-label="Cerca localit&agrave;" placeholder="es. Pedavena, o Via Roma / Via Dante, Feltre" onkeydown="if(event.key=='Enter')search()"><button class="fix" onclick="search()">Vai</button><button class="fix m-free" id="qadd" onclick="search(true)" title="Aggiunge il posto trovato come punto del percorso">Aggiungi</button></div>
  <ul class="found" id="found" hidden></ul>
  <div class="tp m-free" id="tp" hidden></div>
  <div class="m-zone"><span class="f" id="szl">Lato della zona</span><div class="seg" id="sizes" role="radiogroup" aria-labelledby="szl"></div></div>
  <div class="row"><button class="m-free" onclick="undo()">Annulla</button><button onclick="clearAll()">Ricomincia</button><button class="m-free" onclick="$('gj').click()" title="Linea = percorso, punti = tappe, area = zona">Importa GeoJSON</button><input type="file" id="gj" accept=".geojson,.json,application/geo+json" hidden onchange="importGeo(this)"></div>
  <div class="row m-free"><button type="button" id="pv3" onclick="pv.open()">Anteprima 3D</button></div>
  <div class="row m-free"><button type="button" onclick="codeOut()" title="Un testo breve da mandare a chi vuoi: contiene percorso, nome e allestimento">Copia codice</button><button type="button" onclick="codeBox(false,'')" title="Carica la pista di un codice ricevuto">Incolla codice</button></div>
  <p class="hint" id="gjinfo" role="status" hidden></p>
  <div class="stats m-stage" id="stS" hidden><div class="stat"><b id="sLen">&ndash;</b><span>lunghezza</span></div><div class="stat"><b id="sGain">&ndash;</b><span>dislivello</span></div><div class="stat"><b id="sMax">&ndash;</b><span>pendenza max</span></div></div>
  <div class="stats m-zone"><div class="stat"><b id="zSide">&ndash;</b><span>lato</span></div><div class="stat"><b id="zArea">&ndash;</b><span>area</span></div></div>
  <p class="hint m-zone" id="zEst"></p>
  <div class="m-stage"><div id="prof" hidden><svg viewBox="0 0 340 110" preserveAspectRatio="none" role="img" aria-label="Profilo altimetrico"><path id="pPath" fill="#ffd21e" stroke="#15181b" stroke-width="2.5" vector-effect="non-scaling-stroke"/></svg><span id="pHi"></span><span id="pLo"></span></div></div>
 </section>
 <section class="card m-free"><h2>Allestimento gara</h2>
  <div class="seg" role="radiogroup" aria-label="Allestimento gara"><label><input type="radio" name="evon" value="0" checked onchange="setOn(false)"><span>No</span></label><label><input type="radio" name="evon" value="1" onchange="setOn(true)"><span>S&igrave;</span></label></div>
  <div id="evbox" hidden>
  <div class="seg" style="margin-top:9px" role="radiogroup" aria-label="Chi mette gli oggetti"><label><input type="radio" name="evmode" value="1" checked onchange="setAuto(true)"><span>Automatico</span></label><label><input type="radio" name="evmode" value="0" onchange="setAuto(false)"><span>Manuale</span></label></div>
  <p class="hint" id="evhint"></p>
  <div class="kinds" id="evkinds"></div>
  <div class="evf" id="evform" hidden></div>
  <ul class="evl" id="evlist"></ul>
  </div>
 </section>
 <section class="card"><h2>Nome</h2>
  <p class="hint m-free" style="margin-top:0">Si compila da solo, puoi cambiarlo.</p>
  <label class="f" for="name" id="lName"></label><input type="text" id="name">
  <label class="f" for="city">Localit&agrave;</label><input type="text" id="city" placeholder="es. Pedavena (BL)">
  <label class="f" for="sub" id="lSub"></label><input type="text" id="sub">
  <div class="m-stage"><label class="f" for="len">Lunghezza ufficiale in metri, facoltativa: sposta la partenza</label><input type="number" id="len" min="1" placeholder="es. 7785"></div>
 </section>
 <div class="act"><button class="big" id="go" onclick="build()"></button><div class="res err" id="say" role="alert" hidden></div></div>
 <section class="card">
  <div id="prog" hidden>
   <div class="bar"><div id="barf"></div></div>
   <div class="now"><span class="spin"></span><span id="phase">Avvio...</span><time id="elapsed">0:00</time></div>
   <p class="hint" id="zinfo" hidden></p>
   <div class="phases" id="phases"></div>
   <button class="stop" id="stop" onclick="stopJob()">Ferma</button>
  </div>
  <div class="res" id="res" role="status" hidden></div>
  <details><summary>Dettagli tecnici (registro)</summary><div id="log" tabindex="0"></div></details>
  <details id="acbox"><summary>Cartella di Assetto Corsa: <span id="acst">...</span></summary><div class="row"><input type="text" id="acdir" aria-label="Cartella di Assetto Corsa" placeholder="...\steamapps\common\assettocorsa"><button class="fix" id="acpick" onclick="pickAc()" hidden>Sfoglia...</button><button class="fix" onclick="saveAc()">Salva</button></div></details>
 </section>
 <footer>&copy; 2026 Andrea De Bortoli &middot; <a href="https://github.com/andreadebortoli01" target="_blank" rel="noopener">github.com/andreadebortoli01</a><br>Strade &copy; OpenStreetMap contributors &middot; quote TINITALY, INGV<br><button type="button" onclick="window.open('/manuale.html')">Manuale</button> <button type="button" onclick="$('cred').showModal()">Crediti e licenze</button></footer>
</main>
<dialog id="cred" aria-labelledby="credt"><div class="ch"><h2 id="credt">Crediti e licenze</h2><button type="button" onclick="$('cred').close()">Chiudi</button></div><div class="cb"><h3>Programma</h3><dl><div><dt>AC Stage Builder</dt><dd>&copy; 2026 Andrea De Bortoli. Tutti i diritti riservati.<br><a href="https://github.com/andreadebortoli01/ac-stage-builder" target="_blank" rel="noopener">github.com/andreadebortoli01/ac-stage-builder</a></dd></div></dl><h3>Dati delle piste</h3><dl><div><dt>OpenStreetMap</dt><dd>Strade, edifici, boschi e arredi. &copy; OpenStreetMap contributors, ODbL<br><a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">www.openstreetmap.org/copyright</a></dd></div><div><dt>TINITALY/01</dt><dd>Quote del terreno a 10 m. INGV, CC BY 4.0<br><a href="https://tinitaly.pi.ingv.it" target="_blank" rel="noopener">tinitaly.pi.ingv.it</a></dd></div><div><dt>Regione del Veneto</dt><dd>Solo in Veneto: uso degli edifici e stradine di accesso, recinzioni. L.R. n. 28/76, Formazione della Carta Tecnica Regionale, IODL 2.0<br><a href="https://idt2.regione.veneto.it" target="_blank" rel="noopener">idt2.regione.veneto.it</a></dd></div><div><dt>LiDAR DTM PAT 2014/2018</dt><dd>Solo in Trentino: quote del terreno a 1 m. Provincia autonoma di Trento - Servizio Geologico, CC BY 4.0<br><a href="https://siat.provincia.tn.it/stem/" target="_blank" rel="noopener">siat.provincia.tn.it/stem</a></dd></div><div><dt>Copernicus DEM GLO-30</dt><dd>Montagne. &copy; DLR e.V. 2010-2014 and &copy; Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved<br><a href="https://dataspace.copernicus.eu" target="_blank" rel="noopener">dataspace.copernicus.eu</a></dd></div><div><dt>Sentinel-2 cloudless</dt><dd>Foto satellitari delle piste e della mappa. EOX IT Services GmbH, contiene dati Copernicus Sentinel modificati, CC BY-NC-SA 4.0: solo uso non commerciale<br><a href="https://s2maps.eu" target="_blank" rel="noopener">s2maps.eu</a></dd></div><div><dt>Canopy Height Maps v2</dt><dd>Altezza degli alberi. Meta e World Resources Institute, CC BY 4.0<br><a href="https://registry.opendata.aws/dataforgood-fb-forestsv2/" target="_blank" rel="noopener">registry.opendata.aws/dataforgood-fb-forestsv2</a></dd></div><div><dt>ambientCG</dt><dd>Asfalto, erba, terra, ghiaia e roccia, CC0<br><a href="https://ambientcg.com" target="_blank" rel="noopener">ambientcg.com</a></dd></div></dl><h3>Mappa e ricerca</h3><dl><div><dt>Leaflet</dt><dd>Mappa interattiva, BSD 2-Clause<br><a href="https://leafletjs.com" target="_blank" rel="noopener">leafletjs.com</a></dd></div><div><dt>OpenTopoMap</dt><dd>Vista topografica, CC-BY-SA; dati OpenStreetMap e SRTM<br><a href="https://opentopomap.org" target="_blank" rel="noopener">opentopomap.org</a></dd></div><div><dt>Nominatim</dt><dd>Ricerca delle localit&agrave;, dati OpenStreetMap (ODbL)<br><a href="https://nominatim.org" target="_blank" rel="noopener">nominatim.org</a></dd></div><div><dt>Overpass API</dt><dd>Scarica i dati OpenStreetMap delle piste (ODbL)<br><a href="https://overpass-api.de" target="_blank" rel="noopener">overpass-api.de</a></dd></div><div><dt>OSRM</dt><dd>Calcolo del percorso, dati OpenStreetMap (ODbL)<br><a href="https://project-osrm.org" target="_blank" rel="noopener">project-osrm.org</a></dd></div><div><dt>Open Topo Data</dt><dd>Quote dell&#39;anteprima, dal modello EU-DEM: &copy; European Union, Copernicus Land Monitoring Service, European Environment Agency (EEA)<br><a href="https://www.opentopodata.org" target="_blank" rel="noopener">www.opentopodata.org</a></dd></div></dl><h3>Il gioco e la sua comunit&agrave;</h3><dl><div><dt>Assetto Corsa</dt><dd>Grazie a Kunos Simulazioni per il gioco e per averlo aperto alle mod</dd></div><div><dt>Custom Shaders Patch e Content Manager</dt><dd>Grazie a Ilja Jusupov (x4fab). Sono progetti separati, non inclusi qui: le piste portano solo una configurazione per CSP<br><a href="https://acstuff.club/patch/" target="_blank" rel="noopener">acstuff.club/patch</a></dd></div></dl><h3>Software e carattere</h3><dl><div><dt>Python e librerie</dt><dd>NumPy, SciPy, Matplotlib, tifffile, imagecodecs, pywebview (BSD o simili); Pillow, pyproj, ModernGL, glcontext, pythonnet, Bottle (MIT o simili); Requests (Apache 2.0)</dd></div><div><dt>Archivo</dt><dd>Carattere. The Archivo Project Authors, SIL Open Font License 1.1<br><a href="https://github.com/Omnibus-Type/Archivo" target="_blank" rel="noopener">github.com/Omnibus-Type/Archivo</a></dd></div><div><dt>OpenLaps</dt><dd>Formato della linea AI e idee per la configurazione CSP, MIT<br><a href="https://github.com/theopenlaps/openlaps" target="_blank" rel="noopener">github.com/theopenlaps/openlaps</a></dd></div><div><dt>AssettoMapper</dt><dd>Note sul comportamento di AC e CSP<br><a href="https://github.com/draulpozas/assettomapper" target="_blank" rel="noopener">github.com/draulpozas/assettomapper</a></dd></div></dl><p>Le piste contengono foto satellitari CC BY-NC-SA: puoi condividerle, non venderle, con il file ATTRIBUTION.txt e la stessa licenza per quelle immagini. I testi completi delle licenze sono in THIRD_PARTY_LICENSES.txt, nella cartella del programma installato. Assetto Corsa &egrave; un marchio di Kunos Simulazioni: questo progetto &egrave; indipendente e non contiene suoi materiali.</p><p><a href="https://andreadebortoli01.github.io/ac-stage-builder/it/privacy.html" target="_blank" rel="noopener">Privacy, sicurezza e condizioni</a></p></div></dialog>
<div id="mapbox"><div id="map"></div><div id="tip" aria-live="polite"></div></div>
<script>
const EV=__EVENT__, ZONE_KM=__ZONE_KM__;      // sides offered for a zone, from the server
const $=id=>document.getElementById(id), esc=s=>String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
const num=(v,d=0)=>(+v).toLocaleString('it-IT',{minimumFractionDigits:d,maximumFractionDigits:d}), km=m=>num(m/1000,m%1000?1:0);
const api=async(url,body)=>(await fetch(url,body===undefined?{}:{method:'POST',body:JSON.stringify(body)})).json();
const map=L.map('map',{doubleClickZoom:false}).setView([45.95,11.9],10);      // a double click would put two points
const osm=L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png',{maxZoom:19,attribution:'&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap contributors</a>'}).addTo(map);
const sat=L.tileLayer('https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless-2020_3857/default/GoogleMapsCompatible/{z}/{y}/{x}.jpg',{maxZoom:19,maxNativeZoom:14,attribution:'<a href="https://s2maps.eu" target="_blank" rel="noopener">Sentinel-2 cloudless</a> by EOX IT Services GmbH (contains modified Copernicus Sentinel data 2020), CC BY-NC-SA 4.0'});
const topo=L.tileLayer('https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png',{maxZoom:17,attribution:'Map data: &copy; <a href="https://www.openstreetmap.org/copyright" target="_blank" rel="noopener">OpenStreetMap contributors</a>, SRTM | Map style: &copy; <a href="https://opentopomap.org" target="_blank" rel="noopener">OpenTopoMap</a> (CC-BY-SA)'});
L.control.layers({'Mappa':osm,'Satellite':sat,'Topografica':topo}).addTo(map);

// ---- what is being drawn: every mode keeps its own points, texts, undo steps and stage being edited
const FIELDS=['name','city','sub','len'], layer=L.layerGroup().addTo(map);
const blank=()=>({ev:[],on:false,auto:true,sel:-1,place:'',ref:null,gj:'',pts:[],tappe:[],add:'mid',line:null,size:(ZONE_KM.includes(3)?3:ZONE_KM[0])*1000,hist:[],edit:null,form:{},touched:{},described:''});
const state={stage:blank(),zone:blank(),fixed:blank()};
const TXT={stage:{t1:'Percorso',name:'Nome della prova',ph:"es. Pedavena - Croce d'Aune",sub:'Tratto',sph:"es. SP473 Via Croce d'Aune",go:'Crea la prova e installa in AC',other:'una prova nuova'},
           zone:{t1:'Zona',name:'Nome della zona',ph:'es. Maser open world',sub:'Sottotitolo',sph:'es. Strade di collina',go:'Crea la zona e installa in AC',other:'una zona nuova'},
           fixed:{t1:'Pista',name:'Nome della pista',ph:'',sub:'Sottotitolo',sph:'',go:'Ricrea la pista e installa in AC',other:'una pista nuova'}};
let mode='stage', S=state.stage, seq=0, descTimer=null, profTimer=null, job=null;      // seq: answers to older requests are ignored
FIELDS.forEach(id=>$(id).addEventListener('input',()=>{S.touched[id]=true;}));
document.querySelectorAll('input[name=mode]').forEach(r=>r.addEventListener('change',()=>setMode(r.value)));

function setMode(m){ FIELDS.forEach(id=>{S.form[id]=$(id).value;}); show(m); view(); }
function show(m){
  mode=m; S=state[m]; const t=TXT[m]; document.body.dataset.mode=m;
  document.querySelectorAll('input[name=mode]').forEach(r=>{r.checked=r.value==m;});
  FIELDS.forEach(id=>{$(id).value=S.form[id]||'';});
  $('t1').textContent=t.t1; $('lName').textContent=t.name; $('name').placeholder=t.ph; $('lSub').textContent=t.sub; $('sub').placeholder=t.sph; $('go').textContent=t.go;
  $('editing').hidden=!S.edit; $('stages').value=S.edit?S.edit.id:'';
  if(S.edit) $('editing').innerHTML=`Stai modificando <b>${esc(S.edit.name)}</b>. Se cambi il nome diventa ${t.other}.`;
  redraw();
}
const snap=()=>JSON.stringify([S.pts,S.size,S.tappe,S.ev,S.on,S.auto]);
function change(f){ S.hist.push(snap()); f(); redraw(); }
function undo(){ if(!S.hist.length) return; const was=JSON.stringify([S.pts,S.size,S.tappe]); [S.pts,S.size,S.tappe,S.ev,S.on,S.auto]=JSON.parse(S.hist.pop()); S.sel=-1; S.place=''; if(was==JSON.stringify([S.pts,S.size,S.tappe])) drawEv(); else redraw(); }
function clearAll(){ state[mode]=blank(); show(mode=='fixed'?'stage':mode); }
function say(t){ $('say').textContent=t; $('say').hidden=!t; }

const GREEN='#1f9d55', BLUE='#2f66c4', RED='#d8262b';
function marker(p,color,title,fixed,txt){ return L.marker(p,{draggable:!fixed,icon:txt?L.divIcon({className:'',html:`<div class="pn" style="background:${color}">${txt}</div>`,iconSize:[24,24],iconAnchor:[12,12]}):L.divIcon({className:'',html:`<div class="pin" style="background:${color}"></div>`,iconSize:[18,18],iconAnchor:[9,9]})}).bindTooltip(title).addTo(layer); }
// ---- stops: start, intermediate stops and finish of a stage; optional tour of a zone
const stops=()=>mode=='zone'?S.tappe:S.pts;
function stopLook(i,n){ if(mode=='zone') return [i?BLUE:GREEN,i+1,'Tappa '+(i+1)]; return i==0?[GREEN,'P','Partenza']:(i==n-1?[RED,'A','Arrivo']:[BLUE,i,'Tappa '+i]); }
function stopPins(){ const Q=stops(); Q.forEach((p,i)=>{ const [c,t,n]=stopLook(i,Q.length), m=marker(p,c,n+': trascina per spostare, clic destro per togliere',false,t);
  m.on('dragend',e=>{const q=e.target.getLatLng(); change(()=>{Q[i]=[q.lat,q.lng];});}); m.on('contextmenu',()=>change(()=>{Q.splice(i,1);})); }); }
function placeOf(p){      // where a new stop goes: on the leg of the drawn route nearest to it, or where it makes the shortest detour
  const Q=stops(), l=S.line; if(l&&l.legs.length==Q.length-1){ let b=0,d=1e18; l.geom.forEach((g,i)=>{const v=map.distance(g,p); if(v<d){d=v;b=i;}});
    if(d<400){ let at=0; for(let i=1;i<=b;i++) at+=map.distance(l.geom[i-1],l.geom[i]); let c=0; for(let k=0;k<l.legs.length;k++){ c+=l.legs[k]; if(at<=c||k==l.legs.length-1) return k+1; } } }
  let b=Q.length-1, w=1e18; for(let i=1;i<Q.length;i++){ const v=map.distance(Q[i-1],p)+map.distance(p,Q[i])-map.distance(Q[i-1],Q[i]); if(v<w){w=v;b=i;} } return b; }
function addPoint(p){
  if(S.place) return addEv(p);
  if(mode=='stage') change(()=>{ if(S.pts.length<2||S.add=='end') S.pts.push(p); else S.pts.splice(placeOf(p),0,p); });
  else if(mode=='zone'){ if(!S.pts.length||S.add!='stop'){ change(()=>{S.pts=[p];}); viewZone(); } else if(!square(S.pts[0]).contains(p)) say('Questa tappa \u00e8 fuori dalla zona: scegli un punto dentro il quadrato.'); else change(()=>{S.tappe.push(p);}); } }
function moveStop(i,d){ const Q=stops(), j=i+d; if(j<0||j>=Q.length) return; change(()=>{ [Q[i],Q[j]]=[Q[j],Q[i]]; }); }
function dropStop(i){ change(()=>{ stops().splice(i,1); }); }
function setAdd(v){ S.add=v; redraw(); const r=document.querySelector('#tp input:checked'); if(r) r.focus(); }
function drawStops(){
  const Q=stops(), n=Q.length, z=mode=='zone', box=$('tp'); box.hidden=mode=='fixed'||!S.pts.length; if(box.hidden) return; const l=S.line&&S.line.legs.length==n-1?S.line:null; let at=0;
  if(z&&S.add!='stop') S.add='centre'; if(!z&&S.add!='end') S.add='mid';
  const opt=z?[['centre','Sposta il centro'],['stop','Aggiunge una tappa']]:[['mid','Tappa intermedia'],['end','Nuovo arrivo']];
  box.innerHTML=`<h3>${z?'Tappe (facoltative)':'Tappe'}<span>${l?num(l.legs.reduce((a,b)=>a+b,0)/1000,2)+' km':''}</span></h3>`
    +(z?'<p>Un giro consigliato, segnato in pista da frecce gialle.</p>':(n<2?'':'<p>Trascina i punti sulla mappa per correggerli.</p>'))
    +(z||n>1?`<div class="seg" role="radiogroup" aria-label="Il prossimo clic sulla mappa">${opt.map(([v,t])=>`<label><input type="radio" name="add" value="${v}"${S.add==v?' checked':''} onchange="setAdd('${v}')"><span>${t}</span></label>`).join('')}</div>`:'')
    +(n?'<ol>'+Q.map((p,i)=>{ const [c,t,nm]=stopLook(i,n); if(l&&i) at+=l.legs[i-1]; const road=l&&l.names[i]; return `<li><span class="pn" style="background:${c}">${t}</span><div><b>${esc(road||nm)}</b><small>${road?nm+' \u00b7 ':''}${l?'km '+num(at/1000,2):p[0].toFixed(4)+', '+p[1].toFixed(4)}</small></div>`
      +`<button onclick="moveStop(${i},-1)" aria-label="${nm}: sposta su"${i?'':' disabled'}>\u2191</button><button onclick="moveStop(${i},1)" aria-label="${nm}: sposta gi\u00f9"${i<n-1?'':' disabled'}>\u2193</button><button onclick="dropStop(${i})" aria-label="${nm}: togli">\u00d7</button></li>`; }).join('')+'</ol>':'');
}
function square(p){ const a=S.size/2/110574, o=S.size/2/(111320*Math.cos(p[0]*Math.PI/180)); return L.latLngBounds([p[0]-a,p[1]-o],[p[0]+a,p[1]+o]); }
function redraw(){
  const my=++seq; S.line=null; S.prof=null; S.wait=false; clearTimeout(descTimer); clearTimeout(profTimer); layer.clearLayers(); say(''); $('gjinfo').hidden=true; const P=S.pts;
  S.tip={stage:['Fai clic sulla strada da cui parte la prova',"Ora fai clic sull'arrivo"][P.length],zone:P.length?(S.add=='stop'?'Fai clic sulle strade del giro, una tappa dopo l\u2019altra':''):"Fai clic dove deve partire l'auto"}[mode]||''; showTip();
  if(mode=='stage'){
    stopPins(); route(my);
  }else if(P.length){
    const box=mode=='zone'?L.rectangle(square(P[0]),{color:'#15181b',weight:3,fillColor:'#ffd21e',fillOpacity:.22,interactive:false}).addTo(layer):null;
    const m=marker(P[0],GREEN,box?"Punto di partenza dell'auto":'Centro della pista',!box);
    if(box){ m.on('drag',e=>{const q=e.target.getLatLng(); box.setBounds(square([q.lat,q.lng]));}); m.on('dragend',e=>{const q=e.target.getLatLng(); change(()=>{S.pts=[[q.lat,q.lng]];});});
      m.on('contextmenu',()=>change(()=>{S.pts=[];S.tappe=[];})); describe(my,300); stopPins(); if(S.tappe.length>1) route(my); }
  }
  drawStops(); drawEv();
  if(mode=='zone') zoneInfo();
}
function view(){      // bring what is drawn into view
  if(!S.pts.length) return; const b=mode=='zone'?square(S.pts[0]):L.latLngBounds(S.pts);
  map.fitBounds(b,{padding:[50,50],maxZoom:16}); }
function viewZone(){ const b=square(S.pts[0]), p=map.latLngToContainerPoint(b.getNorthEast()).x-map.latLngToContainerPoint(b.getSouthWest()).x; if(p<150||!map.getBounds().contains(b)) view(); }
map.on('click',e=>addPoint([e.latlng.lat,e.latlng.lng]));

// ---- race equipment: placed by hand on the road, moved, changed, taken away
const evLayer=L.layerGroup().addTo(map), KIND={chicane:['Chicane','C','#b51c21'],barrier:['Barriere','B','#8a4b00'],spectators:['Pubblico','S','#6a3fa0'],marshal:['Commissari','M','#b34700'],ambulance:['Ambulanza','+','#17734a'],parking:['Parcheggio','P','#24508f']};
const WORD={bales:'Balle di paglia',barrier:'Barriere di plastica',concrete:'New jersey di cemento',tyres:'Pile di gomme',fence:'Transenne',tape:'Nastro su paletti',both:'Ambulanza e auto di soccorso',ambulance:'Solo ambulanza',rescue:'Solo auto di soccorso'}, SIDE={left:'Sinistra',right:'Destra',both:'Tutti e due'};
const FIELD={style:'Tipo',gap:'Varco libero (m)',length:'Lunghezza (m)',count:'Persone',cars:'Auto',side:'Lato'}, optOf=(o,n)=>o[n]!==undefined?o[n]:Array.isArray(EV[o.type][n])&&typeof EV[o.type][n][0]!='string'?EV[o.type][n][2]:n=='side'?'':EV[o.type][n][0];
const spots=new Map(); let evSeq=0;
function showTip(){ const t=S.place?`Fai clic sulla strada: ${KIND[S.place][0].toLowerCase()}`:S.tip||''; $('tip').textContent=t; $('tip').hidden=!t; }
function changeEv(f){ S.hist.push(snap()); f(); drawEv(); }
function setOn(v){ changeEv(()=>{S.on=v; S.sel=-1; S.place='';}); }
function setAuto(v){ changeEv(()=>{S.auto=v; S.sel=-1; S.place='';}); }
const used=o=>S.on&&(!S.auto||o.type=='chicane');      // the others stay in the list, not on the map, until they are wanted again
function setPlace(k){ S.place=S.place==k?'':k; S.sel=-1; drawEv(); }
function addEv(p){ const k=S.place; if(mode=='zone'&&S.pts.length&&!square(S.pts[0]).contains(p)) return say('Questo punto \u00e8 fuori dalla zona.'); if(S.ev.length>=200) return say('Al massimo 200 oggetti.'); say(''); S.place=''; changeEv(()=>{ S.ev.push({type:k,at:p}); S.sel=S.ev.length-1; }); $('evform').scrollIntoView({block:'nearest'}); }
function pickEv(i){ S.sel=S.sel==i?-1:i; S.place=''; drawEv(); if(S.sel>=0) $('evform').scrollIntoView({block:'nearest'}); }
function dropEv(i){ changeEv(()=>{ S.ev.splice(i,1); S.sel=-1; }); }
function setEv(n,v,el){ const a=EV[S.ev[S.sel].type][n]; if(typeof a[0]!='string'){ v=+String(v).replace(',','.'); if(!(v>=a[0]&&v<=a[1])){ el.value=optOf(S.ev[S.sel],n); return say(`${FIELD[n]}: da ${num(a[0],a[0]%1?1:0)} a ${num(a[1])}.`); } } say(''); changeEv(()=>{ if(v==='') delete S.ev[S.sel][n]; else S.ev[S.sel][n]=v; }); }
const posOf=o=>o.at||(o.km!==undefined&&S.line?along(S.line.geom,startAt()+o.km*1000):null);
const startAt=()=>{ const l=lineLen(S.line.geom), v=+$('len').value; return v>0&&v<l?l-v:0; };
function along(l,d){ for(let i=1;i<l.length;i++){ const s=map.distance(l[i-1],l[i]); if(d<=s||i==l.length-1){ const t=Math.max(0,Math.min(1,d/(s||1))); return [l[i-1][0]+(l[i][0]-l[i-1][0])*t,l[i-1][1]+(l[i][1]-l[i-1][1])*t]; } d-=s; } return l[0]; }
function locate(l,p){ let b=[1e9,0], at=0; const c=Math.cos(p[0]*Math.PI/180)*111320; for(let i=1;i<l.length;i++){ const ax=(l[i-1][1]-p[1])*c, ay=(l[i-1][0]-p[0])*111320, dx=(l[i][1]-l[i-1][1])*c, dy=(l[i][0]-l[i-1][0])*111320, s=Math.hypot(dx,dy), t=Math.max(0,Math.min(1,-(ax*dx+ay*dy)/(s*s||1))), d=Math.hypot(ax+t*dx,ay+t*dy); if(d<b[0]) b=[d,at+t*s]; at+=s; } return b; }      // distance from a line and metre along it
async function spotOf(o,p){      // the road under a chicane: from the map data of the track when it was already built, else from the drawn route
  const L_=optOf(o,'length'), key=[S.edit&&S.edit.id,p,L_].join(); if(!spots.has(key)){ let r={}; if(S.edit) try{ r=await api('/api/spot?id='+encodeURIComponent(S.edit.id)+'&p='+p.join(',')+'&l='+L_); }catch(e){} spots.set(key,r); }
  const r=spots.get(key); let l=r.line; const g=S.line&&mode=='stage'?S.line.geom:null, w=[]; if(!l&&g) l=g; if(!l) return {w:mode=='zone'?[]:null};
  const [d,s]=locate(l,p), tot=lineLen(l); if(d>25) return {w:['Non sei su una strada: sposta il punto sulla carreggiata.']}; const a=Math.max(0,s-L_/2), b=Math.min(tot,s+L_/2), q=[]; for(let x=a;x<=b+.1;x+=(b-a)/24||1) q.push(along(l,x));
  let k=0; for(let x=a-4;x<=b+4;x+=4){ const A=along(l,Math.max(0,x-9)), B=along(l,x), C=along(l,Math.min(tot,x+9)), t=(u,v)=>Math.atan2(v[0]-u[0],(v[1]-u[1])*Math.cos(u[0]*Math.PI/180)); let h=Math.abs(t(B,C)-t(A,B)); if(h>Math.PI) h=2*Math.PI-h; k=Math.max(k,h/9); }
  if(k>1/25) w.push('Curva troppo stretta: scegli un tratto pi\u00f9 dritto.');
  if(r.junction||!r.line&&S.line.cross.some(x=>{ const [e,m]=locate(l,x); return e<8&&m>a-6&&m<b+6; })) w.push('C\u2019\u00e8 un incrocio: una chicane non pu\u00f2 chiudere una strada laterale.');
  if(r.bridge) w.push('Sei su un ponte: spostala prima o dopo.');
  if(g){ const [e,m]=locate(g,p), t=lineLen(g); if(e<25){ if(m-L_/2<startAt()+100) w.push('A meno di 100 m dalla partenza.'); if(m+L_/2>t-100) w.push('A meno di 100 m dall\u2019arrivo.'); } }
  if(mode=='zone'&&S.pts.length&&map.distance(S.pts[0],p)<100) w.push('A meno di 100 m dal punto di partenza.');
  return {q,w,free:!r.line}; }
function drawEv(){
  const my=++evSeq; evLayer.clearLayers(); showTip(); if(mode=='fixed') return; $('evbox').hidden=!S.on; document.querySelectorAll('input[name=evon]').forEach(r=>{r.checked=(r.value=='1')==S.on;}); document.querySelectorAll('input[name=evmode]').forEach(r=>{r.checked=(r.value=='1')==S.auto;}); if(!S.on) return;
  $('evhint').textContent=S.auto?'Il programma mette commissari, pubblico, barriere, ambulanza e parcheggio. Le chicane le metti solo tu: qui puoi aggiungerle.':'Scegli un oggetto, poi fai clic sulla strada.';
  $('evkinds').innerHTML=Object.entries(KIND).filter(([k])=>used({type:k})).map(([k,v])=>`<button type="button" aria-pressed="${S.place==k}" onclick="setPlace('${k}')">${v[0]}</button>`).join('');
  S.ev.forEach((o,i)=>{ const p=used(o)&&posOf(o), K=KIND[o.type]; if(!p) return; const m=L.marker(p,{draggable:true,zIndexOffset:i==S.sel?900:300,icon:L.divIcon({className:'',html:`<div class="pn" style="border-radius:5px;background:${K[2]};${i==S.sel?'outline:3px solid #15181b':''}">${K[1]}</div>`,iconSize:[24,24],iconAnchor:[12,12]})}).addTo(evLayer);
    if(o.type!='chicane') m.bindTooltip(evName(o)+': trascina per spostare, clic per modificare'); m.on('click',()=>pickEv(i)); m.on('contextmenu',()=>dropEv(i)); m.on('dragend',e=>{ const q=e.target.getLatLng(); changeEv(()=>{ o.at=[q.lat,q.lng]; delete o.km; S.sel=i; }); });
    if(o.type=='chicane') spotOf(o,p).then(r=>{ if(my!==evSeq) return; const bad=r.w&&r.w.length; if(r.q){ L.polyline(r.q,{color:'#15181b',weight:11,interactive:false}).addTo(evLayer); L.polyline(r.q,{color:bad?'#d8262b':'#ff8a1f',weight:7,interactive:false}).addTo(evLayer);
        const n=optOf(o,'count'); for(let k=0;k<n;k++) L.circleMarker(r.q[Math.round(k*(r.q.length-1)/(n-1))],{radius:4,color:'#15181b',weight:2,fillColor:'#fff',fillOpacity:1,interactive:false}).addTo(evLayer); }
      m.bindTooltip(`Chicane: ${num(optOf(o,'length'))} m, varco ${num(optOf(o,'gap'),1)} m${bad?' \u26a0':''}`,{permanent:true,direction:'top',offset:[0,-13],className:'ev'}); if(i==S.sel) evWarn(r); }); });
  const o=S.ev[S.sel], f=$('evform'); f.hidden=!o;
  if(o) f.innerHTML=`<h3>${KIND[o.type][0]}</h3><div class="g">`+Object.entries(EV[o.type]).map(([n,a])=>{ const v=optOf(o,n), id='ev_'+n, t=n=='count'&&o.type=='chicane'?'Ostacoli':n=='side'&&o.type=='chicane'?'Primo ostacolo a':n=='side'&&o.type=='marshal'?'Lato preferito':FIELD[n];
      return `<div><label class="f" for="${id}">${t}</label>`+(typeof a[0]=='string'?`<select id="${id}" onchange="setEv('${n}',this.value,this)">${n=='side'?`<option value="">Dove hai fatto clic</option>`:''}${a.map(x=>`<option value="${x}"${x===v?' selected':''}>${n=='side'?SIDE[x]:WORD[x]}</option>`).join('')}</select>`:`<input type="number" id="${id}" min="${a[0]}" max="${a[1]}" step="${n=='gap'?.1:1}" value="${v}" onchange="setEv('${n}',this.value,this)">`)+'</div>'; }).join('')
    +`</div><div class="warn" id="evwarn" role="status" hidden></div><div class="row"><button type="button" onclick="dropEv(${S.sel})">Togli</button><button type="button" onclick="pickEv(${S.sel})">Fatto</button></div>`;
  $('evlist').innerHTML=S.ev.map((e,i)=>!used(e)?'':`<li><button type="button" aria-current="${i==S.sel}" onclick="pickEv(${i})"><span class="pn" style="border-radius:5px;background:${KIND[e.type][2]}">${KIND[e.type][1]}</span>${evName(e)}</button></li>`).join('');
}
function evName(o){ const t=[KIND[o.type][0]]; if(o.type=='chicane'||o.type=='barrier') t.push(WORD[optOf(o,'style')].toLowerCase()); if(EV[o.type].length) t.push(num(optOf(o,'length'))+' m'); if(o.type=='spectators') t.push(optOf(o,'count')+' persone'); if(o.type=='parking') t.push(optOf(o,'cars')+' auto'); return t.join(', '); }
function evWarn(r){ const u=$('evwarn'); if(!u) return; const w=r.w||[]; u.hidden=!w.length&&!(r.free&&r.q); u.innerHTML=w.length?`<b>Cos\u00ec non va bene:</b><ul>${w.map(x=>`<li>${x}</li>`).join('')}</ul>Se la lasci qui, il programma la sposta al primo posto libero entro 80 m, oppure non la mette.`:r.free?'I ponti si controllano solo quando la pista \u00e8 gi\u00e0 stata creata una volta.':''; }

// ---- zone: side, area
function zoneInfo(){
  const L_=ZONE_KM.map(k=>Math.round(k*1000)); if(!L_.includes(S.size)) L_.push(S.size);      // a zone made by hand may have another side
  $('sizes').innerHTML=L_.sort((a,b)=>a-b).map(m=>`<label><input type="radio" name="size" value="${m}"${m==S.size?' checked':''}><span>${km(m)} km</span></label>`).join('');
  $('zSide').textContent=km(S.size)+' km'; $('zArea').textContent=num(S.size*S.size/1e6,S.size%1000?1:0)+'\u00a0km\u00b2';
  $('zEst').textContent=S.size>=4000?'Da 4 km in su servono almeno 4 GB di memoria libera.':'';
}
$('sizes').addEventListener('change',e=>{ const v=+e.target.value; change(()=>{S.size=v;}); if(S.pts.length) viewZone(); document.querySelector('#sizes input:checked').focus(); });

// ---- stage: route and profile
function setStats(l,g,m){ $('stS').hidden=S.pts.length<2; $('sLen').textContent=l; $('sGain').textContent=g; $('sMax').textContent=m; }
async function route(my){
  $('prof').hidden=true; const P=stops(), z=mode=='zone'; if(P.length<2){ setStats('\u2013','\u2013','\u2013'); return; }
  setStats('...','...','...'); const st=S; st.wait=true;
  try{
    const r=await api('/api/route?c='+encodeURIComponent(P.map(p=>p[1].toFixed(6)+','+p[0].toFixed(6)).join(';'))); if(my!==seq) return;
    const g=r.routes[0], geom=g.geometry.coordinates.map(x=>[x[1],x[0]]);
    L.polyline(geom,{color:'#15181b',weight:9,interactive:false}).addTo(layer); L.polyline(geom,{color:'#ffd21e',weight:5,interactive:false}).addTo(layer); S.line={geom,legs:g.legs.map(l=>l.distance),names:r.waypoints.map(w=>w.name),cross:g.legs.flatMap(l=>(l.steps||[]).flatMap(t=>t.intersections.filter(x=>x.bearings.length>2).map(x=>[x.location[1],x.location[0]])))}; drawStops(); drawEv(); if(S.ref&&S.ref.length>1) compare(geom); if(z) return; setStats(num(g.distance/1000,2)+' km','...','...');
    describe(my,1200,geom[Math.floor(geom.length/2)]); profTimer=setTimeout(()=>profile(my,geom),900);
  }catch(e){ if(my===seq){ setStats('\u2013','\u2013','\u2013'); say('Percorso non trovato: sposta i punti su una strada, o riprova tra poco.'); } }
  finally{ if(my===seq) st.wait=false; }
}
async function profile(my,geom){
  // ~120 samples along the route
  const cum=[0]; for(let i=1;i<geom.length;i++) cum.push(cum[i-1]+map.distance(geom[i-1],geom[i]));
  const n=120, tot=cum[cum.length-1], sm=[], len=num(tot/1000,2)+' km'; if(tot<1) return setStats(len,'\u2013','\u2013');
  for(let k=0;k<n;k++){const d=tot*k/(n-1); let i=cum.findIndex(v=>v>=d); if(i<0)i=cum.length-1; if(i<1)i=1; const t=(d-cum[i-1])/Math.max(cum[i]-cum[i-1],1e-6);
    sm.push([geom[i-1][0]+(geom[i][0]-geom[i-1][0])*t, geom[i-1][1]+(geom[i][1]-geom[i-1][1])*t]);}
  let h=null; try{ h=(await api('/api/elev',sm)).h; }catch(e){} if(my!==seq) return; S.prof=h; if(!h) return setStats(len,'\u2013','\u2013');
  const mn=Math.min(...h), mx=Math.max(...h), step=tot/(n-1);
  let gain=0,gmax=0; for(let i=1;i<n;i++){const dh=h[i]-h[i-1]; if(dh>0)gain+=dh; if(i>2){const g=Math.abs((h[i]-h[i-3])/(3*step))*100; gmax=Math.max(gmax,g);}}
  setStats(len,'+'+num(gain)+' m',num(gmax)+' %');
  $('pPath').setAttribute('d','M0,112 '+h.map((v,i)=>'L'+(i/(n-1)*340).toFixed(1)+','+(100-(v-mn)/Math.max(mx-mn,1)*76).toFixed(1)).join(' ')+' L340,112 Z');
  $('pHi').textContent=num(mx)+' m'; $('pLo').textContent=num(mn)+' m'; $('prof').hidden=false;
}
function describe(my,wait,mid){
  const key=JSON.stringify(S.pts); if(S.described==key||['name','city','sub'].every(k=>S.touched[k])) return;
  descTimer=setTimeout(async()=>{ let r; try{ r=await api('/api/describe?p='+encodeURIComponent(key)+(mid?'&m='+encodeURIComponent(JSON.stringify(mid)):'')); }catch(e){return;} if(my!==seq||r.error) return;
    S.described=key; [['name',r.name],['city',r.city],['sub',r.subtitle]].forEach(([k,v])=>{ if(!S.touched[k]&&v!==undefined) $(k).value=v; }); },wait); }
// ---- GeoJSON: a line is the route, points are the stops, an area is a zone
const far=(p,l)=>{ let b=1e9; const c=Math.cos(p[0]*Math.PI/180)*111320; for(let i=1;i<l.length;i++){ const ax=(l[i-1][1]-p[1])*c, ay=(l[i-1][0]-p[0])*111320, dx=(l[i][1]-l[i-1][1])*c, dy=(l[i][0]-l[i-1][0])*111320, t=Math.max(0,Math.min(1,-(ax*dx+ay*dy)/(dx*dx+dy*dy||1))); b=Math.min(b,Math.hypot(ax+t*dx,ay+t*dy)); } return b; };
const lineLen=l=>l.slice(1).reduce((a,p,i)=>a+map.distance(l[i],p),0);
function thin(l,tol){ if(l.length<3) return l; let b=0,k=0; for(let i=1;i<l.length-1;i++){ const d=far(l[i],[l[0],l[l.length-1]]); if(d>b){b=d;k=i;} } return b<=tol?[l[0],l[l.length-1]]:[...thin(l.slice(0,k+1),tol).slice(0,-1),...thin(l.slice(k),tol)]; }
function geoParts(j){      // every geometry of the file as lists of [lat, lon]
  const o={lines:[],points:[],areas:[]}, bad=()=>{throw Error('Il file non \u00e8 un GeoJSON con coordinate in gradi (WGS84).');};
  const pt=c=>{ if(!Array.isArray(c)||!Number.isFinite(c[0])||!Number.isFinite(c[1])||Math.abs(c[0])>180||Math.abs(c[1])>90) bad(); return [c[1],c[0]]; };
  const go=g=>{ if(!g) return; const c=g.coordinates; switch(g.type){ case 'FeatureCollection': (g.features||bad()).forEach(go); break; case 'Feature': go(g.geometry); break; case 'GeometryCollection': (g.geometries||[]).forEach(go); break;
    case 'Point': o.points.push(pt(c)); break; case 'MultiPoint': c.forEach(q=>o.points.push(pt(q))); break; case 'LineString': o.lines.push(c.map(pt)); break; case 'MultiLineString': c.forEach(l=>o.lines.push(l.map(pt))); break;
    case 'Polygon': o.areas.push(c[0].map(pt)); break; case 'MultiPolygon': c.forEach(a=>o.areas.push(a[0].map(pt))); break; default: bad(); } };
  go(j); o.lines=o.lines.filter(l=>l.length>1); return o; }
function chain(L_){      // pieces that touch become one line; the longest one is the route
  L_=L_.map(l=>l.slice()); let go=true; while(go){ go=false; out: for(let i=0;i<L_.length;i++) for(let j=0;j<L_.length;j++){ if(i==j) continue; const a=L_[i], e=a[a.length-1], b=L_[j];
    const q=map.distance(e,b[0])<15?b:map.distance(e,b[b.length-1])<15?b.slice().reverse():null; if(q){ L_[i]=a.concat(q.slice(1)); L_.splice(j,1); go=true; break out; }
    if(i<j&&map.distance(a[0],b[0])<15){ L_[i]=a.slice().reverse().concat(b.slice(1)); L_.splice(j,1); go=true; break out; } } } return L_.sort((a,b)=>lineLen(b)-lineLen(a)); }
async function importGeo(inp){
  const f=inp.files[0]; inp.value=''; if(!f) return; say('');
  try{
    if(f.size>20e6) throw Error('Il file \u00e8 troppo grande (massimo 20 MB).'); let j; try{ j=JSON.parse(await f.text()); }catch(e){ throw Error('Il file non \u00e8 un GeoJSON valido.'); }
    const o=geoParts(j), all=[...o.lines.flat(),...o.areas.flat(),...o.points]; if(!all.length) throw Error('Nel file non ci sono linee, punti o aree.');
    if(!all.every(p=>p[0]>35&&p[0]<48&&p[1]>6&&p[1]<19)) throw Error('Il file \u00e8 fuori dall\u2019Italia, o ha latitudine e longitudine scambiate.');
    const L_=chain(o.lines), line=L_[0], note=L_.length>1?` Il file ha ${L_.length} linee separate: ho usato la pi\u00f9 lunga.`:'';
    if(!line&&o.points.length<2||o.areas.length&&!line||mode=='zone'){      // a zone: the square that holds everything
      const q=o.areas.flat().length?o.areas.flat():line||o.points, b=L.latLngBounds(q), c=b.getCenter(), one=o.points.length==1&&o.points[0], p=one||[c.lat,c.lng], need=Math.max(map.distance([b.getSouth(),c.lng],[b.getNorth(),c.lng]),map.distance([c.lat,b.getWest()],[c.lat,b.getEast()])), Z=ZONE_KM.map(k=>k*1000).sort((x,y)=>x-y);
      if(mode!='zone'){ document.querySelector('input[name=mode][value=zone]').checked=true; setMode('zone'); }
      const size=q.length<2?S.size:Z.find(z=>z>=need)||Z[Z.length-1]; S.ref=line||null; change(()=>{ S.size=size; S.pts=[p]; S.tappe=line?route_points(line).filter(t=>square(p).contains(t)):[]; }); view(); gjsay(`Zona importata da ${f.name}: lato ${km(size)} km.`+(need>size?` L'area del file \u00e8 pi\u00f9 grande (${km(Math.round(need/100)*100)} km): resta fuori una parte.`:'')); return; }
    if(mode!='stage'){ document.querySelector('input[name=mode][value=stage]').checked=true; setMode('stage'); }
    const P=line?route_points(line):o.points; if(P.length>90) throw Error('Troppi punti nel file (massimo 90).'); S.ref=line||null; S.edit||(S.touched={}); S.gj=line?`Percorso importato da ${f.name}: ${num(lineLen(line)/1000,2)} km.${note}`:`${P.length} punti importati da ${f.name}, nell'ordine del file.`; change(()=>{S.pts=P;}); view(); gjsay(S.gj);
  }catch(e){ say(e.message); } }
function route_points(line){ const len=lineLen(line); let t=Math.max(25,len/200), P=thin(line,t); while(P.length>25){ t*=1.4; P=thin(line,t); } return P; }
function gjsay(t){ $('gjinfo').textContent=t; $('gjinfo').hidden=false; }
function compare(geom){ L.polyline(S.ref,{color:'#2f66c4',weight:3,dashArray:'6 6',interactive:false}).addTo(layer); let w=0; const n=Math.max(1,Math.floor(S.ref.length/200)); for(let i=0;i<S.ref.length;i+=n) w=Math.max(w,far(S.ref[i],geom));
  gjsay((S.gj||'')+(w>60?` Attenzione: in un punto la strada trovata si allontana ${num(w)} m dalla linea del file (tratteggiata). Trascina i punti per correggerla.`:' La strada trovata segue la linea del file.')); }
function hits(R,add){      // more than one place with that name: the user picks
  const u=$('found'), go=q=>{ u.hidden=true; const p=[+q.lat,+q.lon]; if(add===true&&mode!='fixed'){ addPoint(p); if(mode=='stage') view(); } else map.setView(p,q.junction?18:q.class=='highway'?17:14); };
  u.hidden=true; if(R.length==1) return go(R[0]); u.innerHTML=''; R.forEach(q=>{ const li=document.createElement('li'), b=document.createElement('button'); b.type='button'; b.textContent=q.display_name.split(', ').filter(x=>!/^(Italia|\d{5})$/.test(x)).slice(0,4).join(', '); b.onclick=()=>go(q); li.append(b); u.append(li); }); u.hidden=false; }
async function search(add){ const q=$('q').value.trim(); if(!q) return; say('');
  try{ const r=await api('/api/search?q='+encodeURIComponent(q)); $('found').hidden=true; if(r.error) say(r.error); else if(r.length) hits(r,add); else say('Localit\u00e0 non trovata: '+q); }catch(e){ say('La ricerca non risponde: riprova tra poco.'); } }

// ---- build
const DATA=3, PH=[      // name, share of the bar, line of the log that ends it (the first three are downloaded side by side)
  ['Strade, case e boschi (OpenStreetMap)',14,/^osm: (cached|.*going on)/m],['Quote del terreno (DTM 10 m)',6,/^tinitaly/m],['Rilievo all\'orizzonte',8,/^far(:| dem)/m],['Immagini satellitari',8,/^(data ready|@@FASE costruzione)/m],
  ['Tracciato',8,/^(route total|zone: )/m],['Terreno',14,/^terrain (points|\d+ tris)/m],['Case',8,/^buildings \d/m],['Alberi e vigneti',8,/^vine rows/m],['Strade, arredi e salvataggio',12,/^track built/m],
  ['Controllo qualit\u00e0',8,/^@@FASE copertina/m],['Copertina',3,/^@@FASE installazione/m],['Installazione in AC',3,/^installed ->/m]];
const ZLINE=/zone: ([\d.]+) x ([\d.]+) m, ([\d.]+) km of roads, main road ([\d.]+) km/;
function zoneText(line){ const m=(line||'').match(ZLINE); return m?`Zona di ${km(m[1])} \u00d7 ${km(m[2])}\u00a0km: ${num(m[3],1)}\u00a0km di strade, strada principale ${num(m[4],1)}\u00a0km`:''; }
function progress(log,zone){
  const o=[...log.matchAll(/OSM (\d+)\/(\d+)/g)].pop(), part=o?o[1]/o[2]:0; let later=false, p=0; const done=[];
  for(let i=PH.length-1;i>=0;i--){ done[i]=later||PH[i][2].test(log)||(i==0&&part==1); if(i>=DATA&&done[i]) later=true; }
  PH.forEach((x,i)=>{ if(done[i]) p+=x[1]; }); if(!done[0]) p+=PH[0][1]*part;
  const cur=done.indexOf(false), name=i=>i==4&&zone?'Scelta delle strade della zona':PH[i][0];
  $('phases').innerHTML=PH.map((x,i)=>`<div class="ph ${done[i]?'ok':(i==cur||i<DATA?'on':'')}"><i></i>${name(i)}</div>`).join('');
  $('barf').style.width=Math.max(p,2)+'%'; $('phase').textContent=cur>=0?name(cur):'Fatto';
}
function request(){      // what the page has set, for the program and for a code to share
  const v=id=>$(id).value.trim(), b={type:mode=='fixed'?S.edit.type:(mode=='zone'?'zone':''),name:v('name'),city:v('city'),subtitle:v('sub'),points:S.pts};
  if(mode!='fixed'){ b.event=S.ev; b.event_on=S.on; b.event_auto=S.auto; } if(mode=='zone'){ b.size_m=S.size; b.tappe=S.tappe; } if(mode=='stage') b.length=+$('len').value||null; return b; }
async function build(){
  const v=id=>$(id).value.trim(); say('');
  if(mode=='stage'&&S.pts.length<2) return say('Metti sulla mappa almeno la partenza e l\'arrivo.');
  if(mode=='zone'&&!S.pts.length) return say('Fai clic sulla mappa per scegliere il centro della zona.');
  if(!v('name')){ $('name').focus(); return say('Manca il nome.'); }
  if(mode=='zone'&&S.tappe.length==1) return say('Per il giro servono almeno due tappe: aggiungine un\'altra o togli quella che c\'\u00e8.');
  const body=request(); body.edit_id=S.edit?S.edit.id:null;
  $('go').disabled=true; let r; try{ r=await api('/api/build',body); }catch(e){ r={error:'Il programma non risponde: controlla che la sua finestra sia aperta.'}; }
  if(r.error){ $('go').disabled=false; return say(r.error); }
  attach(r.id,r.name); $('prog').scrollIntoView({block:'nearest',behavior:'smooth'});
}
function attach(id,name){
  job=id; $('go').disabled=true; $('stop').disabled=false; $('prog').hidden=false; $('res').hidden=true; $('zinfo').hidden=true; progress('',false);
  const t0=1000*id.match(/_(\d+)$/)[1], tick=()=>{const s=Math.max(0,Math.round((Date.now()-t0)/1000)); $('elapsed').textContent=Math.floor(s/60)+':'+String(s%60).padStart(2,'0');}, timer=setInterval(tick,1000); tick();
  let miss=0; (async function poll(){
    let s; try{ s=await api('/api/log?id='+encodeURIComponent(id)); }catch(e){ if(++miss==3) say('Il programma non risponde: controlla che la sua finestra sia aperta.'); return setTimeout(poll,3000); }
    if(miss>=3) say(''); miss=0;
    const lg=$('log'), end=lg.scrollHeight-lg.scrollTop-lg.clientHeight<40, zone=s.type=='zone', z=zoneText(s.zone);
    lg.textContent=s.log; if(end) lg.scrollTop=lg.scrollHeight; progress(s.log,zone); $('zinfo').textContent=z; $('zinfo').hidden=!z;
    if(s.running) return setTimeout(poll,1500);
    clearInterval(timer); $('go').disabled=false; $('prog').hidden=true; result(s,id.replace(/_\d+$/,''),name,zone,z); loadList();
  })();
}
function reason(log){      // the last line of the script that failed, not the traceback make_stage adds after it
  const k=log.lastIndexOf('Traceback (most recent call last):'); if(k>0&&log.indexOf('CalledProcessError',k)>0) log=log.slice(0,k);
  return (log.split('\n').filter(l=>l.trim()&&!l.startsWith('@@')).pop()||'').slice(0,300); }
function result(s,sid,name,zone,z){
  const res=$('res'); res.hidden=false; res.className='res '+(s.ok&&!s.stopped?'ok':'err');
  if(s.stopped){ res.textContent='Creazione fermata.'; return; }
  if(!s.ok){ res.innerHTML=`<b>Creazione non riuscita.</b><p>${esc(reason(s.log))}</p><p>Il registro completo \u00e8 in \u00abDettagli tecnici\u00bb.</p>`; return; }
  const n=(v,one,many)=>v==1?'1 '+one:v+' '+many;
  const road=(k,label)=>{ const m=s.log.match(new RegExp('^'+k+'.*?(\\d+) interruptions.*?(\\d+) steps','m')); if(!m) return ''; const a=+m[1], b=+m[2]; return `<p>${label}: ${a+b?n(a,'interruzione','interruzioni')+', '+n(b,'scalino','scalini'):'nessuna interruzione, nessuno scalino'}</p>`; };
  const e=s.log.match(/: ([\d.]+) km, elevation (-?\d+) -> (-?\d+) m.*max grade ([\d.]+)%/), w=(s.log.match(/^WARNING/gm)||[]).length;
  res.innerHTML=`<img src="/api/cover?id=${sid}&t=${Date.now()}" alt="Copertina" onerror="this.remove()"><b>${esc(name)}</b> \u00e8 installata: in Content Manager cerca \u00ab${esc(name)}\u00bb.`+(z?`<p>${z}</p>`:'')
    +(e?`<p>${zone?'Lungo la strada principale: ':`Lunghezza ${num(e[1],2)}\u00a0km, `}quota da ${e[2]} a ${e[3]}\u00a0m, pendenza massima ${num(e[4],1)}%</p>`:'')
    +road('course',zone?'Strada principale':'Strada della prova')+road('side roads, middle',zone?'Tutte le altre strade':'Strade laterali')+(w?`<p>${n(w,'punto','punti')} da controllare (vedi registro)</p>`:'');
}
async function stopJob(){ if(!job||!confirm('Fermare la creazione?')) return; $('stop').disabled=true; await api('/api/stop?id='+encodeURIComponent(job)); }

// ---- existing stages, settings
async function loadList(){ const r=await api('/api/stages'), g=[['Prove speciali',x=>!x.type],['Zone open world',x=>x.type=='zone'],['Altre piste',x=>x.type&&x.type!='zone']];
  $('stages').innerHTML='<option value="">&mdash; nuova &mdash;</option>'+g.map(([t,f])=>{ const l=r.filter(f); return l.length?`<optgroup label="${t}">`+l.map(x=>`<option value="${esc(x.id)}">${esc(x.name)}${x.type=='zone'&&x.size_m?' ('+km(x.size_m)+' km)':(x.type=='ice'?' (ghiaccio)':'')}</option>`).join('')+'</optgroup>':''; }).join('');
  $('stages').value=S.edit?S.edit.id:''; }
const PAGE_KEYS=['id','type','name','banner','subtitle','description','city','country','year','tags','waypoints','start','finish','margin_m','length','center','size_m','tappe','event','event_on','event_auto'];      // anything else in a stage file was written by hand
async function loadStage(id){ if(!id) return clearAll(); const c=await api('/api/stage?id='+encodeURIComponent(id)); if(!c.id) return say('Non riesco ad aprire questa pista.');
  const m=c.type=='zone'?'zone':(c.type?'fixed':'stage'), n=state[m]=blank();
  n.pts=m=='stage'?[...c.waypoints,c.finish]:[c.center||c.waypoints[0]]; n.tappe=c.tappe||[]; n.ev=(c.event||[]).filter(e=>e&&KIND[e.type]&&(e.at||e.km!==undefined)); n.on=c.event_on===undefined?!!(n.ev.length||c.event_auto):!!c.event_on; n.auto=c.event_auto===undefined?!n.ev.length:!!c.event_auto; if(c.size_m) n.size=c.size_m; n.edit={id:c.id,name:c.name,type:c.type||''};
  n.form={name:c.name,city:c.city||'',sub:c.subtitle||'',len:c.start?'':(c.length||'')}; n.touched={name:true,city:true,sub:true}; n.extra=Object.keys(c).some(k=>!PAGE_KEYS.includes(k)); setMode(m); }
async function loadAc(){ const r=await api('/api/config'), ok=!!r.ac_root; $('acdir').value=r.ac_root||''; $('acst').textContent=ok?'trovata':'non trovata, scrivi qui il percorso'; $('acst').style.color=ok?'#0d5a2d':'#b51c21'; if(!ok) $('acbox').open=true; }
async function pickAc(){ const p=await window.pywebview.api.pick_folder($('acdir').value); if(p){ $('acdir').value=p; saveAc(); } }
const ownWindow=()=>{ $('acpick').hidden=false; }; if(window.pywebview&&window.pywebview.api) ownWindow(); else addEventListener('pywebviewready',ownWindow);      // only in the program's own window
async function saveAc(){ const r=await api('/api/config',{ac_root:$('acdir').value}); if(r.error){ $('acst').textContent=r.error; $('acst').style.color='#b51c21'; } else loadAc(); }
function fromLink(){      // links: #zona=lat,lon,km  or  #prova=lat,lon;lat,lon;...
  const m=decodeURIComponent(location.hash).match(/^#(zona|prova)=(.+)$/); if(!m) return; const P=m[2].split(';').map(q=>q.split(',').map(Number)); if(!P.every(p=>p.length>1&&p.every(isFinite))) return;
  const k=m[1]=='zona'?'zone':'stage', n=state[k]=blank(); n.pts=k=='zone'?[P[0].slice(0,2)]:P.map(p=>p.slice(0,2)); if(k=='zone'&&ZONE_KM.includes(P[0][2])) n.size=P[0][2]*1000; setMode(k); }
</script>__PARTS__<script>
show('stage'); fromLink(); window.addEventListener('hashchange',fromLink); loadAc(); loadList();
(async()=>{ const r=await api('/api/jobs'); if(r.length) attach(r[0].id,r[0].name); })();
</script></body></html>'''.replace('__PARTS__', share.PAGE + scene3d.PAGE)

def slug(s):
    s = s.lower()
    for a, b in (('à', 'a'), ('è', 'e'), ('é', 'e'), ('ì', 'i'), ('ò', 'o'), ('ù', 'u'), ("'", '')):
        s = s.replace(a, b)
    return re.sub(r'[^a-z0-9]+', '_', s).strip('_')[:40] or 'stage'


def stage_path(sid):
    return os.path.join(STAGES, re.sub(r'[^\w\-]', '', str(sid)) + '.json')


def read_stage(sid):
    """stage file as a dict; None = not there, or not a stage (e.g. the pads of a stage)"""
    try:
        with open(stage_path(sid), encoding='utf8') as f: c = json.load(f)
        return c if 'id' in c and 'name' in c else None
    except (OSError, ValueError, TypeError):
        return None


def auto_text(name, sub, size_m=None):
    """description written by the page (one written by hand is never touched)"""
    what = 'Tracciato da OpenStreetMap' if size_m is None else 'Zona libera di %g x %g km, strade da OpenStreetMap' % (size_m / 1000, size_m / 1000)
    return '%s%s. %s, quote DTM TINITALY 10 m.' % (name, ' - ' + sub if sub else '', what)


def check_request(d, old):
    """what is missing in a build request, in Italian; '' = fine"""
    pt = lambda p: isinstance(p, list) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p) and abs(p[0]) <= 90 and abs(p[1]) <= 180
    kind, pts = d.get('type') or '', d.get('points') or []
    if not str(d.get('name') or '').strip(): return 'Manca il nome.'
    if kind not in ('', 'zone'): return '' if old else 'Questo tipo di pista non si crea da qui.'
    if not all(pt(p) for p in pts): return 'Punti non validi.'
    ev = d.get('event') or []
    if not isinstance(ev, list) or len(ev) > 200: return 'Allestimento gara: al massimo 200 oggetti.'
    if not all(isinstance(d.get(k, False), bool) for k in ('event_on', 'event_auto')): return 'Allestimento gara: scelta non valida.'
    for k, o in enumerate(ev, 1):
        try: race.check_item(o)
        except ValueError as e: return 'Allestimento gara, oggetto %d: %s.' % (k, e)
    if kind == 'zone':
        if len(pts) != 1: return 'Manca il centro della zona.'
        if d.get('size_m') not in [round(k * 1000) for k in ZONE_KM] + [(old or {}).get('size_m') or 0]: return 'Lato della zona non valido.'
        tp, (la, lo), h = d.get('tappe') or [], pts[0], d['size_m'] / 2 - 40
        if not all(pt(p) for p in tp) or len(tp) == 1: return 'Per il giro servono almeno due tappe.'
        for k, p in enumerate(tp, 1):
            if abs(p[0] - la) * 110574 > h or abs(p[1] - lo) * 111320 * math.cos(math.radians(la)) > h: return 'La tappa %d \u00e8 fuori dalla zona o troppo vicina al bordo: spostala verso il centro.' % k
    elif len(pts) < 2: return 'Servono almeno partenza e arrivo.'
    return ''


def make_cfg(d, sid, old):
    """stage file from what the page sends; old = the file being edited: every key that the page does not set stays as it is"""
    name, sub, city = d['name'].strip(), (d.get('subtitle') or '').strip(), (d.get('city') or '').strip()
    kind, pts, size = d.get('type') or '', d.get('points') or [], d.get('size_m') if d.get('type') == 'zone' else None
    if old:
        cfg = dict(old, id=sid, name=name, subtitle=sub or city, city=city)
        if old.get('banner') in (None, old['name'].upper()): cfg['banner'] = name.upper()
        if old.get('description') in [None] + [auto_text(old['name'], s, old.get('size_m')) for s in (old.get('subtitle'), '')]: cfg['description'] = auto_text(name, sub, size)
    else:
        cfg = {'id': sid, 'name': name, 'banner': name.upper(), 'subtitle': sub or city, 'description': auto_text(name, sub, size), 'city': city, 'country': 'Italy',
               'year': time.localtime().tm_year, 'tags': ['free roam', 'open world', 'Italy', 'tarmac'] if kind == 'zone' else ['A2B', 'point to point', 'Italy', 'tarmac']}
    if kind == 'zone':
        if not old or old.get('size_m') != size or 'margin_m' not in old: cfg['margin_m'] = size // 2 + 700
        cfg.update(type='zone', center=pts[0], size_m=size, waypoints=[pts[0]], finish=pts[0]); cfg.pop('tappe', None)
        if d.get('tappe'): cfg['tappe'] = d['tappe']
    elif kind == '':
        cfg['finish'] = pts[-1]
        if not old: cfg['margin_m'] = 1500
        cfg['waypoints'] = pts[:-1]
        if d.get('length'):
            cfg['length'] = float(d['length']); cfg.pop('start', None)
        elif not old or 'start' not in old or old['waypoints'][:1] != pts[:1]:       # a start set by hand stays until the first point is moved
            cfg['start'] = pts[0]; cfg.pop('length', None)
    if kind in ('', 'zone') and 'event' in d:          # what is written is only what check_item() knows
        for k in ('event', 'event_on', 'event_auto'): cfg.pop(k, None)
        ev, on = [race.check_item(o) for o in d['event'] or []], bool(d.get('event_on'))
        if on or ev: cfg.update(event_on=on, event_auto=bool(d.get('event_auto')))          # switched off: the objects are kept for another time
        if ev: cfg['event'] = ev
    return cfg                              # any other type (ice): made by hand, only the texts change


def drop_data(sid, old, cfg):
    """new points or a new size: the downloaded data (and the box in meta.json) are those of the old area"""
    keys = ('waypoints', 'finish') + (('center', 'size_m') if cfg.get('type') == 'zone' else ())
    if all(old.get(k) == cfg.get(k) for k in keys): return
    for f in ('meta.json', 'osm_all.json', 'tinitaly.npz', 'far.npz', 's2_mosaic.jpg', 'far_photo.jpg', 'canopy.npz', 'osm_parking.json'):
        fp = os.path.join(ROOT, 'data', 'stages', sid, f)
        if os.path.exists(fp): os.remove(fp)


@lru_cache(2)
def road_map(sid, stamp):
    """roads of a track already built, from its map data: nodes (lat, lon), who is joined to whom, bridges"""
    o = json.load(open(os.path.join(ROOT, 'data', 'stages', sid, 'osm_all.json'))); xy = o['nodes']; near, br = {}, set()
    for w in o['ways'].values():
        t = w['tags']
        if not re.match(r'(motorway|trunk|primary|secondary|tertiary)(_link)?$|(unclassified|residential|service|living_street|track)$', t.get('highway', '')) or t.get('tunnel', 'no') != 'no': continue
        for a, b in zip(w['nodes'], w['nodes'][1:]):
            a, b = str(a), str(b)
            if a in xy and b in xy and a != b:
                near.setdefault(a, set()).add(b); near.setdefault(b, set()).add(a)
                if t.get('bridge', 'no') != 'no': br.add(frozenset((a, b)))
    E = [(a, b) for a in near for b in near[a] if a < b]; return xy, near, br, E, np.array([xy[a] + xy[b] if isinstance(xy[a], list) else list(xy[a]) + list(xy[b]) for a, b in E], float)


def spot(sid, p, length):
    """the road under a point: its line for half the length and 30 m more each way, whether there is a junction or a bridge on the length. {} = no map data yet"""
    sid = re.sub(r'[^\w\-]', '', sid); fp = os.path.join(ROOT, 'data', 'stages', sid, 'osm_all.json')
    if not os.path.exists(fp): return {}
    xy, near, br, E, Q = road_map(sid, os.path.getmtime(fp)); k = np.array([110574, 111320 * math.cos(math.radians(p[0]))]); A, B = (Q[:, :2] - p) * k, (Q[:, 2:] - p) * k; d = B - A; t = np.clip(-(A * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1); h = np.linalg.norm(A + d * t[:, None], axis=1); i = int(h.argmin())
    if h[i] > 40: return {}
    m = A[i] + d[i] * t[i]; at = lambda n: (np.array(xy[n], float) - p) * k; out, bridge, junction = [], frozenset(E[i]) in br, False; half = length / 2
    for a, b in (E[i], E[i][::-1]):          # both ways from the point, straight on at the junctions
        L, u, side = float(np.linalg.norm(at(b) - m)), m, [b]
        while L < half + 30:
            if len(near[b]) > 2 and L < half + 6: junction = True
            go = [c for c in near[b] if c != a]
            if not go: break
            v = at(b) - at(a); a, b = b, max(go, key=lambda c: (at(c) - at(b)) @ v / (np.linalg.norm(at(c) - at(b)) * np.linalg.norm(v) + 1e-9))
            if L < half and frozenset((a, b)) in br: bridge = True
            L += float(np.linalg.norm(at(b) - at(a))); side.append(b)
            if len(side) > 200: break
        out.append(side)
    return {'line': [list(xy[n]) for n in out[1][::-1]] + [list(xy[n]) for n in out[0]], 'junction': junction, 'bridge': bridge}


def run_job(jid, cfg_path):
    j = JOBS[jid]; logp = os.path.join(LOGS, jid + '.txt')
    try:
        with open(logp, 'w', encoding='utf8') as lf:
            p = j['proc'] = subprocess.Popen(py_cmd('make_stage.py', cfg_path), stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT,
                                             env=dict(os.environ, PYTHONUNBUFFERED='1'), creationflags=window.NO_WINDOW)
            j['ok'] = p.wait() == 0
        if not j['ok']:
            with open(logp, 'a', encoding='utf8') as lf: lf.write('\n@@FINE\n')       # stopped or failed: a later run of this app must not take it for a build still going
    finally:
        j['running'] = False


_NOM = threading.Lock()


@lru_cache(2000)
def nominatim(kind, **k):
    """search / reverse of Nominatim: at most one request a second and nothing asked twice, as its usage policy wants"""
    with _NOM:
        r = requests.get('https://nominatim.openstreetmap.org/' + kind, params=dict(k, format='json'), headers=UA, timeout=30); time.sleep(1.05)
    r.raise_for_status(); return r.json()


STREET = r'(?:via|viale|vicolo|vial|piazza|piazzale|piazzetta|corso|strada|largo|rotonda|borgo|contrada|calle|localit\u00e0|sp|ss|sr|s\.p\.|s\.s\.)(?!\w)'


def junction(a, b, near=45.0):
    """where two streets meet: [(lat, lon)], from the lines of their pieces; places closer than 80 m are one junction"""
    pts = lambda R: [np.array(l, float)[:, ::-1] for r in R for g in [r.get('geojson') or {}] for l in ([g['coordinates']] if g.get('type') == 'LineString' else g['coordinates'] if g.get('type') in ('MultiLineString', 'Polygon') else [])]
    def dense(L):
        o = []
        for l in L:
            k = np.array([111320 * np.cos(np.radians(l[0, 0])), 111320])[::-1]; n = np.maximum(1, np.ceil(np.hypot(*((l[1:] - l[:-1]) * k).T) / 5).astype(int)); o += [l[i] + (l[i + 1] - l[i]) * np.arange(m)[:, None] / m for i, m in enumerate(n)] + [l[-1:]]
        return np.concatenate(o) if o else np.zeros((0, 2))
    A, B = dense(pts(a)), dense(pts(b))
    if not len(A) or not len(B): return []
    from scipy.spatial import cKDTree
    k = np.array([111320, 111320 * np.cos(np.radians(A[0, 0]))]); d, i = cKDTree(B * k).query(A * k); out = []
    for j in np.argsort(d, kind='stable'):
        if d[j] > near: break
        p = (A[j] + B[i[j]]) / 2
        if all(np.hypot(*((p - o_) * k)) > 80 for o_ in out): out.append(p)
    return out[:6]


def find_place(q):
    """places by name; "Via Roma / Via Dante, Feltre" (also "incrocio via Roma e via Dante, Feltre") = the junction of the two streets"""
    t, _, town = q.partition(','); t = re.sub(r'^\s*(incrocio|rotonda|angolo)\s+(tra|fra|di|con)?\s*(?=' + STREET + ')', '', t.strip(), flags=re.I)
    two = [x.strip() for x in re.split(r'\s*(?:/|&|\+|\bangolo\b|\bincrocio(?:\s+con)?\b|\be\b(?=\s+' + STREET + r'))\s*', t, maxsplit=1, flags=re.I)]
    if len(two) < 2 or not all(two): return nominatim('search', q=q, limit=5, dedupe=1)
    look = lambda s, w: [r for r in nominatim('search', q=s + (', ' + w if w else ''), limit=40, dedupe=0, polygon_geojson=1, addressdetails=1) if r.get('class') == 'highway']
    town = town.strip(); b = look(two[1], town)
    if not b: return {'error': 'Via non trovata: ' + two[1]}
    if not town: ad = b[0].get('address', {}); town = ad.get('town') or ad.get('city') or ad.get('village') or ad.get('municipality') or ''
    a = look(two[0], town)
    if not a: return {'error': 'Via non trovata: ' + two[0]}
    J = junction(a, b)
    if not J: return {'error': 'Le due vie non si incontrano: %s e %s' % tuple(two)}
    return [{'lat': float(p[0]), 'lon': float(p[1]), 'junction': True, 'display_name': '%s / %s%s, %s' % (*two, '' if len(J) == 1 else ' (%d)' % (k + 1), town)} for k, p in enumerate(J)]


@lru_cache(200)
def osrm(c):
    r = requests.get('https://router.project-osrm.org/route/v1/driving/' + c, params={'overview': 'full', 'geometries': 'geojson', 'steps': 'true'}, headers=UA, timeout=60)
    r.raise_for_status(); return r.text


def stop_job(jid):
    j = JOBS.get(jid)
    if j and j.get('proc') and j['running']:
        j['stopped'] = True            # before the kill: the page may ask in between
        subprocess.call(['taskkill', '/T', '/F', '/PID', str(j['proc'].pid)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=window.NO_WINDOW)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype='application/json'):
        b = body.encode('utf8') if isinstance(body, str) else body
        self.send_response(code); self.send_header('Content-Type', ctype); self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def mine(self):
        """only the page of the program may ask: not another site open in the browser, nor a name that points to this computer"""
        here = ('127.0.0.1:%d' % PORT, 'localhost:%d' % PORT); o = self.headers.get('Origin')
        return self.headers.get('Host') in here and (o is None or o in ['http://' + h for h in here]) and self.headers.get('Sec-Fetch-Site', 'same-origin') in ('same-origin', 'none')

    def do_GET(self):
        if self.path.startswith('/api/') and not self.mine(): return self.send(403, '{}')
        u = urllib.parse.urlparse(self.path); q = urllib.parse.parse_qs(u.query)
        if u.path == '/':
            return self.send(200, HTML.replace('__ZONE_KM__', json.dumps(ZONE_KM)).replace('__EVENT__', json.dumps(race.OPT)), 'text/html; charset=utf-8')
        if u.path == '/logo.svg':
            return self.send(200, open(os.path.join(APP, 'docs', 'logo.svg'), 'rb').read(), 'image/svg+xml')
        if u.path == '/manuale.html':
            return self.send(200, open(os.path.join(APP, 'docs', 'manuale.html'), 'rb').read(), 'text/html; charset=utf-8')
        if u.path == '/manuale-gara.webp':
            return self.send(200, open(os.path.join(APP, 'docs', 'manuale-gara.webp'), 'rb').read(), 'image/webp')
        if u.path in ('/archivo.woff2', '/fonts/archivo.woff2'):
            return self.send(200, open(os.path.join(APP, 'docs', 'fonts', 'archivo.woff2'), 'rb').read(), 'font/woff2')
        if u.path == '/api/config':
            return self.send(200, json.dumps({'ac_root': find_ac()}))
        if u.path == '/api/route':
            try: return self.send(200, osrm(q['c'][0]))
            except requests.RequestException as e: return self.send(502, json.dumps({'error': str(e)}))
        if u.path == '/api/search':
            try: return self.send(200, json.dumps(find_place(q['q'][0][:200]), ensure_ascii=False))
            except requests.RequestException as e: return self.send(502, json.dumps({'error': str(e)}))
        if u.path == '/api/describe':
            pts = json.loads(q['p'][0])
            def rev(lat, lon, zoom): return nominatim('reverse', lat=lat, lon=lon, zoom=zoom, addressdetails=1, **{'accept-language': 'it'})
            def town(a):
                ad = a.get('address', {})
                return ad.get('village') or ad.get('town') or ad.get('city') or ad.get('municipality') or a.get('name') or ''
            def landmark(lat, lon):
                """named mountain pass / saddle / peak within ~400 m"""
                try:
                    d = 0.004
                    import math as m_
                    box = '%f,%f,%f,%f' % (lat - d, lon - d * 1.4, lat + d, lon + d * 1.4)
                    best = None
                    for n in overpass('(node["mountain_pass"="yes"]["name"](%s);node["natural"~"^(saddle|peak)$"]["name"](%s););out body;' % (box, box), 5, tries=1, wait=1):          # only a nicer name: never waits for a busy server
                        t = n.get('tags', {})
                        if 'name' in t and (t.get('mountain_pass') == 'yes' or t.get('natural') in ('saddle', 'peak')):
                            dd = m_.hypot(n['lat'] - lat, (n['lon'] - lon) * 0.7)
                            if t.get('natural') == 'peak' and t.get('mountain_pass') != 'yes' and dd > 0.0013: continue   # peaks only if ~on the finish
                            if best is None or dd < best[0]: best = (dd, t['name'])
                    return best[1] if best else ''
                except (Exception, SystemExit):
                    return ''
            out = {}
            try:
                if len(pts) == 1:              # centre of a zone
                    a0 = rev(pts[0][0], pts[0][1], 14); ad = a0.get('address', {}); prov = ad.get('ISO3166-2-lvl6', '').replace('IT-', '')
                    comune = ad.get('city') or ad.get('town') or town(a0)
                    return self.send(200, json.dumps({'name': town(a0) + ' open world', 'city': '%s (%s)' % (comune, prov) if prov else comune} if town(a0) else {'error': 'no place here'}, ensure_ascii=False))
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
        if u.path == '/api/spot':
            try: p, l = [float(v) for v in q['p'][0].split(',')], float(q['l'][0]); return self.send(200, json.dumps(spot(q['id'][0], p, min(max(l, 1), 400)) if len(p) == 2 and all(map(math.isfinite, p + [l])) else {}))
            except (ValueError, KeyError, OSError): return self.send(400, '{}')
        if u.path == '/api/stop':
            stop_job(q['id'][0])
            return self.send(200, '{}')
        if u.path == '/api/jobs':
            out = []
            for f in sorted(os.listdir(LOGS), key=lambda f: -os.path.getmtime(os.path.join(LOGS, f)))[:5]:
                lp = os.path.join(LOGS, f); log = open(lp, encoding='utf8', errors='replace').read()
                run = JOBS[f[:-4]]['running'] if f[:-4] in JOBS else not re.search('installed ->|Traceback|@@FINE', log) and time.time() - os.path.getmtime(lp) < 600
                if run: out.append({'id': f[:-4], 'name': (read_stage(re.sub(r'_\d+$', '', f[:-4])) or {}).get('name', f[:-4])})
            return self.send(200, json.dumps(out))
        if u.path == '/api/stages':
            out = []
            for f in sorted(os.listdir(STAGES)):
                c = read_stage(f[:-5]) if f.endswith('.json') else None
                if c: out.append({'id': c['id'], 'name': c['name'], 'type': c.get('type', ''), 'size_m': c.get('size_m')})
            return self.send(200, json.dumps(out))
        if u.path == '/api/stage':
            c = read_stage(q['id'][0])
            return self.send(200 if c else 404, json.dumps(c or {}))
        if u.path == '/api/cover':
            fp = os.path.join(ROOT, 'build', 'tracks', re.sub(r'[^\w\-]', '', q['id'][0]), 'ui', 'preview.png')
            return self.send(200, open(fp, 'rb').read(), 'image/png') if os.path.exists(fp) else self.send(404, '{}')
        if u.path == '/api/log':
            jid = re.sub(r'[^\w\-]', '', q['id'][0]); j = JOBS.get(jid, {})
            lp = os.path.join(LOGS, jid + '.txt')
            try: log = open(lp, encoding='utf8', errors='replace').read()
            except Exception: log = ''
            if not j and os.path.exists(lp):   # job started by a previous run of this app: infer its state from the log
                done = 'installed ->' in log; failed = 'Traceback' in log or 'Error' in log or '@@FINE' in log
                j = {'running': not done and not failed and time.time() - os.path.getmtime(lp) < 600, 'ok': done}
            z = re.search(r'^zone: .*', log, re.M)             # printed early: the log sent is only the end of it
            return self.send(200, json.dumps({'log': log[-60000:], 'running': j.get('running', False), 'ok': j.get('ok', False), 'stopped': j.get('stopped', False),
                                              'type': (read_stage(re.sub(r'_\d+$', '', jid)) or {}).get('type', ''), 'zone': z.group(0) if z else ''}))
        self.send(404, '{}')

    def do_POST(self):
        if not self.mine(): return self.send(403, '{}')
        if self.path == '/api/config':
            d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            r_ = os.path.normpath((d.get('ac_root') or '').strip().strip('"'))
            if not os.path.isdir(os.path.join(r_, 'content', 'tracks')):
                return self.send(200, json.dumps({'error': 'In questa cartella non c\'\u00e8 content\\tracks: scegli la cartella assettocorsa'}))
            save_config(ac_root=r_)
            return self.send(200, '{}')
        if self.path in ('/api/elev', '/api/preview', '/api/code', '/api/decode'):          # checked here or in the module, nothing is written to the disk
            try:
                n = int(self.headers.get('Content-Length') or 0)
                if not 0 < n <= 4000000: return self.send(413, json.dumps({'error': 'Richiesta troppo grande.'}))
                d = json.loads(self.rfile.read(n).decode('utf8')); sizes = [round(k * 1000) for k in ZONE_KM]
                if self.path == '/api/elev': out = {'h': scene3d.eudem(d)}
                elif self.path == '/api/preview': out = scene3d.scene(d)
                elif self.path == '/api/code': out = {'code': share.encode(d, sizes)}
                else: out = share.decode(d.get('code') if isinstance(d, dict) else None, sizes)
            except (share.Bad, scene3d.Bad) as e: out = {'error': str(e)}
            except Exception as e:
                print('%s: %r' % (self.path, e), flush=True); out = {'error': str(e) if self.path == '/api/elev' else 'Qualcosa non ha funzionato: riprova.'}
            return self.send(200, json.dumps(out, ensure_ascii=False))
        if self.path != '/api/build': return self.send(404, '{}')
        d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        old = read_stage(d['edit_id']) if d.get('edit_id') else None
        if old and (old.get('type') or '') != (d.get('type') or ''): old = None       # another kind of track is a new one
        err = check_request(d, old)
        if err: return self.send(200, json.dumps({'error': err}))
        sid = slug(d['name'])
        if old and (d['name'].strip() == old['name'] or sid == old['id']): sid = old['id']      # the id may come from another name (povo = Trento - Povo)
        else:                                  # a new stage never overwrites an existing one
            base, k = sid, 2
            while os.path.exists(stage_path(sid)) or foreign_track(sid): sid = '%s_%d' % (base, k); k += 1
        if any(j['running'] and re.sub(r'_\d+$', '', i) == sid for i, j in JOBS.items()): return self.send(200, json.dumps({'error': 'Questa pista \u00e8 gi\u00e0 in creazione.'}))
        cfg = make_cfg(d, sid, old); txt = json.dumps(cfg, indent=2, ensure_ascii=False)
        if old and sid == old['id']: drop_data(sid, old, cfg)
        with open(stage_path(sid), 'w', encoding='utf8') as f: f.write(txt)
        jid = sid + '_%d' % int(time.time())
        JOBS[jid] = {'running': True, 'ok': False}
        threading.Thread(target=run_job, args=(jid, stage_path(sid)), daemon=True).start()
        self.send(200, json.dumps({'id': jid, 'name': cfg['name'], 'stage': sid}))


class Server(ThreadingHTTPServer):
    allow_reuse_address = os.name != 'nt'          # on Windows it would let a second copy listen on the same port


def main():
    server_only = os.environ.get('ACSB_NO_BROWSER') == '1'
    own = not server_only and os.environ.get('ACSB_BROWSER') != '1' and window.available()
    show = lambda **k: window.show(URL, os.path.join(ROOT, 'build', 'window'), **k)
    try:
        srv = Server(('127.0.0.1', PORT), H)
    except OSError:      # already running: just show the page
        print('Creatore PS: gi\u00e0 aperto su %s' % URL)
        if own: show()
        elif not server_only: webbrowser.open(URL)
        return
    if own:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        running = lambda: [i for i, j in list(JOBS.items()) if j['running']]
        show(busy=lambda: bool(running()), stop=lambda: [stop_job(i) for i in running()])
        return srv.shutdown()
    print('Creatore PS: %s  (chiudi questa finestra per fermarlo)' % URL, flush=True)
    if not server_only:
        threading.Timer(1.0, lambda: webbrowser.open(URL)).start()
        if not window.has_console():          # nothing to close: a small message keeps the program going
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            window.ask('Il creatore \u00e8 aperto nel browser:\n%s\n\nPremi OK per chiudere il programma.' % URL, 0x40)
            for i in list(JOBS): stop_job(i)
            return srv.shutdown()
    srv.serve_forever()


if __name__ == '__main__':
    main()
