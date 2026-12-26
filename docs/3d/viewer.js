// made by site/view3d.py from tools/scene3d.py: do not edit
(()=>{
const $=id=>document.getElementById(id), box=$('pv'), TXT=JSON.parse(box.dataset.t), L_=document.documentElement.lang, esc=s=>String(s).replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';');
const num=(v,d=0)=>(+v).toLocaleString(L_,{minimumFractionDigits:d,maximumFractionDigits:d}), GREEN='#1f9d55', mode='stage', S={size:0};
const stopLook=(i,n)=>i==0?[GREEN,TXT.marks[0]]:[i==n-1?'#d8262b':'#2f66c4',i==n-1?TXT.marks[1]:i];

// ---- 3D preview: plain WebGL 2, metres as in the game (x east, y up, z south), heights never exaggerated
const pv=(()=>{
const SL=[[0,'#ffe14d'],[4,'#ffb01f'],[8,'#ee6c1a'],[12,'#cf1f2a'],[16,'#6b0f3a']], rgb=h=>[1,3,5].map(i=>parseInt(h.substr(i,2),16)), COL=SL.map(s=>rgb(s[1])), cls=g=>{ g=Math.abs(g); let k=0; while(k<4&&g>=SL[k+1][0]) k++; return k; };
const FOV=.9, MAXT=150000, MAXR=30000, MAXB=75000;      // triangles of the ground, pieces of side road, triangles of the houses
const VM=`#version 300 es
in vec3 p; in vec3 n; uniform mat4 M; out vec3 w; out vec3 v; void main(){ w=p; v=n; gl_Position=M*vec4(p,1.); }`;
const FM=`#version 300 es
precision highp float; in vec3 w; in vec3 v; uniform vec3 E; uniform float K,iv,lo,hi,fog; out vec4 o;
void main(){ vec3 n=normalize(v); float q0=dot(n,normalize(vec3(-.55,.7,-.45))), l=K<.5?.6+.5*max(q0,0.):.84+.2*q0; vec3 c;
 if(K<.5){ c=mix(vec3(.70,.77,.66),vec3(.93,.93,.89),clamp((w.y-lo)/max(hi-lo,60.),0.,1.)); c=mix(vec3(.72,.69,.64),c,smoothstep(.55,.85,n.y)); c*=l;
  float a=w.y/iv, f=max(fwidth(a),1e-5), t=abs(fract(a+.5)-.5)/f, b=a/5., f5=max(fwidth(b),1e-5), t5=abs(fract(b+.5)-.5)/f5;
  float q=(1.-smoothstep(.3,1.1,t))*.22*(1.-smoothstep(.12,.35,f))+(1.-smoothstep(.6,1.5,t5))*.3*(1.-smoothstep(.12,.35,f5)); c=mix(c,vec3(.16,.2,.18),q); }
 else if(K<1.5) c=(n.y>.5?vec3(.80,.62,.53):vec3(.97,.95,.91))*l; else c=vec3(.36,.39,.41);
 float d=distance(E,w); c=mix(c,vec3(.89,.92,.93),fog>0.?1.-exp(-d*d*fog):0.); o=vec4(c,1.); }`;
const VR=`#version 300 es
in vec3 p; in vec2 s; in vec4 c; uniform mat4 M; uniform vec3 E; uniform float k,g,b; out vec3 f; out float d;
void main(){ float h=length(s); d=distance(E,p); float l=max(h,d*k), w=l+g*max(.5,d*k*.45); vec3 q=p; q.xz+=s/h*w; f=c.rgb; gl_Position=M*vec4(q,1.);
 vec4 e=M*vec4(q+normalize(E-q)*min(d*.5,b+(l-h)*1.2+d*(.002+b*.002)),1.); if(gl_Position.w>1.&&e.w>1.) gl_Position.z=e.z/e.w*gl_Position.w; }`;
const FR=`#version 300 es
precision highp float; in vec3 f; in float d; uniform vec4 T; uniform float fog; out vec4 o; void main(){ o=vec4(mix(mix(f,T.rgb,T.a),vec3(.89,.92,.93),fog>0.?1.-exp(-d*d*fog):0.),1.); }`;
let gl=null, pm, pr, G=null, seq=0, raf=0, last=0, cam={t:[0,0,0],d:1,y:0,p:.8}, run=null, tris=0; const cv=$('pvc');
function prog(v,f,names){ const p=gl.createProgram(); [[gl.VERTEX_SHADER,v],[gl.FRAGMENT_SHADER,f]].forEach(([t,s])=>{ const h=gl.createShader(t); gl.shaderSource(h,s); gl.compileShader(h); if(!gl.getShaderParameter(h,gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(h)); gl.attachShader(p,h); });
  names.forEach((n,i)=>gl.bindAttribLocation(p,i,n)); gl.linkProgram(p); if(!gl.getProgramParameter(p,gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(p)); const u={p}; for(let i=gl.getProgramParameter(p,gl.ACTIVE_UNIFORMS);i--;){ const n=gl.getActiveUniform(p,i).name; u[n]=gl.getUniformLocation(p,n); } return u; }
function start(){ if(gl&&!gl.isContextLost()) return true; gl=cv.getContext('webgl2',{antialias:true,alpha:true,powerPreference:'high-performance'}); if(!gl||gl.isContextLost()) return false; pm=prog(VM,FM,['p','n']); pr=prog(VR,FR,['p','s','c']); return true; }
function mesh(parts,idx){ const va=gl.createVertexArray(), bufs=[]; gl.bindVertexArray(va); parts.forEach(([a,n,type,norm],i)=>{ const b=gl.createBuffer(); bufs.push(b); gl.bindBuffer(gl.ARRAY_BUFFER,b); gl.bufferData(gl.ARRAY_BUFFER,a,gl.STATIC_DRAW); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i,n,type,norm,0,0); });
  const e=gl.createBuffer(); bufs.push(e); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,e); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,idx,gl.STATIC_DRAW); gl.bindVertexArray(null); tris+=idx.length/3; return {va,bufs,n:idx.length}; }
function free(){ if(raf) cancelAnimationFrame(raf); raf=0; if(G&&gl) G.all.forEach(m=>{ m.bufs.forEach(b=>gl.deleteBuffer(b)); gl.deleteVertexArray(m.va); }); G=null; run=null; $('pvk').innerHTML=''; }

// ---- ground: blocks of 16 x 16 cells, all of them near the course and one every 2, 4, 8 far from it; a skirt under each block hides the seams
function ground(r){
  const b=atob(r.ground), {nx,nz,x0,z0,step}=r, H=new Float32Array(nx*nz); for(let i=0;i<H.length;i++) H[i]=r.low+(b.charCodeAt(2*i)|b.charCodeAt(2*i+1)<<8)/10;
  const bx=(nx-1)/16, bz=(nz-1)/16, far=new Float32Array(bx*bz), C=r.course||[[0,0,0]], every=Math.max(1,Math.floor(C.length/600)); let hi=-1e9; for(const h of H) if(h>hi) hi=h;
  for(let j=0;j<bz;j++) for(let i=0;i<bx;i++){ const x=x0+(i*16+8)*step, z=z0+(j*16+8)*step; let d=1e18; for(let k=0;k<C.length;k+=every) d=Math.min(d,(C[k][0]-x)**2+(C[k][2]-z)**2); far[j*bx+i]=Math.sqrt(d); }
  let R=1e5, lv; for(;;R*=.85){ let n=0; lv=Uint8Array.from(far,d=>{ const s=d<R?1:d<2.5*R?2:d<6*R?4:8, m=16/s; n+=2*m*m+8*m; return s; }); if(n<(r.houses.length?MAXT:MAXT*1.5)||R<1) break; }
  const P=[], N=[], I=[], at=(i,j)=>H[j*nx+i];
  const put=(i,j,y)=>{ const a=Math.max(0,i-1), c=Math.min(nx-1,i+1), e=Math.max(0,j-1), f=Math.min(nz-1,j+1), gx=-(at(c,j)-at(a,j))/((c-a)*step), gz=-(at(i,f)-at(i,e))/((f-e)*step), l=Math.hypot(gx,1,gz); P.push(x0+i*step,y,z0+j*step); N.push(gx/l*127,127/l,gz/l*127); return P.length/3-1; };
  for(let q=0;q<bz;q++) for(let p=0;p<bx;p++){ const s=lv[q*bx+p], m=16/s, o=P.length/3, w=m+1, k=(i,j)=>o+j*w+i;
    for(let j=0;j<=m;j++) for(let i=0;i<=m;i++) put(p*16+i*s,q*16+j*s,at(p*16+i*s,q*16+j*s));
    for(let j=0;j<m;j++) for(let i=0;i<m;i++) I.push(k(i,j),k(i+1,j+1),k(i+1,j),k(i,j),k(i,j+1),k(i+1,j+1));
    const edge=(f,out)=>{ if(out) return; let a=-1; for(let t=0;t<=m;t++){ const [i,j]=f(t), g=[p*16+i*s,q*16+j*s], c=put(g[0],g[1],at(g[0],g[1])-s*step*1.5-3); if(t){ const u=f(t-1); I.push(k(u[0],u[1]),k(i,j),c,k(u[0],u[1]),c,a); } a=c; } };
    edge(t=>[t,0],!q); edge(t=>[t,m],q==bz-1); edge(t=>[0,t],!p); edge(t=>[m,t],p==bx-1); }
  const base=r.low-Math.max(25,(hi-r.low)*.08), W=[], V=[], J=[], wall=(n,f)=>{ for(let t=0;t<=n;t++){ const [i,j]=f(t); W.push(x0+i*step,at(i,j),z0+j*step,x0+i*step,base,z0+j*step); V.push(0,127,0,0,127,0); if(t){ const e=W.length/3; J.push(e-4,e-3,e-2,e-3,e-1,e-2); } } };      // the cut sides, as in a model
  { const S=(n,fix)=>{ const l=[]; for(let i=0;i<n;i+=1) l.push(i); return l; }; const side=(n,f,L)=>{ const T_=[]; for(let i=0;i<n;i+=L(i)) T_.push(i); if(T_[T_.length-1]!=n-1) T_.push(n-1); wall(T_.length-1,t=>f(T_[t])); };
    const l=(p,q)=>lv[Math.min(q,bz-1)*bx+Math.min(p,bx-1)]; side(nx,i=>[i,0],i=>l(i>>4,0)); side(nx,i=>[i,nz-1],i=>l(i>>4,bz-1)); side(nz,j=>[0,j],j=>l(0,j>>4)); side(nz,j=>[nx-1,j],j=>l(bx-1,j>>4)); }
  const g={H,hi,bx,bz,lv,nx,nz,x0,z0,step,ms:mesh([[new Float32Array(P),3,gl.FLOAT],[new Int8Array(N),3,gl.BYTE,true]],new Uint32Array(I)),wall:mesh([[new Float32Array(W),3,gl.FLOAT],[new Int8Array(V),3,gl.BYTE,true]],new Uint32Array(J))};
  g.at=(x,z)=>{      // height of the triangle drawn there, whatever the detail of its block
    const u=Math.max(0,Math.min(nx-1.001,(x-x0)/step)), v=Math.max(0,Math.min(nz-1.001,(z-z0)/step)), s=lv[(v>>4)*bx+(u>>4)], i=Math.floor(u/s)*s, j=Math.floor(v/s)*s, a=(u-i)/s, c=(v-j)/s, h=at(i,j), k=at(i+s,j+s); return a>c?h+(at(i+s,j)-h)*a+(k-at(i+s,j))*c:h+(at(i,j+s)-h)*c+(k-at(i,j+s))*a; };
  return g; }

// ---- roads: ribbons whose half width is stretched by the shader when they would be thinner than a line on the screen
function ribbons(){ return {p:[],s:[],c:[],i:[]}; }
function ribbon(B,L_,half,y,col){ const n=L_.length, D=L_.map((q,i)=>{ const a=L_[Math.max(0,i-1)], b=L_[Math.min(n-1,i+1)], l=Math.hypot(b[0]-a[0],b[1]-a[1])||1; return [-(b[1]-a[1])/l*half,(b[0]-a[0])/l*half]; });
  for(let i=1;i<n;i++){ const o=B.p.length/3, c=col(i); [i-1,i].forEach(k=>[-1,1].forEach(e=>{ const [x,z]=L_[k], sx=D[k][0]*e, sz=D[k][1]*e; B.p.push(x,y(k,x+sx,z+sz),z); B.s.push(sx||1e-3,sz); B.c.push(...c,255); })); B.i.push(o,o+1,o+2,o+1,o+3,o+2); } }
const roadMesh=B=>B.i.length?mesh([[new Float32Array(B.p),3,gl.FLOAT],[new Float32Array(B.s),2,gl.FLOAT],[new Uint8Array(B.c),4,gl.UNSIGNED_BYTE,true]],new Uint32Array(B.i)):null;
function sides(r,g,km_){ const B=ribbons(); let tot=0; const Q=r.roads.map(q=>{ const l=[]; for(let i=1;i<q.length;i+=2) l.push([q[i],q[i+1]]); for(let i=1;i<l.length;i++) tot+=Math.hypot(l[i][0]-l[i-1][0],l[i][1]-l[i-1][1]); return [q[0]/2,l]; }), sub=Math.max(12,tot/MAXR*1.6);
  for(const [half,l] of Q){ if(B.i.length/6>MAXR) break; const m=[l[0]]; for(let i=1;i<l.length;i++){ const n=Math.max(1,Math.round(Math.hypot(l[i][0]-l[i-1][0],l[i][1]-l[i-1][1])/sub)); for(let k=1;k<=n;k++) m.push([l[i-1][0]+(l[i][0]-l[i-1][0])*k/n,l[i-1][1]+(l[i][1]-l[i-1][1])*k/n]); }
    let col=()=>[104,112,118]; if(km_){ const h=m.map(p=>g.at(p[0],p[1])), s=[0]; for(let i=1;i<m.length;i++) s.push(s[i-1]+Math.hypot(m[i][0]-m[i-1][0],m[i][1]-m[i-1][1])); col=i=>{ let a=i-1, b=i; while(a>0&&s[i]-s[a]<30) a--; while(b<m.length-1&&s[b]-s[i-1]<30) b++; const k=cls((h[b]-h[a])/Math.max(s[b]-s[a],10)*100); km_[k]+=s[i]-s[i-1]; return COL[k]; }; }
    ribbon(B,m,half,(k,x,z)=>g.at(x,z)+.25,col); }
  return roadMesh(B); }

// ---- houses: the outline pulled up, the roof cut into triangles by its ears
function ears(q){ const n=q.length, area=q.reduce((a,p,i)=>{ const b=q[(i+1)%n]; return a+p[0]*b[1]-b[0]*p[1]; },0), o=[...q.keys()], T=[]; if(area<0) o.reverse(); const cr=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]); let stop=n*n;
  while(o.length>3&&stop-->0){ let cut=false; for(let i=0;i<o.length;i++){ const A=o[(i+o.length-1)%o.length], B=o[i], C=o[(i+1)%o.length]; if(cr(q[A],q[B],q[C])<0) continue; if(o.some(k=>k!=A&&k!=B&&k!=C&&cr(q[A],q[B],q[k])>0&&cr(q[B],q[C],q[k])>0&&cr(q[C],q[A],q[k])>0)) continue; T.push(A,B,C); o.splice(i,1); cut=true; break; } if(!cut) break; }
  if(o.length==3) T.push(...o); return T; }
function houses(r,g){ const P=[], N=[], I=[]; let done=0; for(const h of r.houses){ const q=[]; for(let i=1;i<h.length;i+=2) q.push([h[i],h[i+1]]); if(q.length>250) continue; if(I.length/3+q.length*3>MAXB) break; done++;
    const y=q.map(p=>g.at(p[0],p[1])), lo=Math.min(...y)-.5, up=y.reduce((a,b)=>a+b)/q.length+h[0], n=q.length; if(q.reduce((a,p,i)=>{ const b=q[(i+1)%n]; return a+p[0]*b[1]-b[0]*p[1]; },0)<0) q.reverse();
    for(let i=0;i<n;i++){ const a=q[i], b=q[(i+1)%n], l=Math.hypot(b[0]-a[0],b[1]-a[1])||1, x=(b[1]-a[1])/l*127, z=-(b[0]-a[0])/l*127, o=P.length/3; P.push(a[0],lo,a[1],b[0],lo,b[1],a[0],up,a[1],b[0],up,b[1]); for(let k=0;k<4;k++) N.push(x,0,z); I.push(o,o+1,o+2,o+1,o+3,o+2); }
    const o=P.length/3; q.forEach(p=>{ P.push(p[0],up,p[1]); N.push(0,127,0); }); ears(q).forEach(k=>I.push(o+k)); }
  return [I.length?mesh([[new Float32Array(P),3,gl.FLOAT],[new Int8Array(N),3,gl.BYTE,true]],new Uint32Array(I)):null,done]; }

function build3(r){ tris=0; const g=ground(r), C=r.course, km_=[0,0,0,0,0]; G={g,C,all:[g.ms,g.wall]}; const loose=!C&&r.roads.length;
  G.sides=sides(r,g,loose?km_:null); let shown; [G.houses,shown]=houses(r,g);
  if(C){ const B=ribbons(), s=[0]; for(let i=1;i<C.length;i++){ s.push(s[i-1]+Math.hypot(C[i][0]-C[i-1][0],C[i][2]-C[i-1][2])); km_[cls(C[i][3])]+=s[i]-s[i-1]; } G.s=s; ribbon(B,C.map(c=>[c[0],c[2]]),3.5,k=>C[k][1],i=>COL[cls(C[i][3])]); G.course=roadMesh(B); }
  if(mode=='zone'){ const B=ribbons(), h=S.size/2, l=[]; [[-h,-h,1,0],[h,-h,0,1],[h,h,-1,0],[-h,h,0,-1]].forEach(([x,z,u,v])=>{ for(let k=0;k<S.size;k+=10) l.push([r.centre[0]+x+u*k,r.centre[1]+z+v*k]); }); l.push(l[0]); ribbon(B,l,2,(k,x,z)=>g.at(x,z)+.25,()=>[21,24,27]); G.frame=roadMesh(B); }      // the square of the zone
  [G.sides,G.houses,G.course,G.frame].forEach(m=>{ if(m) G.all.push(m); }); G.loose=loose; G.size=Math.hypot(g.nx,g.nz)*g.step; const rel=g.hi-r.low; G.iv=rel>1200?25:rel>150?10:5;
  $('pvl').hidden=!C&&!loose; $('pvlt').textContent=C?TXT.slope:TXT.slope; $('pvs').innerHTML=SL.map(([a,c],i)=>`<li><i style="background:${c}"></i>${i<4?a+'\u2013'+SL[i+1][0]+' %':TXT.over+' '+a+' %'}<b>${num(km_[i]/1000,1)} km</b></li>`).join('');
  
  $('pvi').innerHTML=`${esc(r.source)} \u00b7 \u00a9 OpenStreetMap contributors`; $('pvi').hidden=$('pvn').hidden=false;
  const n=r.marks.length; G.marks=r.marks.map((m,i)=>{ const z=mode=='zone', [c,t]=z&&n<2?[GREEN,'P']:stopLook(i,n), e=document.createElement('div'); e.className='pvm'; e.innerHTML=`<div class="pn" style="background:${c}">${t}</div>`; $('pvk').append(e); return {e,p:[m[0],g.at(m[0],m[1]),m[1]]}; });
  if(C&&r.marks.length>1&&mode=='stage') G.marks[0].p=C[0].slice(0,3);      // the official length moves the start
  home(); $('pvgo').disabled=!C; }
function home(){ const C=G.C, g=G.g; let a=[1e9,1e9], b=[-1e9,-1e9]; (C||[[g.x0+g.nx*g.step*.15,0,g.z0+g.nz*g.step*.15],[g.x0+g.nx*g.step*.85,0,g.z0+g.nz*g.step*.85]]).forEach(c=>{ a=[Math.min(a[0],c[0]),Math.min(a[1],c[2])]; b=[Math.max(b[0],c[0]),Math.max(b[1],c[2])]; });
  const x=(a[0]+b[0])/2, z=(a[1]+b[1])/2, asp=cv.clientWidth/Math.max(cv.clientHeight,1); cam={t:[x,g.at(x,z),z],y:.45,p:.72,d:Math.max(300,Math.max((b[0]-a[0])/Math.min(asp,1.6),(b[1]-a[1])*.95)*1.55)}; if(!C) cam.t[2]+=cam.d*.17; else cam.t[2]+=cam.d*.04; }

// ---- drawing: a new picture only when something moves
function look(e,t,near,far){ const s=1/Math.tan(FOV/2), as=cv.width/cv.height, f=t.map((v,i)=>v-e[i]), l=Math.hypot(...f), F=f.map(v=>v/l), r=Math.hypot(F[2],F[0])||1e-6, X=[-F[2]/r,0,F[0]/r], U=[X[1]*F[2]-X[2]*F[1],X[2]*F[0]-X[0]*F[2],X[0]*F[1]-X[1]*F[0]], dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2], q=(far+near)/(near-far), w=2*far*near/(near-far), a=s/as;
  return new Float32Array([X[0]*a,U[0]*s,-F[0]*q,F[0],X[1]*a,U[1]*s,-F[1]*q,F[1],X[2]*a,U[2]*s,-F[2]*q,F[2],-dot(X,e)*a,-dot(U,e)*s,dot(F,e)*q+w,-dot(F,e)]); }
function onCourse(d){ const s=G.s, C=G.C; let a=0, b=s.length-1; d=Math.max(0,Math.min(s[b],d)); while(b-a>1){ const m=(a+b)>>1; if(s[m]<=d) a=m; else b=m; } const t=(d-s[a])/((s[b]-s[a])||1); return C[a].map((v,i)=>v+(C[b][i]-v)*t); }
const ask=()=>{ if(!raf&&G) raf=requestAnimationFrame(draw); };
function draw(now){
  raf=0; if(!G||!$('pv').open||gl.isContextLost()) return; const q=Math.min(devicePixelRatio||1,1.5), w=Math.round(cv.clientWidth*q), h=Math.round(cv.clientHeight*q); if(!w||!h) return; if(cv.width!=w||cv.height!=h){ cv.width=w; cv.height=h; }
  const g=G.g; let e,t,near,far,fog=0;
  if(run){ const end=G.s[G.s.length-1]; if(run.on){ run.d+=Math.min(.1,(now-(last||now))/1000)*run.v/3.6; if(run.d>=end){ run.d=end; run.on=false; hud(); } } last=now; if(!run.hold){ run.y*=.9; run.p*=.9; if(Math.abs(run.y)+Math.abs(run.p)<.002) run.y=run.p=0; }
    const c=onCourse(run.d), a=onCourse(Math.min(run.d+16,end)), b=run.d+16>end?onCourse(Math.max(0,end-16)):null, f=b?[c[0]-b[0],c[1]-b[1],c[2]-b[2]]:[a[0]-c[0],a[1]-c[1],a[2]-c[2]], y=Math.atan2(f[0],-f[2])+run.y, p=Math.max(-1.2,Math.min(1.2,Math.atan2(f[1],Math.hypot(f[0],f[2]))-.02+run.p));
    e=[c[0],c[1]+1.2,c[2]]; t=[e[0]+Math.sin(y)*Math.cos(p),e[1]+Math.sin(p),e[2]-Math.cos(y)*Math.cos(p)]; near=.3; far=Math.min(G.size*1.2,14000); fog=1/(5200*5200); $('pvn').firstElementChild.style.transform=`rotate(${-y}rad)`; hud(c);
  }else{ const {t:T_,d,y,p}=cam; e=[T_[0]-Math.sin(y)*Math.cos(p)*d,T_[1]+Math.sin(p)*d,T_[2]+Math.cos(y)*Math.cos(p)*d]; const over=e[0]>g.x0&&e[2]>g.z0&&e[0]<g.x0+g.nx*g.step&&e[2]<g.z0+g.nz*g.step, gr=over?g.at(e[0],e[2]):-1e9; e[1]=Math.max(e[1],gr+3); t=T_; near=Math.max(.5,Math.min(d*.05,over?(e[1]-gr)*.4:d*.05)); far=d+G.size*1.6; $('pvn').firstElementChild.style.transform=`rotate(${-y}rad)`; }
  const M=look(e,t,near,far), px=2*Math.tan(FOV/2)/cv.clientHeight;
  gl.viewport(0,0,w,h); gl.clearColor(0,0,0,0); gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
  gl.useProgram(pm.p); gl.uniformMatrix4fv(pm.M,false,M); gl.uniform3fv(pm.E,e); gl.uniform1f(pm.iv,G.iv); gl.uniform1f(pm.lo,G.low); gl.uniform1f(pm.hi,g.hi); gl.uniform1f(pm.fog,fog);
  [[g.ms,0],[G.houses,1],[g.wall,2]].forEach(([m,k])=>{ if(!m) return; gl.uniform1f(pm.K,k); gl.bindVertexArray(m.va); gl.drawElements(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,0); });
  gl.useProgram(pr.p); gl.uniformMatrix4fv(pr.M,false,M); gl.uniform3fv(pr.E,e); gl.uniform1f(pr.fog,fog);
  const rib=(m,k,o,b,ink)=>{ if(!m) return; gl.uniform1f(pr.k,run?0:k*px); gl.uniform1f(pr.g,o); gl.uniform1f(pr.b,b); gl.uniform4fv(pr.T,ink?[.08,.09,.11,1]:[0,0,0,0]); gl.bindVertexArray(m.va); gl.drawElements(gl.TRIANGLES,m.n,gl.UNSIGNED_INT,0); };
  if(G.loose) rib(G.sides,1.4,.8,.05,true); rib(G.frame,1.2,0,.2,true); rib(G.sides,G.loose?1.4:.7,0,.2); rib(G.course,3,1,.3,true); rib(G.course,3,0,.5);
  gl.bindVertexArray(null);
  G.marks.forEach(({e:el,p})=>{ const c=[0,1,2,3].map(i=>M[i]*p[0]+M[4+i]*p[1]+M[8+i]*p[2]+M[12+i]), on=c[3]>1&&Math.abs(c[0])<c[3]*1.1&&Math.abs(c[1])<c[3]*1.2; el.style.display=on?'':'none'; if(!on) return; let hid=false; for(let i=1;i<30&&!hid;i++){ const u=i/30, x=p[0]+(e[0]-p[0])*u, z=p[2]+(e[2]-p[2])*u; if(x>g.x0&&z>g.z0&&x<g.x0+g.nx*g.step&&z<g.z0+g.nz*g.step&&g.at(x,z)>p[1]+(e[1]-p[1])*u+4) hid=true; }
    el.style.opacity=hid?.35:1; el.style.transform=`translate(${(c[0]/c[3]*.5+.5)*cv.clientWidth}px,${(.5-c[1]/c[3]*.5)*cv.clientHeight}px)`; });
  if(run&&(run.on||!run.hold&&(run.y||run.p))) ask(); }
function hud(c){ if(!run) return; $('pgP').textContent=run.on?TXT.go[0]:run.d>=G.s[G.s.length-1]?TXT.go[2]:TXT.go[1]; if(!c) return; $('pgK').textContent=num(run.d/1000,2)+' km'; $('pgH').textContent=num(c[1])+' m'; $('pgS').textContent=(c[3]>.5?'+':'')+num(Math.round(c[3])||0)+' %'; if(document.activeElement!=$('pgR')||run.on) $('pgR').value=run.d/G.s[G.s.length-1]*1000; }

// ---- commands
const guide=on=>{ if(!G||on&&!G.C) return; last=0; run=on?{d:0,v:+document.querySelector('input[name=pvv]:checked').value,on:true,y:0,p:0,hold:false}:null; $('pvg').hidden=!on; cv.focus(); ask(); };
const play=()=>{ if(!run) return; if(!run.on&&run.d>=G.s[G.s.length-1]) run.d=0; run.on=!run.on; last=0; hud(); ask(); }, jump=t=>{ if(run){ run.d=t*G.s[G.s.length-1]; run.on=false; hud(); ask(); } }, speed=v=>{ if(run) run.v=v; };
const turn=(dx,dy)=>{ if(run){ run.y+=dx*.004; run.p-=dy*.004; } else { cam.y+=dx*.006; cam.p=Math.max(.04,Math.min(1.54,cam.p+dy*.006)); } ask(); };
const zoom=f=>{ if(!G||run) return; cam.d=Math.max(25,Math.min(G.size*2,cam.d*f)); ask(); };
const pan=(dx,dy)=>{ if(run) return turn(dx,dy); const g=G.g, k=cam.d*2*Math.tan(FOV/2)/cv.clientHeight, c=Math.cos(cam.y), s=Math.sin(cam.y), v=dy/Math.max(.35,Math.sin(cam.p)); const x=Math.max(g.x0,Math.min(g.x0+(g.nx-1)*g.step,cam.t[0]-(dx*c-v*s)*k)), z=Math.max(g.z0,Math.min(g.z0+(g.nz-1)*g.step,cam.t[2]-(dx*s+v*c)*k)); cam.t=[x,g.at(x,z),z]; ask(); };
const ptr=new Map(); let gap=0;
cv.addEventListener('pointerdown',e=>{ if(!G) return; cv.setPointerCapture(e.pointerId); ptr.set(e.pointerId,[e.clientX,e.clientY]); gap=0; if(run) run.hold=true; });
cv.addEventListener('pointermove',e=>{ const o=ptr.get(e.pointerId); if(!o||!G) return; const dx=e.clientX-o[0], dy=e.clientY-o[1]; ptr.set(e.pointerId,[e.clientX,e.clientY]); if(ptr.size>1){ const [a,b]=[...ptr.values()], d=Math.hypot(a[0]-b[0],a[1]-b[1]); if(gap) zoom(gap/d); gap=d; pan(dx/2,dy/2); } else if(e.buttons&2||e.shiftKey) pan(dx,dy); else turn(dx,dy); });
['pointerup','pointercancel'].forEach(n=>cv.addEventListener(n,e=>{ ptr.delete(e.pointerId); gap=0; if(run&&!ptr.size){ run.hold=false; ask(); } }));
cv.addEventListener('contextmenu',e=>e.preventDefault()); cv.addEventListener('wheel',e=>{ if(document.activeElement!=cv&&!e.ctrlKey) return; e.preventDefault(); zoom(Math.exp(Math.max(-200,Math.min(200,e.deltaY*(e.deltaMode?30:1)))*.0012)); },{passive:false});
cv.addEventListener('keydown',e=>{ const a={ArrowLeft:[-14,0],ArrowRight:[14,0],ArrowUp:[0,-14],ArrowDown:[0,14]}[e.key]; if(!G) return; if(a) turn(...a); else if(e.key=='+') zoom(.85); else if(e.key=='-') zoom(1.18); else if(e.key==' ') play(); else return; e.preventDefault(); });
cv.addEventListener('webglcontextlost',e=>{ e.preventDefault(); if(G){ G=null; run=null; wait(TXT.no); } });
new ResizeObserver(ask).observe(cv);
function wait(t,busy){ $('pvw').hidden=!t; $('pvw').innerHTML=t?(busy?'<span class="spin"></span>':'')+`<p>${esc(t)}</p>`:''; }
async function show(src){ if(!start()) return wait(TXT.no); wait(TXT.wait,true);
  try{ const q=await fetch(src); if(!q.ok) throw 0; const r=await q.json(); build3(r); G.low=r.low; cam.y=.9; wait(''); ask(); let on=true, was=0; const stop=()=>{ on=false; }; ['pointerdown','keydown','wheel'].forEach(n=>cv.addEventListener(n,stop,{passive:true,once:true}));
    const slow=t=>{ if(!on||run) return; const v=cv.getBoundingClientRect(); if(v.bottom>0&&v.top<innerHeight&&!document.hidden){ cam.y+=Math.min(.05,(t-(was||t))/1000)*.07; ask(); } was=t; requestAnimationFrame(slow); }; if(!matchMedia('(prefers-reduced-motion:reduce)').matches) requestAnimationFrame(slow);      // turns slowly until somebody touches it
  }catch(e){ wait(TXT.no); } }
return {show,guide,play,jump,speed,info:()=>({tris,run,cam,ready:!!G})};
})();

document.querySelectorAll('input[name=pvm]').forEach(e=>e.addEventListener('change',()=>pv.guide(e.value=='guide')));
document.querySelectorAll('input[name=pvv]').forEach(e=>e.addEventListener('change',()=>pv.speed(+e.value)));
$('pgR').addEventListener('input',e=>pv.jump(e.target.value/1000)); $('pgP').addEventListener('click',()=>pv.play());
box.open=true; pv.show(box.dataset.src);
})();
