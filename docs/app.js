const $=id=>document.getElementById(id),map=$('map'),view=$('view'),panel=$('panel');
let k=1,x=0,y=0,cur=null;
const draw=()=>view.setAttribute('transform',`translate(${x} ${y}) scale(${k})`);
function fit(){const W=map.clientWidth,H=map.clientHeight,L=-70,T=-160,R=1580,B=1560;
  k=Math.min(W/(R-L),(H-60)/(B-T));x=(W-(R-L)*k)/2-L*k;y=(H-60-(B-T)*k)/2-T*k;draw()}
function zoom(f,cx=map.clientWidth/2,cy=map.clientHeight/2){const n=Math.min(5,Math.max(.15,k*f));x=cx-(cx-x)*n/k;y=cy-(cy-y)*n/k;k=n;draw()}
map.addEventListener('wheel',e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*(e.deltaMode?.05:.0015)),e.clientX,e.clientY)},{passive:false});
const pts=new Map();let moved=0,hit=null;
map.addEventListener('pointerdown',e=>{if(!pts.size){moved=0;hit=e.target.closest('[data-f]')}else hit=null;
  pts.set(e.pointerId,[e.clientX,e.clientY]);map.setPointerCapture(e.pointerId);map.classList.add('drag')});
map.addEventListener('pointermove',e=>{const p=pts.get(e.pointerId);if(!p)return;
  const q=[e.clientX,e.clientY],o=[...pts].find(([id])=>id!==e.pointerId);
  moved+=Math.abs(q[0]-p[0])+Math.abs(q[1]-p[1]);
  if(o){const r=o[1],d0=Math.hypot(p[0]-r[0],p[1]-r[1]),d1=Math.hypot(q[0]-r[0],q[1]-r[1]);
    x+=(q[0]-p[0])/2;y+=(q[1]-p[1])/2;if(d0)zoom(d1/d0,(q[0]+r[0])/2,(q[1]+r[1])/2)}
  else{x+=q[0]-p[0];y+=q[1]-p[1]}
  pts.set(e.pointerId,q);draw()});
function up(e){pts.delete(e.pointerId);if(!pts.size){map.classList.remove('drag');if(e.type==='pointerup'&&hit&&moved<8)open_(hit);hit=null}}
map.addEventListener('pointerup',up);map.addEventListener('pointercancel',up);
function open_(g){const f=g.dataset.f,d=F[f];cur=g;showIO(f);
  document.querySelectorAll('.cur').forEach(n=>n.classList.remove('cur'));g.classList.add('cur');
  document.querySelectorAll('.sel').forEach(n=>n.classList.remove('sel'));g.classList.add('sel');
  $('pname').textContent=f;$('pdesc').textContent=d.desc+' · '+d.lines+' lines';
  $('code').innerHTML=d.html||'<span class="c1"># This file is empty. It only marks the folder as a Python package.</span>';
  $('nums').textContent=Array.from({length:d.lines},(_,i)=>i+1).join('\n');
  $('copy').textContent='Copy code';panel.classList.add('open');$('scroll').scrollTo(0,0)}
function close_(){document.querySelectorAll('.cur').forEach(n=>n.classList.remove('cur'));panel.classList.remove('open');if(cur)cur.classList.remove('sel')}
document.addEventListener('keydown',e=>{if(e.key==='Escape')close_();
  if((e.key==='Enter'||e.key===' ')&&e.target.matches('[data-f]')){e.preventDefault();open_(e.target)}});
$('close').onclick=close_;
$('copy').onclick=()=>{const t=F[cur.dataset.f].raw;
  const old=()=>{const a=document.createElement('textarea');a.value=t;document.body.appendChild(a);a.select();document.execCommand('copy');a.remove()};
  (navigator.clipboard?navigator.clipboard.writeText(t).catch(old):Promise.resolve(old())).then(()=>$('copy').textContent='Copied')};
$('in').onclick=()=>zoom(1.25);$('out').onclick=()=>zoom(.8);$('fit').onclick=fit;

// ---- journey ----
const order=Object.keys(T.files).sort((a,b)=>T.files[a].step-T.files[b].step),node=f=>document.querySelector(`[data-f="${f}"]`),NS='http://www.w3.org/2000/svg';
order.forEach(f=>{const d=T.files[f],g=node(f);if(d.status!=='none')g.classList.add(d.status);
  const r=g.querySelector('rect'),b=document.createElementNS(NS,'g');b.setAttribute('class','badge');
  b.innerHTML=`<circle cx="${+r.getAttribute('x')+4}" cy="${+r.getAttribute('y')+4}" r="13"/><text x="${+r.getAttribute('x')+4}" y="${+r.getAttribute('y')+9}">${d.step}</text>`;g.appendChild(b)});
$('thumb').src=T.photo;
const nr=order.filter(f=>T.files[f].status==='ran').length,nn=order.filter(f=>T.files[f].status==='needs').length;
$('stat').textContent=`green = ran (${nr}) · orange dashed = needs Colab (${nn})`;
const esc=s=>String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;');
const block=i=>i.img?`<figure><img src="${i.img}" alt="${esc(i.cap)}" style="width:${i.w||420}px"><figcaption>${esc(i.cap)}</figcaption></figure>`:`<pre>${esc(i.text)}</pre>`;
function showIO(f){const d=T.files[f];$('io').innerHTML=(d.note?`<div class="note">${esc(d.note)}</div>`:'')+
  (d.in.length?'<h3>Input</h3>'+d.in.map(block).join(''):'')+(d.out.length?'<h3>Output</h3>'+d.out.map(block).join(''):'');$('io').scrollTo(0,0)}
function tab(code){$('tco').classList.toggle('on',code);$('tio').classList.toggle('on',!code);$('scroll').hidden=!code;$('io').hidden=code;$('copy').hidden=!code}
$('tio').onclick=()=>tab(false);$('tco').onclick=()=>tab(true);tab(false);
function go(f){const g=node(f);open_(g);const r=g.querySelector('rect'),cx=+r.getAttribute('x')+r.getAttribute('width')/2,cy=+r.getAttribute('y')+r.getAttribute('height')/2;
  const free=map.clientWidth-(panel.offsetWidth<map.clientWidth?panel.offsetWidth:0);k=Math.max(k,.8);x=free/2-cx*k;y=map.clientHeight/2-cy*k;draw()}
let timer=null;const stop=()=>{clearInterval(timer);timer=null;$('play').textContent='▶ Play journey'};
const step=n=>{const i=cur?order.indexOf(cur.dataset.f):-1;go(order[(i+n+order.length)%order.length])};
$('next').onclick=()=>{stop();step(1)};$('prev').onclick=()=>{stop();step(-1)};
$('play').onclick=()=>{if(timer)return stop();tab(false);go(order[0]);$('play').textContent='⏸ Stop';
  timer=setInterval(()=>{if(order.indexOf(cur.dataset.f)===order.length-1)stop();else step(1)},3500)};
$('close').addEventListener('click',stop);
addEventListener('resize',fit);fit();
