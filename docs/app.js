// The flowchart is drawn at once; data.js (code, pictures, results) is loaded right after.
(function(){
const $=id=>document.getElementById(id),P='src/petvision/',D=P+'deep/',FE=P+'features/';
// file -> [plain title, one-line explanation]
const INFO={
 'scripts/run_m1.py':['Start Milestone 1','You run this file. It starts everything below.'],
 [P+'config.py']:['Set up','Folders, the random seed and a timer.'],
 [P+'m1.py']:['The manager','Calls the other files in order and runs the experiments.'],
 [P+'data.py']:['Load the photo','The photo becomes a grid of numbers. Also fixes the TRAIN / VAL / TEST split (training, validation and test).'],
 [P+'preprocess.py']:['Clean the photo','Resize it and even out the contrast.'],
 [FE+'handcrafted.py']:['Run the four hand-written descriptions','Calls the four files below and times them.'],
 [FE+'colour.py']:['Colours','Colour averages and histograms (counts).'],
 [FE+'lbp.py']:['Fine texture','LBP (Local Binary Pattern).'],
 [FE+'glcm.py']:['Grey-level pairs','GLCM (Grey-Level Co-occurrence Matrix).'],
 [FE+'hog.py']:['Edge directions','HOG (Histogram of Oriented Gradients).'],
 [FE+'backbone.py']:['Ready-made network','DeiT-S (Data-efficient image Transformer, small), already trained.'],
 [FE+'bovw.py']:['Visual words','BoVW (Bag of Visual Words): counts small local patterns.'],
 [P+'selection.py']:['Keep the useful numbers','mRMR (minimum Redundancy Maximum Relevance).'],
 [P+'knn.py']:['Vote among neighbours','KNN (K-Nearest Neighbours): the most similar training photos vote.'],
 [P+'metrics.py']:['Score the answers','Accuracy, F1 score and overlap.'],
 [P+'plots.py']:['Draw the figures','Charts and confusion matrices.'],
 'scripts/run_m2.py':['Start Milestone 2','You run this file. It starts the three networks.'],
 [D+'common.py']:['Shared tools','Loading photos and timing the networks.'],
 [D+'classify.py']:['Which breed?','Trains three classifiers, then searches for better settings.'],
 [D+'segment.py']:['Which pixels?','U-Net labels every pixel: pet, background or border.'],
 [D+'instance.py']:['Where is the pet?','Mask R-CNN (Region-based Convolutional Neural Network) boxes and outlines it.'],
 'scripts/make_report.py':['Build the report','Turns the saved results into report files.'],
 'tests/conftest.py':['Test setup','Lets the tests find the code.'],
 'tests/test_core.py':['Check the calculations','Small tests of the code.'],
 [P+'__init__.py']:['petvision package marker','Lets Python import the folder.'],
 [FE+'__init__.py']:['features package marker','Lets Python import the folder.'],
 [D+'__init__.py']:['deep package marker','Lets Python import the folder.']};
const order=[],cards={};
function card(f,start){order.push(f);const n=order.length,[t,d]=INFO[f];
 return `<button class="card${start?' start':''}" data-f="${f}"><span class="h"><i>${n}</i><b>${t}</b></span><span class="d">${d}</span><span class="extra"></span><code>${f.split('/').pop()}</code></button>`}
const row=(...f)=>`<div class="row">${f.map(x=>card(x)).join('')}</div>`;
const stage=(title,text,body,id)=>`<section class="stage"${id?` id="${id}"`:''}><h3>${title}</h3><p>${text}</p>${body}</section>`;
const down=t=>`<div class="down"><span>${t}</span></div>`;
const part=(cls,id,h,p)=>`<div class="part ${cls}" id="${id}"><h2>${h}</h2><p>${p}</p></div>`;
let h=`<h1>How one photo travels through the project</h1><p class="lead">Read from top to bottom. Press any box to see what goes in, what comes out and its code.</p><div class="hero" id="hero">Loading your photo…</div>`;
h+=part('m1','m1','Milestone 1: compare with similar photos','Turn each photo into numbers, then find the training photos with the closest numbers.');
h+=down('');
h+=stage('Step A. Start','These prepare the run.',`<div class="row">${card('scripts/run_m1.py',1)}${card(P+'config.py')}${card(P+'m1.py')}</div>`);
h+=down('the photo file');
h+=stage('Step B. Load and clean','',row(P+'data.py',P+'preprocess.py'));
h+=down('the photo, as numbers');
h+=stage('Step C. Describe the photo, in three different ways','The three ways are separate. None of them feeds another.',
 `<div class="ways"><div class="way"><b>Way 1: written by hand (uses the cleaned photo)</b>${card(FE+'handcrafted.py')}<div class="four">${[FE+'colour.py',FE+'lbp.py',FE+'glcm.py',FE+'hog.py'].map(x=>card(x)).join('')}</div></div><div class="way"><b>Way 2: a trained network</b>${card(FE+'backbone.py')}</div><div class="way"><b>Way 3: visual words</b>${card(FE+'bovw.py')}</div></div>`);
h+=down('lists of numbers (features)');
h+=stage('Step D. Choose and decide','',row(P+'selection.py',P+'knn.py'));
h+=down('the breed guess');
h+=stage('Step E. Score and draw','',row(P+'metrics.py',P+'plots.py'));
h+=part('m2','m2','Milestone 2: train neural networks','The same data, but the networks learn from the pictures themselves.');
h+=down('');
h+=stage('Step F. Start','',`<div class="row">${card('scripts/run_m2.py',1)}${card(D+'common.py')}</div>`);
h+=down('the resized photo');
h+=stage('Step G. Three separate jobs','Each network answers a different question.',row(D+'classify.py',D+'segment.py',D+'instance.py'));
h+=part('m3','extra','Report and tests','These work on saved results or check the code. They do not process your photo.');
h+=down('');
h+=`<div class="row">${['scripts/make_report.py','tests/conftest.py','tests/test_core.py'].map(x=>card(x)).join('')}</div>`;
h+=`<details><summary>Three empty marker files (needed by Python, they do no work)</summary>${row(P+'__init__.py',FE+'__init__.py',D+'__init__.py')}</details>`;
$('top').innerHTML=h;
document.querySelectorAll('.card').forEach(c=>{cards[c.dataset.f]=c;c.onclick=()=>open_(c.dataset.f)});

let F=null,T=null,cur=null,size=1;
const esc=s=>String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');
const block=i=>i.img?`<figure><img src="${i.img}" alt="${esc(i.cap)}" style="width:${i.w||420}px"><figcaption>${esc(i.cap)}</figcaption></figure>`:`<pre>${esc(i.text)}</pre>`;
function open_(f){if(!F)return;const d=F[f],t=T.files[f],n=order.indexOf(f);
 if(cur)cards[cur].classList.remove('cur');cur=f;cards[f].classList.add('cur');
 $('pname').textContent=(n+1)+'. '+INFO[f][0];$('pdesc').textContent=f+' · '+d.lines+' lines';
 $('io').innerHTML=(t.note?`<div class="note">${esc(t.note)}</div>`:'')+(t.in.length?'<h3>Input</h3>'+t.in.map(block).join(''):'')+(t.out.length?'<h3>Output</h3>'+t.out.map(block).join(''):'');
 $('code').innerHTML=d.html||'<span class="c1"># This file is empty. It only marks the folder as a Python package.</span>';
 $('nums').textContent=Array.from({length:d.lines},(_,i)=>i+1).join('\n');
 $('copy').textContent='Copy code';$('panel').classList.add('open');$('io').scrollTop=0;$('scroll').scrollTo(0,0)}
function close_(){$('panel').classList.remove('open');if(cur){cards[cur].classList.remove('cur');cards[cur].focus({preventScroll:true})}}
function step(k){const f=order[(order.indexOf(cur)+k+order.length)%order.length];const d=cards[f].closest('details');if(d)d.open=true;open_(f);cards[f].scrollIntoView({block:'center'})}
function tab(code){$('tco').classList.toggle('on',code);$('tio').classList.toggle('on',!code);$('scroll').hidden=!code;$('io').hidden=code;$('copy').hidden=!code}
$('tio').onclick=()=>tab(false);$('tco').onclick=()=>tab(true);$('close').onclick=close_;$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1);tab(false);
$('copy').onclick=()=>{const t=F[cur].raw,old=()=>{const a=document.createElement('textarea');a.value=t;document.body.appendChild(a);a.select();document.execCommand('copy');a.remove()};
 (navigator.clipboard?navigator.clipboard.writeText(t).catch(old):Promise.resolve(old())).then(()=>$('copy').textContent='Copied')};
document.addEventListener('keydown',e=>{if(e.key==='Escape')close_()});
const zoom=f=>{size=Math.min(1.6,Math.max(.7,size*f));$('top').style.zoom=size};
$('in').onclick=()=>zoom(1.15);$('out').onclick=()=>zoom(1/1.15);

function fill(){
 order.forEach(f=>{const t=T.files[f];if(!t)return;const box=cards[f].querySelector('.extra'),img=t.out.find(i=>i.img);
  let x=img?`<img src="${img.img}" alt="${esc(img.cap)}">`:'';
  const vote=f===P+'knn.py'&&t.out.map(i=>i.text||'').join(' ').match(/VOTE RESULT:\s*(.+)/);
  if(vote)x+=`<span class="res">Answer: ${esc(vote[1].trim())}</span>`;
  const best=f===D+'classify.py'&&t.out.map(i=>i.text||'').join('\n').match(/convnext_tiny \(after search\)\s+(.+?)\s+([\d.]+%)/);
  if(best)x+=`<span class="res">Answer: ${esc(best[1])} (${best[2]} sure)</span>`;
  if(t.status==='needs')x+='<span class="warn">Not run yet: needs Colab</span>';
  box.innerHTML=x;box.style.display='contents'});
 const all=f=>T.files[f]?T.files[f].out.map(i=>i.text||'').join('\n'):'';
 const near=all(P+'knn.py').match(/VOTE RESULT:\s*(.+)/),net=all(D+'classify.py').match(/convnext_tiny \(after search\)\s+(.+?)\s+([\d.]+%)/);
 $('hero').innerHTML=`<img src="${T.photo}" alt="the photo being tested"><div><small>Your photo</small></div>`
  +(near?`<div><small>Milestone 1 (nearest neighbours) says</small><strong>${esc(near[1].trim())}</strong></div>`:'')
  +(net?`<div><small>Milestone 2 (best tuned network) says</small><strong>${esc(net[1])}</strong><small>${net[2]} sure</small></div>`:'')}
const s=document.createElement('script');s.src='data.js?v=bf67d7b7';
s.onload=()=>{F=window.PAGE.F;T=window.PAGE.T;fill()};
s.onerror=()=>{$('hero').textContent='Could not load. Refresh the page.'};document.body.appendChild(s);
})();
