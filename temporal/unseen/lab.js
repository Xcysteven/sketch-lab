const $=id=>document.getElementById(id),canvas=$('canvas'),ctx=canvas.getContext('2d',{willReadFrequently:true});
const tile=document.createElement('canvas');tile.width=tile.height=32;
const thumb=tile.getContext('2d',{willReadFrequently:true}),letterCount=w=>w.replaceAll(' ','').length;
const arms=['CLIP alone','GRU · 5 per word','GRU · 50 per word'].map((name,i)=>{
 const box=document.createElement('div');box.className='arm';box.style.setProperty('--color',['#60718e','#bd6517','#5145df'][i]);
 box.innerHTML='<header></header><div class="line"><strong></strong><span></span></div><small></small>';
 box.querySelector('header').textContent=name;$('models').append(box);
 return {box,leader:box.querySelector('strong'),score:box.querySelector('span'),detail:box.querySelector('small')};
});
let epoch=0,group=0,worker=null,loaded=false,modelsReady=false,job=null,id=0,target='',offers=[],playing=false,
    start=null,elapsed=0,next=500,paused=false,done=false,speed=1,path=[],duration=0,revision=0,previous=-1,
    pen=null,erasing=false,actions=[],redo=[],dirty=true,frame=null;
const asset=name=>'open/'+name+'?v='+DATA.versions[name];
function resetState(full=false){
 epoch++;previous=-1;dirty=true;
 for(const a of arms){
  if(full){a.solved=false;a.policy=newPolicy();}
  if(a.solved)continue;
  a.policy.reset();a.memory?.reset();a.ranking=null;
  render(a);
 }
}
function render(a){
 const g=a.policy.spoken,best=a.ranking?.[0];
 a.box.classList.toggle('solved',a.solved);
 a.leader.textContent=a.solved?target:best?best.word:'…';
 a.score.textContent=a.solved?'✓ '+(g.at(-1).ms/1000).toFixed(1)+' s':best?(best.score<.01?'<1%':Math.round(100*best.score)+'%'):'';
 a.detail.textContent=a.solved?'Correct on guess '+g.length:g.length?'Guessed '+g.map(x=>x.word).join(', '):done?'No guesses':'No guesses yet';
}
function updateLabStatus(){
 $('status').textContent=!loaded||!modelsReady?'Loading local models…':!target?'Choose a held-out word':done?'Round complete':paused?'Paused':pen?.erase?'Erasing…':start===null?'Waiting for ink':playing?'Following the replay':'Watching the canvas';
}
function tools(){
 const lock=playing||done||!target;
 canvas.style.cursor=lock?'default':erasing?'cell':'crosshair';
 $('undoBtn').disabled=lock||!actions.length;$('redoBtn').disabled=lock||!redo.length;
 $('clear').disabled=lock||!actions.length||!!actions.at(-1)?.clear;
 $('penBtn').setAttribute('aria-pressed',String(!erasing));$('eraser').setAttribute('aria-pressed',String(erasing));
 $('penBtn').disabled=$('eraser').disabled=lock;
 $('playSample').disabled=!target||!modelsReady||!loaded||!!pen||start!==null;
 $('hint').disabled=start!==null;
 $('fold').disabled=!!target;
 $('tools').hidden=playing;
 $('introArt').hidden=!!target&&start!==null;
 document.querySelector('.boardactions').hidden=playing;$('transport').hidden=$('replayActions').hidden=!playing;
 $('pause').disabled=done;$('pause').textContent=paused?'Resume':'Pause';
 $('new').lastChild.textContent=target?'New round':'Shuffle words';
}
function hint(){
 const len=$('hint').checked&&target?wordPattern(target):0;
 const count=len?DATA.words.filter(w=>matchesHint(w,len)).length:DATA.words.length;
 $('note').textContent='Group '+(group+1)+' · '+DATA.folds[group].length+' held-out words · '+(len?hintLabel(len)+' · ':'')+count.toLocaleString('en-US')+(count===1?' starting candidate':' starting candidates')+' · No saving';
 $('caption').textContent=target?'Draw here or play a recording.':'Both GRUs held these words out of training.';
}
function begin(word=''){
 target=word;start=null;elapsed=0;next=500;playing=paused=done=erasing=false;pen=null;actions=[];redo=[];path=[];
 ctx.clearRect(0,0,900,600);revision++;resetState(true);
 $('time').textContent='00:00';$('target').textContent=word;$('prompt').hidden=!word;
 $('introArt').classList.toggle('picking',!word);$('choices').hidden=!!word;
 $('callout').textContent=word?'Draw '+word:'Choose your word';
 if(!word){
  const pool=DATA.folds[group].filter(w=>!offers.includes(w));
  offers=Array.from({length:3},()=>pool.splice(Math.floor(Math.random()*pool.length),1)[0]);
  $('choices').replaceChildren(...offers.map(w=>{
   const b=document.createElement('button'),name=document.createElement('strong'),n=document.createElement('small');
   name.textContent=w;if(w.length>10)name.className='long';
   n.textContent=hintLabel(wordPattern(w));b.append(name,n);b.onclick=()=>begin(w);return b;
  }));
 }
 hint();tools();updateLabStatus();
}
function fail(){
 loaded=false;job=null;tools();$('status').textContent='Could not load models. Reload to retry.';
}
async function loadGroup(){
 group=Number($('fold').value);loaded=modelsReady=false;worker?.terminate();job=null;
 const g=group,bias='fold-'+g+'.bias';begin();
 try{
  const task=worker=new Worker('open/heldout-worker.js?bias='+encodeURIComponent(bias+'?v='+DATA.versions[bias]));
  task.onerror=()=>{if(task===worker)fail();};
  task.onmessage=({data})=>{
   if(task!==worker)return;
   if(data.error){fail();return;}
   if(data.ready){loaded=true;tools();updateLabStatus();return;}
   if(data.id!==job?.id)return;
   const current=job;job=null;
   if(current.epoch!==epoch||done||pen?.erase)return;
   const {scores,embedding}=data;
   for(const a of arms){
    if(a.solved)continue;
    const d=a.memory?.update(embedding);
    const z=scores.map((x,i)=>Math.fround(x/.85)+(d?d[i]:0));
    a.ranking=a.policy.remaining(rankWords(softmaxVector(z),DATA.words,current.length));
   }
   previous=current.rev;decide(current.ms,current.frame);
  };
  const weights=await Promise.all([5,50].map(async n=>{
   const response=await fetch(asset('fold-'+g+'-'+n+'.bin'));
   if(!response.ok)throw Error('weights');
   return visualMemory(new Float32Array(await response.arrayBuffer()));
  }));
  if(task!==worker)return;
  arms[1].memory=weights[0];arms[2].memory=weights[1];modelsReady=true;tools();updateLabStatus();
 }catch{if(g===group)fail();}
}
function decide(ms,f){
 const rule=DATA.decision[$('hint').checked?'length':'visual'];
 for(const a of arms){
  if(a.solved||!a.ranking)continue;
  const g=a.policy.observe(ms,f.signature,a.ranking,rule,!!pen||(!playing&&previous!==revision));
  if(g?.word===target)a.solved=true;
  else if(g){a.policy.reject(g);a.ranking=a.policy.remaining(a.ranking);}
  render(a);
 }
 if(arms.every(a=>a.solved)&&!playing){done=true;tools();}
 updateLabStatus();
}
function check(ms){
 if(job||!modelsReady||!loaded||pen?.erase||done)return;
 if(dirty){frame=readMask(canvas);dirty=false;}
 if(!frame){resetState();return;}
 if(previous===revision){decide(ms,frame);return;}
 job={epoch,id:++id,rev:revision,frame,ms,length:$('hint').checked&&target?wordPattern(target):0};
 worker.postMessage({id,mask:frame.mask});
}
function redraw(){
 ctx.clearRect(0,0,900,600);
 for(const a of actions){
  if(a.clear){ctx.clearRect(0,0,900,600);continue;}
  a.pts.forEach((p,i)=>segment(a.pts[i-1]||p,p,'#202541',a.width,a.erase));
 }
 revision++;resetState();tools();updateLabStatus();
}
function move(e){
 const p=point(e);segment(pen.pts.at(-1)||p,p,'#202541',pen.width,pen.erase);pen.pts.push(p);revision++;dirty=true;
}
canvas.onpointerdown=e=>{
 if(!target||playing||done||pen||e.button!==0||!modelsReady||!loaded)return;
 e.preventDefault();canvas.setPointerCapture(e.pointerId);
 if(start===null)start=performance.now();
 pen={pts:[],width:erasing?54:16,erase:erasing,id:e.pointerId};actions.push(pen);redo=[];
 if(erasing)resetState();
 move(e);tools();updateLabStatus();
};
canvas.onpointermove=e=>{if(pen?.id===e.pointerId)move(e);};
canvas.onpointerup=canvas.onpointercancel=canvas.onlostpointercapture=e=>{
 if(pen?.id!==e.pointerId)return;
 if(e.type==='pointerup')move(e);
 pen=null;tools();updateLabStatus();
};
$('penBtn').onclick=()=>{erasing=false;tools();};$('eraser').onclick=()=>{erasing=true;tools();};
$('undoBtn').onclick=()=>{if(!pen&&actions.length){redo.push(actions.pop());redraw();}};
$('redoBtn').onclick=()=>{if(!pen&&redo.length){actions.push(redo.pop());redraw();}};
$('clear').onclick=()=>{if(!pen){actions.push({clear:true});redo=[];redraw();}};
$('colors').remove();$('sizes').remove();$('tools').querySelectorAll('.sep').forEach(el=>el.remove());
const replayButton=document.createElement('button');replayButton.id='playSample';replayButton.textContent='Play recording';$('tools').append(replayButton);
let recordings;
async function replay(){
 const word=target,token=epoch;
 if(!playing&&start!==null)return;
 try{
  recordings??=await (await fetch('open/heldout-drawings.json')).json();
  if(epoch!==token||word!==target||(!playing&&start!==null))return;
  const strokes=recordings[word];
  begin(word);playing=true;start=performance.now();
  const x=strokes.flatMap(s=>s[0]),y=strokes.flatMap(s=>s[1]),cx=(Math.max(...x)+Math.min(...x))/2,cy=(Math.max(...y)+Math.min(...y))/2;
  const scale=Math.min(690/Math.max(1,Math.max(...x)-Math.min(...x)),440/Math.max(1,Math.max(...y)-Math.min(...y)));
  path=strokes.map(([a,b,t])=>t.map((ms,i)=>[(a[i]-cx)*scale+450,(b[i]-cy)*scale+300,ms]));
  duration=path.at(-1).at(-1)[2]+2000;$('position').max=duration;
  tools();updateLabStatus();
 }catch{$('status').textContent='Recording unavailable';}
}
function show(ms){
 ctx.clearRect(0,0,900,600);
 for(const pts of path)for(let j=0;j<pts.length&&pts[j][2]<=ms;j++)segment(pts[j-1]||pts[j],pts[j],'#202541',16,false);
 revision++;dirty=true;
}
function loop(t){
 if(start!==null&&!paused&&!done&&!document.hidden){
  elapsed=Math.max(0,(t-start)*(playing?speed:1));
  if(playing){
   elapsed=Math.min(elapsed,duration);
   if(next<=elapsed&&!job){show(next);check(next);next+=500;}
   show(elapsed);$('position').value=elapsed;
   if(elapsed>=duration&&next>duration&&!job){done=true;arms.forEach(render);tools();updateLabStatus();}
  }else if(elapsed>=next){check(next);next=500*(1+Math.floor(elapsed/500));}
  $('time').textContent=[Math.floor(elapsed/60000),Math.floor(elapsed/1000)%60].map(n=>String(n).padStart(2,'0')).join(':');
 }
 requestAnimationFrame(loop);
}
$('playSample').onclick=$('restart').onclick=replay;
$('pause').onclick=()=>{paused=!paused;start=performance.now()-elapsed/speed;tools();updateLabStatus();};
$('speed').onclick=()=>{speed=speed===1?2:1;start=performance.now()-elapsed/speed;$('speed').textContent='Speed '+speed+'×';};
$('new').onclick=()=>begin();$('hint').onchange=hint;
$('fold').replaceChildren(...DATA.folds.map((_,i)=>new Option(String(i+1),String(i))));
$('fold').onchange=loadGroup;
$('how').onclick=()=>$('dialog').showModal();$('dismiss').onclick=()=>$('dialog').close();
document.addEventListener('visibilitychange',()=>{if(!document.hidden&&start!==null)start=performance.now()-elapsed/(playing?speed:1);});
loadGroup();requestAnimationFrame(loop);
