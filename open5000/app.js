const $=id=>document.getElementById(id),canvas=$('canvas'),ctx=canvas.getContext('2d',{willReadFrequently:true});
const tile=document.createElement('canvas');tile.width=tile.height=32;
const thumb=tile.getContext('2d',{willReadFrequently:true});

const palette=[['Ink','#202541'],['Blue','#4560ed'],['Red','#f35a65'],['Orange','#ff9446'],['Yellow','#f5c52f'],['Green','#18b284'],['Purple','#a265e5']];
const widths=[7,16,30],format=ms=>[Math.floor(ms/60000),Math.floor(ms/1000)%60].map(n=>String(n).padStart(2,'0')).join(':');
let policy, mode='draw', start=null,ended=false,paused=false,elapsed=0, next=500;
let actions=[],undone=[],active=null,ink=0,size=1,erase=false,changed=true,cached=null;
let example=-1,replay=null,lastScore=null,revision=0,rankedRevision=-1;
const replaySet=DATA.examples;
let target='';
const prompts=createDealer(DATA);
const wordLengths=[...new Set(DATA.words.map(letterCount))].sort((a,b)=>a-b);
const patterns=[...new Set(patternsByWord.values())].sort((a,b)=>a.localeCompare(b,'en',{numeric:true}));
function addHintOptions(select,bank=null){
 const appendGroup=(title,items)=>{
  const group=document.createElement('optgroup');group.label=title;
  for(const hint of items){
   const exact=typeof hint==='string';
   const label=exact?hintLabel(hint):hint+' total';
   group.append(new Option(label+(bank?' ('+bank.filter(w=>matchesHint(w,hint)).length+')':''),exact?'p:'+hint:String(hint)));
  }
  select.append(group);
 };
 appendGroup('One word',patterns.filter(p=>!p.includes('+')));
 appendGroup('Multiple words',patterns.filter(p=>p.includes('+')));
 appendGroup('Any spacing',wordLengths);
}
function readHintOption(value){return value.startsWith('p:')?value.slice(2):Number(value);}
let useHint=true;
const memoryParam=new URLSearchParams(location.search).get('gru');
let useMemory=['1','clip'].includes(memoryParam);
$('memoryKind').value=memoryParam==='clip'?'clip':'timing';
function useVisual(){return useMemory&&$('memoryKind').value==='clip';}
function memoryStatus(){
 $('memorySwitch').setAttribute('aria-checked',String(useMemory));
 $('memoryKind').disabled=!useMemory;
}
function changeMemory(){
 generation++;policy.setTemporal(useMemory?DATA.temporal:null);
 visualModel?.reset();lastScore=null;paintRank();memoryStatus();
 if(useVisual())loadVisual();
 if(!ended&&!paused&&start!==null&&!solved)$('status').textContent='Watching the canvas';
}
$('memorySwitch').onclick=()=>{
 if(saving)return;
 useMemory=!useMemory;changeMemory();
};
$('memoryKind').onchange=changeMemory;
function showHint(){
 const n=lengthHint();
 $('hintSwitch').setAttribute('aria-checked',String(useHint));
 $('hintSwitch').disabled=ended||saving;
 $('blanks').textContent=n?n.split('+').map(k=>'_'.repeat(Number(k))).join(' '):'';
 $('letters').textContent=n?hintLabel(n):useHint?'Pick a word':'Drawing only';
 const count=DATA.words.filter(w=>matchesHint(w,n)&&!policy.isRejected(w)).length;
 $('poolSize').textContent=count.toLocaleString('en-US')+(count===1?' possible answer':' possible answers');
 $('caption').textContent=picking()?(useHint?'The AI sees your drawing and the length of each word.':'The AI gets only your drawing.'):'The clock starts on your first stroke.';
}
$('hintSwitch').onclick=()=>{
 if(saving||ended||mode!=='pick')return;
 useHint=!useHint;
 generation++;resetMemories();lastScore=null;paintRank();memoryStatus();showHint();
 if(target)$('status').textContent=start===null?'Waiting for ink':'Watching the canvas';
};
function picking(){return mode==='pick'&&!target;}
function showChoices(){
 const offers=prompts.deal($('promptPool').value==='all');
 $('choices').replaceChildren(...offers.map(word=>{
  const button=uiButton('Draw '+word,()=>{
    if(!picking())return;
    target=word;
    $('promptPicker').hidden=true;
    document.querySelector('.boardactions').hidden=false;
    $('choices').hidden=true;
    $('introArt').classList.remove('picking');
    $('callout').textContent='Start drawing here';
    $('caption').textContent='The clock starts on your first stroke.';
    $('target').textContent=word;$('prompt').hidden=false;
    showHint();
    $('status').textContent='Waiting for ink';
    $('new').lastChild.textContent='New round';
    $('skip').hidden=false;
    trainingStatus('New round saves and trains locally. Skip discards this drawing.');
    tools();
  });
  const label=document.createElement('strong'),sizeText=document.createElement('small');
  label.textContent=word;if(word.length>10)label.className='longWord';sizeText.textContent=hintLabel(wordPattern(word));button.append(label,sizeText);
  return button;
 }));
}
function uiButton(label,fn){
 const b=document.createElement('button');b.title=label;b.setAttribute('aria-label',label);b.onclick=fn;return b;
}
function tools(){
 $('penBtn').setAttribute('aria-pressed',!erase);$('eraser').setAttribute('aria-pressed',erase);
 [...$('colors').children].forEach((el,i)=>el.setAttribute('aria-pressed',ink===i&&!erase));
 [...$('sizes').children].forEach((el,i)=>el.setAttribute('aria-pressed',size===i));
 canvas.style.cursor=mode==='replay'||picking()||ended?'default':erase?'cell':'crosshair';
 $('undoBtn').disabled=!actions.length||ended;
 $('redoBtn').disabled=!undone.length||ended;
 $('clear').disabled=!actions.length||actions.at(-1).clear||ended;
}
palette.forEach(([name,color],i)=>{
 const b=uiButton(name,()=>{ink=i;erase=false;tools()});
 b.className='color';b.style.setProperty('--tone',color);
 b.innerHTML='<b style="background:'+color+'"><svg class="icon"><use href="#check"/></svg></b>';
 $('colors').append(b);
});
widths.forEach((w,i)=>{
 const b=uiButton(['Fine','Medium','Thick'][i],()=>{size=i;tools()});
 b.className='size';b.innerHTML='<b style="width:'+(6+i*5)+'px;height:'+(6+i*5)+'px"></b>';$('sizes').append(b);
});
$('penBtn').onclick=()=>{erase=false;tools()};$('eraser').onclick=()=>{erase=true;tools()};
function lengthOptions(){
 $('length').replaceChildren(new Option('No hint','0'));
 if(mode==='replay') $('length').add(new Option('Word lengths','1'));
 else if(mode==='draw')addHintOptions($('length'));
}
function lengthHint(){
 if(mode==='pick')return useHint&&target?wordPattern(target):0;
 const hint=readHintOption($('length').value);
 if(mode==='replay')return hint?wordPattern(replay.word):0;
 return hint;
}
function paintRank(list=[]){
 const root=$('bars');root.replaceChildren();
 const hinted=list.length>0 && (!!lengthHint()||policy.spoken.some(g=>g.rejected));
 document.querySelector('.ranking h2').textContent=hinted?'Top of '+list.length.toLocaleString('en-US')+(list.length===1?' match':' matches'):'Top predictions';
 for(let i=0;i<3;i++){
  const item=list[i],rank=document.createElement('div');rank.className='rank';
  rank.innerHTML='<div class="line"><span></span><span></span></div><div class="track"><div></div></div>';
  const p=item?item.score*100:0;
  rank.querySelector('span').textContent=item?item.word:'…';
  if(item)rank.title=hinted?'Share among remaining answers. Across all 5,000: '+(100*item.raw).toFixed(2)+'%':'Share across all 5,000 words';
  rank.querySelector('span:last-child').textContent=item?(p<1?'<1%':Math.round(p)+'%'):'0%';
  rank.querySelector('.track div').style.width=p+'%';root.append(rank);
 }
}
function rejectGuess(g){
 if(ended||!policy.reject(g))return;
 if(lastScore){lastScore=policy.remaining(lastScore);paintRank(lastScore);}
 if(mode==='pick')showHint();
 if(mode==='draw'){
  paintHistory();
  $('status').textContent=policy.spoken.length>=20?'Guess limit reached':'Checking other answers';
 }
}
function paintHistory(){
 const box=$('history');box.replaceChildren();
 if(!policy.spoken.length){
   const p=document.createElement('p');p.textContent=ended?'No guesses this round.':'Guesses will appear here.';box.append(p);
 }
 for(const g of [...policy.spoken].reverse()){
   const row=document.createElement('div');row.className='result';
   const name=document.createElement('strong');name.textContent=g.word;
   const time=document.createElement('small');time.textContent=(g.tentative?'Tentative · ':'')+(g.ms/1000).toFixed(1)+'s';
   row.append(name,time);
   if(g.rejected){
    const tag=document.createElement('span');tag.className='miss';tag.textContent='Ruled out';row.append(tag);
   } else if(mode==='draw'&&!ended){
    const wrong=uiButton('Mark '+g.word+' wrong',()=>rejectGuess(g));wrong.textContent='Wrong';wrong.className='wrong';
    const b=uiButton('Mark '+g.word+' correct',()=>finish(g.word));b.textContent='Got it';row.append(wrong,b);
   } else if(g.word===solved){
    const check=document.createElement('span');check.className='win';check.textContent='Correct';row.append(check);
   }
   box.append(row);
 }
 $('count').textContent=policy.spoken.length+' / 20';
}
let solved='',speed=1;
function finish(answer){
 ended=true;solved=answer;active=null;paused=false;
 $('status').textContent=answer?'Got it!':'Replay complete';
 $('answer').hidden=false;
 $('answer').textContent=mode==='pick'?'Guessed it · '+answer+' in '+(policy.spoken.at(-1).ms/1000).toFixed(1)+'s':mode==='draw'?'Solved · '+answer:(answer?'Guessed it · ':'Answer · ')+replay.word;
 $('length').disabled=true;$('pause').disabled=true;$('hintSwitch').disabled=true;
 paintHistory();tools();
}
function updateInk(reset=false){
 revision++;changed=true;
 if(reset){
  generation++;resetMemories();
  if(lastScore)paintRank();
  lastScore=null;cached=null;memoryStatus();
 }
}
function newRound(nextMode,advance=true,keepHint=false){
 generation++;resetLog();
 const wasHinted=$('length').value!=='0';
 mode=nextMode;start=null;elapsed=0;next=500;ended=paused=false;solved='';active=null;
 actions=[];undone=[];erase=false;lastScore=null;policy=newPolicy(useMemory?DATA.temporal:null);visualModel?.reset();updateInk();memoryStatus();
 ctx.clearRect(0,0,900,600);
 const free=mode!=='replay';
 target='';
 $('pickTab').setAttribute('aria-pressed',mode==='pick');
 $('drawTab').setAttribute('aria-pressed',mode==='draw');$('replayTab').setAttribute('aria-pressed',!free);
 $('prompt').hidden=true;$('target').textContent='';
 $('autoHint').hidden=mode!=='pick';$('manualHint').hidden=mode==='pick';
 $('blanks').textContent='';$('letters').textContent='Pick a word';
 $('choices').hidden=!picking();$('introArt').classList.toggle('picking',picking());
 $('callout').textContent=picking()?'Choose your word':'Start drawing here';
 $('caption').textContent=picking()?'The AI sees your drawing and the length of each word.':'Try a sun, a tree, or a bicycle.';
 if(picking()){showChoices();showHint();}
 $('tools').hidden=$('introArt').hidden=!free;
 $('promptPicker').hidden=!picking();
 document.querySelector('.boardactions').hidden=!free||picking();
 $('transport').hidden=$('replayActions').hidden=free;
 $('answer').hidden=true;$('time').textContent='00:00';
 $('new').lastChild.textContent=picking()?'Shuffle words':free?'New round':'Next replay';
 $('note').textContent=free?'5,000-word model · Runs on this device':'Google Quick, Draw! · '+DATA.examples.length+' examples · Original timing';
 $('title').firstChild.textContent=free?'You draw, ':'Watch the ';
 $('title').querySelector('span').firstChild.textContent=free?'AI guesses':'AI guess';
 $('length').disabled=false;lengthOptions();
 if(!free){
   if(!keepHint)speed=1;
   $('speed').textContent='Speed '+speed+'×';
   if(advance||example<0)example=(example+1)%replaySet.length;
   const ex=replaySet[example],xs=ex.strokes.flatMap(s=>s[0]),ys=ex.strokes.flatMap(s=>s[1]);
   const left=Math.min(...xs),top=Math.min(...ys),w=Math.max(...xs)-left,h=Math.max(...ys)-top;
   const scale=Math.min(690/Math.max(w,1),440/Math.max(h,1));
   replay={word:ex.word,duration:ex.strokes.at(-1)[2].at(-1),width:Math.max(w,h)*scale*.052,
    paths:ex.strokes.map(([x,y,t])=>t.map((ms,i)=>[(x[i]-left-w/2)*scale+450,(y[i]-top-h/2)*scale+300,ms]))};
   $('position').max=replay.duration+2000;$('position').value=0;
   if(keepHint&&wasHinted)$('length').value='1';
   $('pause').disabled=false;$('pause').textContent='Pause';start=performance.now();
 }
 $('status').textContent=picking()?'Waiting for your pick':free?'Waiting for ink':'Watching replay';
 paintRank();paintHistory();tools();
}
function segment(a,b,color,width,deleting){
 ctx.globalCompositeOperation=deleting?'destination-out':'source-over';
 ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=width;ctx.lineJoin=ctx.lineCap='round';
 ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();
 if(a===b){ctx.beginPath();ctx.arc(a[0],a[1],width/2,0,2*Math.PI);ctx.fill();}
 ctx.globalCompositeOperation='source-over';
}
function renderActions(){
 ctx.clearRect(0,0,900,600);
 for(const action of actions){
  if(action.clear){ctx.clearRect(0,0,900,600);continue;}
  action.points.forEach((p,i)=>segment(action.points[i-1]||p,p,action.color,action.width,action.erase));
 }
 updateInk(true);tools();
 $('status').textContent='Watching the canvas';
}
function playInk(ms){
 ctx.clearRect(0,0,900,600);
 for(const path of replay.paths){
  for(let j=0;j<path.length && path[j][2]<=ms;j++){
   segment(path[j-1]||path[j],path[j],palette[0][1],replay.width,false);
  }
 }
 updateInk();
}
function point(e){
 const b=canvas.getBoundingClientRect();
 return [(e.clientX-b.left)*900/b.width,(e.clientY-b.top)*600/b.height];
}
canvas.onpointerdown=e=>{
 if(saving||mode==='replay'||picking()||ended||active||e.button!==0)return;
 e.preventDefault();canvas.setPointerCapture(e.pointerId);
 if(start===null)start=performance.now();
 const p=point(e);p.push(trackTime());
 active={id:e.pointerId,points:[p],color:palette[ink][1],width:widths[size]*(erase?3:1),erase};
 if(mode==='pick'){
  events.push({type:erase?'erase':'pen',ms:p[2],color:active.color,width:active.width,points:active.points});
  if(erase)samples=[];
 }
 actions.push(active);undone=[];
 segment(p,p,active.color,active.width,erase);updateInk(erase);
 $('introArt').hidden=true;

 $('status').textContent=erase?'Erasing…':'Watching the canvas';tools();
};
canvas.onpointermove=e=>{
 if(!active||e.pointerId!==active.id)return;
 const events=e.getCoalescedEvents?.();
 for(const ev of (events?.length?events:[e])){
  const p=point(ev);p.push(trackTime());segment(active.points.at(-1),p,active.color,active.width,active.erase);active.points.push(p);
 }
 updateInk(active.erase);
};
canvas.onpointerup=canvas.onlostpointercapture=canvas.onpointercancel=e=>{
 if(active?.id===e.pointerId){
  if(e.type==='pointerup'){
   const p=point(e),last=active.points.at(-1);
   if(p[0]!==last[0]||p[1]!==last[1]){
    p.push(trackTime());segment(last,p,active.color,active.width,active.erase);
    active.points.push(p);updateInk(active.erase);
   }
  }
  const erased=active.erase;
  active=null;
  if(erased){memoryStatus();$('status').textContent='Checking remaining ink';}
  if(mode==='pick')rememberFrame(inputTile());
 }
};
function recordEdit(type){
 if(mode!=='pick')return;
 events.push({type,ms:trackTime()});samples=[];
}
$('undoBtn').onclick=()=>{if(!active && actions.length){recordEdit('undo');undone.push(actions.pop());renderActions();}};
$('redoBtn').onclick=()=>{if(!active && undone.length){recordEdit('redo');actions.push(undone.pop());renderActions();}};
$('clear').onclick=()=>{if(active)return;recordEdit('clear');actions.push({clear:true});undone=[];renderActions();$('status').textContent='Waiting for ink';};
function inputTile(){
 if(!changed)return cached;
 changed=false;
 return cached=readMask(canvas);
}
function readMask(source){
 const a=source.getContext('2d').getImageData(0,0,900,600).data;
 let x0=900,y0=600,x1=-1,y1=-1;
 for(let y=0,k=3;y<600;y++)for(let x=0;x<900;x++,k+=4){
  if(a[k]>8){if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;}
 }
 const w=x1-x0+1,h=y1-y0+1,extent=Math.max(w,h);
 if(extent<25)return null;
 const scale=28/extent,dw=Math.max(1,Math.round(w*scale)),dh=Math.max(1,Math.round(h*scale));
 thumb.clearRect(0,0,32,32);thumb.imageSmoothingEnabled=true;thumb.imageSmoothingQuality='high';
 thumb.drawImage(source,x0,y0,w,h,Math.floor((32-dw)/2),Math.floor((32-dh)/2),dw,dh);
 const rgba=thumb.getImageData(0,0,32,32).data;
 const x=new Float32Array(1024),bytes=new Uint8Array(1024);
 for(let i=0;i<1024;i++){bytes[i]=rgba[i*4+3];x[i]=bytes[i]/255;}
 return {x,signature:String.fromCharCode(...bytes),mask:largerMask(source,x0,y0,w,h)};
}
async function tick(ms){
 if(tickBusy||visionFailed||active?.erase)return;
 if(!visionLive){$('status').textContent='Loading local model…';return;}
 const tile=inputTile(),len=lengthHint(),key=len?'length':'visual';
 if(!tile){resetMemories();lastScore=null;paintRank();memoryStatus();$('status').textContent='Waiting for more ink';return;}
 if(rankedRevision!==revision || !lastScore){
  rememberFrame(tile);
  const rev=revision,epoch=generation;
  tickBusy=true;
  try{
   const [features,visual]=await Promise.all([extractBoth(tile),useVisual()?loadVisual():null]);
   if(generation!==epoch||ended||saving||paused||document.hidden)return;
   if(visual){
    const correction=visual.update(features.embedding);
    for(let i=0;i<correction.length;i++)features.logits[i]+=correction[i];
   }else if(useVisual()){
    $('memoryKind').value='timing';
    $('note').textContent='Visual memory unavailable. Using timing only.';
   }
   lastScore=policy.remaining(rankWords(classify(features,personal.head),DATA.words,len,features));
   rankedRevision=rev;paintRank(lastScore);
  }catch(error){failVision(error);return;}
  finally{tickBusy=false;}
 }
 const g=policy.observe(ms,tile.signature,lastScore,DATA.decision[key],!!active||(mode!=='replay'&&rankedRevision!==revision));
 memoryStatus();
 if(g){
  if(mode==='pick' && g.word===target){finish(g.word);return;}
  if(mode==='replay' && g.word===replay.word){solved=g.word;$('length').disabled=true;}
  else if(mode!=='draw')rejectGuess(g);
  paintHistory();
 }
 $('status').textContent=solved?'Got it!':policy.spoken.length>=20?'Guess limit reached':policy.pending?'Considering a guess':!lastScore.length?'No matching words':g?.rejected?'Checking other answers':g?'Made a guess':'Watching the canvas';
}
function run(t){
 if(!saving&&start!==null&&!ended&&!paused&&!document.hidden){
  if(mode==='replay'&&!visionLive){start=t;return;}
  elapsed=Math.max(0,(t-start)*(mode==='replay'?speed:1));
  if(mode==='replay'){
    elapsed=Math.min(elapsed,replay.duration+2000);
    if(next<=elapsed&&!solved&&!tickBusy){playInk(next);tick(next);next+=500;}
    playInk(elapsed);$('position').value=elapsed;
    if(elapsed>=replay.duration+2000&&!tickBusy&&(solved||next>elapsed))finish(solved);
  }else if(elapsed>=next){
    tick(next);next=500*(1+Math.floor(elapsed/500));
  }
  $('time').textContent=format(elapsed);
 }
 requestAnimationFrame(run);
}
function togglePause(){
 if(mode!=='replay'||ended)return;paused=!paused;
 if(!paused)start=performance.now()-elapsed/speed;
 $('pause').textContent=paused?'Resume':'Pause';
 $('status').textContent=paused?'Replay paused':solved?'Got it!':'Watching replay';
}
$('pause').onclick=togglePause;
$('speed').onclick=()=>{
 speed=speed===1?2:speed===2 ? 0.5 : 1;
 if(!paused&&!ended)start=performance.now()-elapsed/speed;
 $('speed').textContent='Speed '+speed+'×';
};
$('restart').onclick=()=>newRound('replay',false,true);
$('promptPool').onchange=()=>{if(picking())showChoices();};
$('new').onclick=advanceRound;
$('skip').onclick=()=>{if(!active&&!saving){newRound('pick');trainingStatus('Drawing skipped. No training update.');}};
$('training').onclick=showTraining;
$('pickTab').onclick=()=>{if(mode!=='pick')newRound('pick')};
$('drawTab').onclick=()=>{if(mode!=='draw')newRound('draw')};
$('replayTab').onclick=()=>{if(mode!=='replay')newRound('replay')};
$('length').onchange=()=>{generation++;resetMemories();lastScore=null;paintRank();memoryStatus();if(!solved)$('status').textContent=paused?'Replay paused':start===null?'Waiting for ink':'Watching the canvas';};
document.addEventListener('visibilitychange',()=>{
 if(start===null||ended)return;
 if(document.hidden){generation++;resetMemories();lastScore=null;paintRank();memoryStatus();if(mode==='replay'&&!paused)togglePause();}
 else if(mode!=='replay')start=performance.now()-elapsed;
});
function modal(bank){
 if(mode==='replay'&&!paused&&!ended)togglePause();
 const body=$('body');body.replaceChildren();$('modalTitle').textContent=bank?'Word bank':'How it works';
 function para(text){const p=document.createElement('p');p.textContent=text;body.append(p);}
 if(bank){
  const filters=document.createElement('div');filters.className='bankFilters';
  const query=document.createElement('input');query.type='search';query.placeholder='Search words';
  query.setAttribute('aria-label','Search words');
  const size=document.createElement('select');size.setAttribute('aria-label','Filter by word length');
  const count=document.createElement('p');count.className='bankCount';count.setAttribute('role','status');
  const chips=document.createElement('div');chips.className='chips';
  const only=document.createElement('input');only.type='checkbox';
  const label=document.createElement('label');label.className='onlyEveryday';
  label.append(only,'Everyday prompts only');
  const sorted=[...DATA.words].sort();
  function updateLengths(current){
   size.replaceChildren(new Option('All lengths','0'));
   addHintOptions(size,only.checked?sorted.filter(prompts.has):sorted);
   size.value=typeof current==='string'?'p:'+current:String(current);
  }
  updateLengths(lengthHint());
  function filterBank(){
   const search=query.value.trim().toLowerCase(),n=readHintOption(size.value);
   const words=sorted.filter(w=>(!only.checked||prompts.has(w))&&matchesHint(w,n)&&w.includes(search));
   chips.replaceChildren(...words.map(w=>{const s=document.createElement('span');s.textContent=w;return s;}));
   count.textContent=words.length?words.length.toLocaleString('en-US')+' of '+(only.checked?prompts.size.toLocaleString('en-US'):'5,000')+' words':'No matches. Try another length or spelling.';
  }
  query.oninput=size.onchange=filterBank;
  only.onchange=()=>{updateLengths(readHintOption(size.value));filterBank();};
  filters.append(query,size);body.append(filters,label,count,chips);filterBank();
 }else{
  para('Everyday offers three familiar prompts from different themes. One is always a word the sketch classifier trained on. Choose All 5,000 for the full range. This setting only changes the prompts you see.');
  para('Pick one of three words. The AI sees the drawing and, by default, the length of each word. Turn off Length hint to make all '+DATA.words.length+' words possible. The AI never sees the three choices. The round ends automatically when it gets yours right.');
  para('The local CLIP model compares your sketch with 5,000 English words and phrases. A sketch classifier trained on 331 words adds evidence for familiar shapes. Some new prompts will be difficult. Spaces separate the groups of blanks. Coral reef matches 5 + 4, rain cloud matches 4 + 5, and rainstorm matches a single group of 9. In Free draw you can also select a total with any spacing.');
  para('The AI checks the visible ink about twice a second. Every pen color counts equally. Erasing changes what it sees.');

  para('With GRU memory off, the bars use the current drawing. Timing only follows the leading prediction to decide when to guess for 331 trained words. Other words keep their standard timing rules.');
  para('CLIP + timing also uses recent drawing shapes to adjust the ranking of all 5,000 words. Each changed canvas contributes a 512-number visual description. The memory learns from recorded drawings and stays fixed when you save a round.');
  para('During an erase the AI stops guessing. Erasing, undoing, redoing or clearing resets its short-term memory. It starts again from the ink left on the canvas and keeps the guesses already made.');
  para('Wrong guesses leave the list for this round. Percentages add to 100% across all remaining matches, including those below the top three. You see the top three. Hover over a match to see its original score. These scores show relative support, not the chance the guess is correct.');
  para('The AI checks the leader twice. For the 331 trained words, a second model looks at the score, the lead over second place and the sketch classifier’s support. When the evidence is weak, the AI waits. Other words need at least twice the runner-up score and must pass separate score checks.');
  para('The AI waits at least 1.5 seconds between guesses. After a miss it can try one more well-supported answer on unchanged ink. In Free draw, choose Wrong to rule out a guess or Got it to confirm. Clear keeps ruled-out answers. New round resets them.');
  para('Replay uses held-out sketches with their original timestamps. The first example was selected for demonstration. The answer is used for scoring, plus an optional length hint.');
  para('In Pick a word, New round saves your drawing process in this browser and trains a small personal classifier on the visible shapes. Skip discards the round. Free draw and Replay do not train. Open Training to inspect or export the data. Nothing is uploaded.');
  const a=document.createElement('a');a.href='https://github.com/googlecreativelab/quickdraw-dataset';a.target='_blank';a.rel='noopener noreferrer';a.textContent='Google Quick, Draw!';const p=document.createElement('p');p.append(a,' · CC BY 4.0 · Strokes rescaled for display.');body.append(p);
 }
 $('dialog').showModal();
}
$('words').onclick=()=>modal(true);$('info').onclick=$('how').onclick=()=>modal(false);
$('dismiss').onclick=()=>$('dialog').close();
$('dialog').onclick=e=>{if(e.target!==$('dialog'))return;
 const r=$('dialog').getBoundingClientRect();
 if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)$('dialog').close()};
document.addEventListener('keydown',e=>{
 if(saving||$('dialog').open||e.target.tagName==='SELECT'||mode==='replay'||picking()||ended)return;
 if((e.metaKey||e.ctrlKey)&&e.key.toLowerCase()==='z'){e.preventDefault();$(e.shiftKey?'redoBtn':'undoBtn').click();}
 else if(!e.ctrlKey&&!e.metaKey&&['e','p'].includes(e.key.toLowerCase()))$(e.key.toLowerCase()==='e'?'eraser':'penBtn').click();
});
newRound('pick');startVision();requestAnimationFrame(run);
