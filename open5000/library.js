// A round keeps its original event stream even when an edit removes a stroke.
// Each pen point is [x, y, elapsed milliseconds]. Undo and redo refer to the
// action stack, just as in the editor. Only the canvas mask trains the CNN head.
let events=[], samples=[], personal={count:0}, saving=false, saveLock=false, storage=null;
function trainingStatus(text,kind=''){
 $('note').textContent=text;$('note').className=kind;
}
function refreshCount(){ $('trained').textContent=String(personal.count); }
const ready=openTraining().then(async db=>{
 storage=db;
 personal=await readTraining(db);
 refreshCount();
}).catch(()=>{
 storage=null;
 $('trained').textContent='!';
 trainingStatus('Storage unavailable. Allow site storage in a regular browser tab.','failure');
});
function trackTime(){
 return start===null?0:Math.max(0,Math.round(ended?elapsed:performance.now()-start));
}
function rememberFrame(frame){
 if(mode!=='pick'||!target||!frame || frame.signature===samples.at(-1)?.signature)return;
 samples.push({signature:frame.signature,x:frame.x,mask:frame.mask,ms:trackTime()});
 // The raw stroke stream remains complete. Keep only a bounded set of candidates.
 if(samples.length>48)samples=samples.filter((v,i)=>i%2===0);
}
function chooseSamples(){
 const chosen=new Set();
 for(const f of [.6,.8,1])chosen.add(samples[Math.floor(f*(samples.length-1))]);
 return [...chosen];
}
function resetLog(){
 events=[];samples=[];
 $('skip').hidden=true;
 $('note').className='';
}
function hasDrawing(){
 const lastClear=actions.findLastIndex(a=>a.clear);
 return actions.slice(lastClear+1).some(a=>!a.erase&&a.points.length>1&&
   a.points.some(p=>Math.hypot(p[0]-a.points[0][0],p[1]-a.points[0][1])>=6));
}
function lockRound(value){
 saving=value;
 for(const id of ['new','hintSwitch','pickTab','drawTab','replayTab','skip','training','words','info','how'])$(id).disabled=value;
 $('tools').inert=value;document.querySelector('.boardactions').inert=value;
}
async function advanceRound(){
 if(saving||active||saveLock)return;
 if(mode!=='pick'||!target){newRound(mode,true,mode==='replay');return;}
 const final=inputTile();
 if(!final||!hasDrawing()){
   newRound('pick');
   trainingStatus('No usable drawing. Training skipped.');
   return;
 }
 generation++;lockRound(true);
 const word=target,label=DATA.words.indexOf(word);
 try{
   rememberFrame(final);
   const chosen=chooseSamples();
   const record={schema:'sketch-lab-ink/1',word,hintAtSave:lengthHint()?letterCount(word):0,patternAtSave:lengthHint()||null,width:canvas.width,height:canvas.height,
     savedAt:new Date().toISOString(),duration_ms:Math.max(trackTime(),chosen.at(-1).ms),
     events,guesses:policy.spoken.map(g=>({...g})),solved:solved===word,
     samples:chosen.map(s=>({ms:s.ms,mask:btoa(s.signature)}))};
   trainingStatus('Saving and training…');
   await ready;
   if(!storage)throw Error('Storage unavailable');
   const examples=await Promise.all(chosen.map(extractBoth));
   personal=await commitTraining(storage,record,examples,label);
   refreshCount();
   newRound('pick');
   // A second click in a double-click must not immediately shuffle the new deal.
   saveLock=true;setTimeout(()=>{saveLock=false;},350);
   trainingStatus('Saved “'+word+'” and trained on '+chosen.length+(chosen.length===1?' stage':' stages')+' · '+personal.count+' total','success');
 }catch(error){
   trainingStatus(visionFailed?'Could not train. Reload the local model before trying again.':'Not saved. Check browser storage and retry New round.','failure');
   console.error('Training failed',error);
 }finally{lockRound(false);}
}
function downloadRecords(records){
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob(records.map(r=>JSON.stringify(r)+'\n'),{type:'application/x-ndjson'}));
 a.download='sketch-lab-training-'+Date.now()+'.jsonl';a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),60000);
}
function thumbnail(parent,row){
 if(row.still){
  const image=document.createElement('img');image.alt='Saved '+row.word;
  image.src=row.still;parent.append(image);return;
 }
 const preview=document.createElement('canvas');
 preview.width=180;preview.height=120;preview.setAttribute('aria-label','Saved '+row.word);
 parent.append(preview);
 const g=preview.getContext('2d'),done=[],redo=[];
 for(const ev of row.events){
  if(ev.type==='undo'){if(done.length)redo.push(done.pop());}
  else if(ev.type==='redo'){if(redo.length)done.push(redo.pop());}
  else{done.push(ev);redo.length=0;}
 }
 g.scale(.2,.2);g.lineCap=g.lineJoin='round';
 for(const ev of done){
   if(ev.type==='clear'){g.clearRect(0,0,900,600);continue;}
   g.globalCompositeOperation=ev.type==='erase'?'destination-out':'source-over';
   g.lineWidth=ev.width;g.strokeStyle=g.fillStyle=ev.color;
   const [[x,y]]=ev.points;
   g.beginPath();g.arc(x,y,ev.width/2,0,Math.PI*2);g.fill();
   g.beginPath();g.moveTo(x,y);
   for(const [a,b] of ev.points)g.lineTo(a,b);
   g.stroke();
 }
}
async function showTraining(){
 if(mode==='replay'&&!paused&&!ended)togglePause();
 const body=$('body');body.replaceChildren();$('modalTitle').textContent='Your training';
 const panel=document.createElement('div');body.append(panel);
 $('dialog').showModal();
 const add=(root,tag,text,cls='')=>{
  const el=document.createElement(tag);el.textContent=text;el.className=cls;root.append(el);return el;
 };
 try{
  await ready;
  if(!storage)throw Error('Unavailable');
  const rows=await getDrawings(storage,12);
  const line=add(panel,'div','','training-summary');
  add(line,'strong',personal.count+' saved drawing'+(personal.count===1?'':'s'));
  const download=add(line,'button','Export JSONL');download.disabled=!rows.length;
  download.onclick=async()=>{
    download.disabled=true;
    try{downloadRecords(await getDrawings(storage));}
    catch{add(panel,'p','Export failed. Try again after refreshing the tab.');}
    finally{download.disabled=false;}
  };
  add(panel,'p','Choose a word, draw it, then click New round to teach the AI. Skip discards the round. Data stays in this browser. Export a copy before clearing site data.','explain');
  addStillForm(panel);
  if(rows.length){
   add(panel,'p','Recent drawings show the selected word’s score across all 5,000 words on the same final sketch before and after training, without length filtering. These scores measure learning on that sketch, not accuracy on new drawings.','explain');
   for(const r of rows){
    const item=add(panel,'div','','lesson');thumbnail(item,r);
    const text=add(item,'div','');
    add(text,'strong',r.word);
    const count=r.events.filter(e=>e.type==='pen').length;
    add(text,'small',r.still?'Imported image · Final sketch only':count+' stroke'+(count===1?'':'s')+' · '+(r.duration_ms/1000).toFixed(1)+' s · '+(r.solved?'Guessed':'Missed'));
    const pct=x=>x<.00001?'<0.001%':(x*100).toFixed(x<.01?3:1)+'%';
    add(text,'small','Score '+pct(r.scores.length.before)+' to '+pct(r.scores.length.after));
   }
  }
 }catch{add(panel,'p','Training storage is unavailable in this browser. Allow site storage in a regular tab.');}
}

// Older tabs have no event log. Keep an imported final image as a still,
// without inventing a drawing order, timing or guess history.
function addStillForm(panel){
 const details=document.createElement('details');
 details.className='stillForm';
 details.innerHTML='<summary>Add an earlier sketch</summary><p>Use a cropped PNG or JPEG on a white background. This trains on one image with no stroke timings.</p><label>Drawing label<select></select></label><label>Choose a picture<input type="file" accept="image/png,image/jpeg"></label><label>Or paste a local image data URL<input type="text" autocomplete="off" placeholder="data:image/…"></label><canvas width="900" height="600" hidden></canvas><span role="status"></span><button class="primary" disabled>Save and train</button>';
 panel.append(details);
 const pic=details.querySelector('canvas'),g=pic.getContext('2d',{willReadFrequently:true});
 const submit=details.querySelector('button'),msg=details.querySelector('span');
 const select=details.querySelector('select'),[file,paste]=details.querySelectorAll('input');
 select.add(new Option('Choose a word',''));
 for(const w of [...DATA.words].sort()) select.add(new Option(w,w));
 let frame=null,job=0;
 const ready=()=>submit.disabled=!frame||!select.value;
 select.onchange=ready;
 async function preview(src){
  const token=++job;
  frame=null;msg.textContent='';pic.hidden=true;ready();
  try{
   if(src.length>8000000||!/^data:image\/(png|jpeg);base64,/i.test(src))throw Error();
   const image=new Image();image.src=src;await image.decode();if(token!==job)return;
   const scale=Math.min(900/image.naturalWidth,600/image.naturalHeight);
   const w=image.naturalWidth*scale,h=image.naturalHeight*scale;
   g.fillStyle='white';g.fillRect(0,0,900,600);g.drawImage(image,(900-w)/2,(600-h)/2,w,h);
   const rgb=g.getImageData(0,0,900,600);
   for(let i=0;i<rgb.data.length;i+=4){
    const darkness=255-Math.min(rgb.data[i],rgb.data[i+1],rgb.data[i+2]);
    rgb.data[i+3]=darkness<68?0:Math.min(255,(darkness-68)*2.2);
   }
   g.putImageData(rgb,0,0);frame=readMask(pic);
   if(!frame)throw Error();
   pic.hidden=false;ready();
  }catch{if(token===job)msg.textContent='Use a small, nonempty PNG or JPEG on white.';}
 }
 file.onchange=()=>{
  if(!file.files.length)return;
  paste.value='';const r=new FileReader();r.onload=()=>preview(r.result);r.readAsDataURL(file.files[0]);
 };
 paste.oninput=()=>{file.value='';preview(paste.value.trim());};
 submit.onclick=async()=>{
  if(!frame||!select.value||submit.disabled)return;
  submit.disabled=select.disabled=file.disabled=paste.disabled=true;
  const word=select.value;
  try{
   const row={schema:'sketch-lab-ink/1',word,width:900,height:600,savedAt:new Date().toISOString(),
     still:pic.toDataURL('image/png'),duration_ms:null,events:[],guesses:[],solved:null,
     samples:[{ms:null,mask:btoa(frame.signature)}]};
   const examples=[await extractBoth(frame)];
   personal=await commitTraining(storage,row,examples,DATA.words.indexOf(word));
   refreshCount();generation++;lastScore=null;resetMemories();paintRank();
   trainingStatus('Saved “'+word+'” and trained on the final image.','success');
   if($('dialog').open)$('dialog').close();
  }catch{
   submit.disabled=select.disabled=file.disabled=paste.disabled=false;
   msg.textContent='Could not save this sketch. Check browser storage and retry.';
  }
 };
}
