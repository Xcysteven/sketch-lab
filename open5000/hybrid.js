// The worker receives only the visible ink. The prompt and the offers stay here.
const letterCount=w=>w.replaceAll(' ','').length;
const fallback=loadModel(DATA.rules.visual);
const pendingVision=new Map();
let vision,serial=0,visionLive=false,visionFailed=false,tickBusy=false,generation=0;
let modelReadyResolve;
const modelReady=new Promise(resolve=>modelReadyResolve=resolve);
function failVision(reason){
 console.error('Local vision model',reason);
 visionFailed=true;visionLive=false;modelReadyResolve(false);
 for(const entry of pendingVision.values())entry.reject(Error('Vision unavailable'));
 pendingVision.clear();
 $('status').textContent='Vision unavailable';
 $('note').innerHTML='Could not load the full model. Reload or try <a href="classic.html">250-word offline mode</a>.';
}
function startVision(){
 try{
  if(location.protocol==='file:'){failVision('Open via local server');return;}
  $('note').textContent='Loading the 5,000-word model (about 110 MB on first visit)…';
  vision=new Worker('open/vision-worker.js?v='+DATA.version+'-embedding1');
  vision.onerror=failVision;
  vision.onmessage=({data})=>{
   if(data.error){failVision(data.error);return;}
   if(data.ready){
    visionLive=true;modelReadyResolve(true);
    if($('note').textContent.startsWith('Loading'))$('note').textContent='5,000-word model · Runs on this device';
    return;
   }
   const job=pendingVision.get(data.id);
   if(job){pendingVision.delete(data.id);job.resolve(data);}
  };
 }catch(e){failVision(e);}
}
async function visualScores(mask){
 if(!await modelReady)throw Error('No vision model');
 return new Promise((resolve,reject)=>{
  const id=++serial;
  pendingVision.set(id,{resolve,reject});
  vision.postMessage({id,mask});
 });
}
function softmaxVector(logits){
 const peak=Math.max(...logits);
 const exp=Array.from(logits,x=>Math.exp(x-peak));
 const total=exp.reduce((a,b)=>a+b,0);
 return exp.map(v=>v/total);
}
async function extractBoth(frame){
 const cnn=fallback.extract(frame.x);
 const {scores:dots,embedding}=await visualScores(frame.mask);
 const prior=softmaxVector(cnn.logits);
 const shape=new Float32Array(dots.length);
 for(let i=0;i<prior.length;i++){
  const row=DATA.rules.visual.indices[i];
  shape[row]=prior[i];
  dots[row]+=DATA.decision.strength*Math.log1p(20*prior[i]);
 }
 for(let i=0;i<dots.length;i++)dots[i]/=.85;
 return {logits:dots,embedding,vector:cnn.vector,shape,peak:Math.max(...prior)};
}
const largeCanvas=document.createElement('canvas');
largeCanvas.width=largeCanvas.height=224;
const largeCtx=largeCanvas.getContext('2d',{willReadFrequently:true});
function largerMask(source,x,y,w,h){
 const scale=188/Math.max(w,h);
 largeCtx.clearRect(0,0,224,224);
 largeCtx.imageSmoothingEnabled=true;largeCtx.imageSmoothingQuality='high';
 largeCtx.drawImage(source,x,y,w,h,(224-w*scale)/2,(224-h*scale)/2,w*scale,h*scale);
 const a=largeCtx.getImageData(0,0,224,224).data,mask=new Uint8Array(224*224);
 for(let i=0;i<mask.length;i++)mask[i]=a[4*i+3];
 return mask;
}

// Optional asset. Never feed training examples or an obsolete worker reply into live memory.
let visualModel=null,loadingVisual=null;
function loadVisual(){
 if(!loadingVisual)loadingVisual=fetch('open/visual.bin?v='+DATA.visualVersion)
  .then(r=>{if(!r.ok)throw Error('Missing visual GRU');return r.arrayBuffer();})
  .then(buf=>visualModel=visualMemory(new Float32Array(buf)))
  .catch(error=>{loadingVisual=null;console.warn(error);return null;});
 return loadingVisual;
}
function resetMemories(){policy.reset();visualModel?.reset();}
