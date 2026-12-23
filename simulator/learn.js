// Online softmax training for the frozen CNN. Corrections are learned on
// centered, unit-length embeddings so their contribution is bounded per word.
const WIDTH=768, MODES=['visual','length'];
function centerFeature(feature,center) {
  const out=new Float32Array(WIDTH);
  let norm=0;
  for(let i=0;i<WIDTH;i++) {out[i]=feature[i]-center[i];norm+=out[i]**2;}
  norm=Math.max(1e-8,Math.sqrt(norm));
  for(let i=0;i<WIDTH;i++)out[i]/=norm;
  return out;
}
function classify(sample,head) {
  const {logits,vector}=sample;
  const z=logits.map((v,j)=>{
    if(!head)return v;
    const offset=j*WIDTH;
    let delta=0;
    for(let k=0;k<WIDTH;k++)delta+=head[offset+k]*vector[k];
    return v+delta;
  });
  const peak=Math.max(...z),exps=z.map(v=>Math.exp(v-peak)),sum=exps.reduce((a,b)=>a+b,0);
  return exps.map(v=>v/sum);
}
function learnHead(previous,samples,label){
  const size=samples[0].logits.length*WIDTH;
  const head=previous?previous.slice():new Float32Array(size);
  const last=samples.at(-1);
  const before=classify(last,head)[label];
  const delta=new Float32Array(size);
  samples.forEach((sample,i)=>{
    const share=samples.length===1?1:i===samples.length-1 ? 0.7 : 0.3/(samples.length-1);
    const scores=classify(sample,head);
    for(let j=0;j<scores.length;j++){
      const step=share*((j===label?1:0)-scores[j]);
      for(let k=0;k<WIDTH;k++)delta[j*WIDTH+k]+=step*sample.vector[k];
    }
  });
  for(let j=0;j<size;j+=WIDTH){
    let norm=0;
    for(let i=j;i<j+WIDTH;i++){
      head[i]=.997*head[i]+.85*delta[i];
      norm+=head[i]*head[i];
    }
    if(norm>6.25){
      const scale=2.5/Math.sqrt(norm);
      for(let i=j;i<j+WIDTH;i++)head[i]*=scale;
    }
  }
  return {head,before,after:classify(last,head)[label]};
}

function openTraining(){
  return new Promise((resolve,reject)=>{
    const db=indexedDB.open('sketch-lab-personal-v1',1);
    db.onupgradeneeded=()=>{
      db.result.createObjectStore('drawings',{keyPath:'id',autoIncrement:true});
      db.result.createObjectStore('model');
    };
    db.onerror=()=>reject(db.error);
    db.onblocked=()=>reject(Error('Database busy'));
    db.onsuccess=()=>resolve(db.result);
  });
}
// A new feature extractor needs new personal weights. Replay saved examples
// once in key order, keeping the old model and the original drawings intact.
const HEAD_KEY='shape'+DATA.words.length+'-'+DATA.version;
function readTraining(db){return syncTraining(db);}
function commitTraining(db,record,examples,label){
  return syncTraining(db,{record,examples,label});
}
function syncTraining(db,addition){
  return new Promise((resolve,reject)=>{
    const tx=db.transaction(['model','drawings'],'readwrite');
    const store=tx.objectStore('model'),drawings=tx.objectStore('drawings');
    const get=store.get(HEAD_KEY);
    let state,dirty=false;
    function train(examples,label,record){
      if(record)record.scores={};
      for(const key of MODES){
        const update=learnHead(state[key],examples[key],label);
        state[key]=update.head;
        if(record)record.scores[key]={before:update.before,after:update.after};
      }
      state.count++;
      dirty=true;
    }
    get.onsuccess=()=>{
      state=get.result||{count:0,lastId:0};
      const cursor=drawings.openCursor(IDBKeyRange.lowerBound(state.lastId,true));
      cursor.onsuccess=()=>{
        const item=cursor.result;
        if(item){
          const row=item.value,label=DATA.words.indexOf(row.word);
          if(label<0){state.lastId=item.primaryKey;item.continue();return;}
          if(!row.samples?.length){tx.abort();return;}
          const inputs=row.samples.map(s=>Float32Array.from(atob(s.mask),c=>c.charCodeAt(0)/255));
          if(inputs.some(x=>x.length!==1024)){tx.abort();return;}
          const examples={};
          for(const key of MODES)examples[key]=inputs.map(x=>models[key].extract(x));
          train(examples,label);
          state.lastId=item.primaryKey;
          item.continue();
        }else if(addition){
          const {record,examples,label}=addition;
          train(examples,label,record);
          const add=drawings.add(record);
          add.onsuccess=()=>{state.lastId=add.result;store.put(state,HEAD_KEY);};
        }else if(dirty)store.put(state,HEAD_KEY);
      };
    };
    tx.oncomplete=()=>resolve(state);
    tx.onabort=()=>reject(tx.error||Error('Training transaction failed'));
  });
}
function getDrawings(db,limit=Infinity){
  return new Promise((resolve,reject)=>{
    const rows=[],tx=db.transaction('drawings');
    const request=tx.objectStore('drawings').openCursor(null,'prev');
    request.onsuccess=()=>{
      const c=request.result;
      if(c && rows.length<limit){rows.push(c.value);if(rows.length<limit)c.continue();}
    };
    tx.oncomplete=()=>resolve(rows);
    tx.onabort=()=>reject(tx.error);
  });
}
