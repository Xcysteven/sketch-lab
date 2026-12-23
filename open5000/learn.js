// Online softmax training for the frozen CNN. Corrections are learned on
// centered, unit-length embeddings so their contribution is bounded per word.
const WIDTH=768;
function centerFeature(feature,center) {
  const out=new Float32Array(WIDTH);
  let norm=0;
  for(let i=0;i<WIDTH;i++) {out[i]=feature[i]-center[i];norm+=out[i]**2;}
  norm=Math.max(1e-8,Math.sqrt(norm));
  for(let i=0;i<WIDTH;i++)out[i]/=norm;
  return out;
}
// Only touched rows are stored. Two dense 5000 x 768 arrays would cost
// about 30 MB on each IndexedDB write. Both modes use the same visual logits.
function classify(sample,head) {
  const z=Float32Array.from(sample.logits);
  for(const [index,row] of Object.entries(head||{})){
    let delta=0;
    for(let k=0;k<WIDTH;k++)delta+=row[k]*sample.vector[k];
    z[index]+=delta;
  }
  return softmaxVector(z);
}
function learnHead(previous,samples,label){
  const head=Object.assign({},previous);
  const before=classify(samples.at(-1),head)[label];
  for(const [i,sample] of samples.entries()){
    const share=samples.length===1?1:i===samples.length-1?.7:.3/(samples.length-1);
    const scores=classify(sample,head);
    const indices=scores.map((_,j)=>j).sort((a,b)=>scores[b]-scores[a]).slice(0,10);
    if(!indices.includes(label))indices.push(label);
    for(const j of indices){
      if(j!==label&&scores[j]<.015)continue;
      const row=head[j]?.slice()||new Float32Array(WIDTH);
      const step=2.2*share*((j===label?1:0)-scores[j]);
      let norm=0;
      for(let k=0;k<WIDTH;k++){row[k]+=(step*sample.vector[k]);norm+=row[k]**2;}
      if(norm>36)for(let k=0;k<WIDTH;k++)row[k]*=6/Math.sqrt(norm);
      head[j]=row;
    }
  }
  return {head,before,after:classify(samples.at(-1),head)[label]};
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
const HEAD_KEY='open5000-'+DATA.version;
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
      const update=learnHead(state.head,examples,label);
      state.head=update.head;
      if(record){
        const scores={before:update.before,after:update.after};
        record.scores={length:scores,visual:scores};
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
          if(label<0||!row.samples?.length){tx.abort();return;}
          const inputs=row.samples.map(s=>Float32Array.from(atob(s.mask),c=>c.charCodeAt(0)/255));
          if(inputs.some(x=>x.length!==1024)){tx.abort();return;}
          // Earlier versions saved the 32px mask but no CLIP features.
          // Rebuild positive corrections without reusing old class indexes.
          const examples=inputs.map(x=>({vector:fallback.extract(x).vector,
            logits:new Float32Array(DATA.words.length)}));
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
