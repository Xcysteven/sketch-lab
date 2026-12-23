// Inference for the exported PyTorch Sequential model. Batch normalization is
// folded into each convolution at export. Tensor layout is channels, y, x.
function loadModel(rule) {
  const binary=atob(rule.weights), bytes=new Uint8Array(binary.length);
  for (let i=0;i<binary.length;i++) bytes[i]=binary.charCodeAt(i);
  const data=new Float32Array(bytes.buffer);
  let pos=0;
  function take(n) { const a=data.subarray(pos,pos+n); pos+=n;return a; }
  let c=1,side=32;
  const blocks=[16,32,48].map(out=>{
    const n=side,m=n/2,input=c,pitch=n+2;
    const w=take(out*input*9), b=take(out);
    const padded=new Float32Array(input*pitch*pitch), result=new Float32Array(out*m*m);
    const plane=new Float32Array(n*n);
    side=m;c=out;
    return function forward(x) {
      for(let k=0;k<input;k++)for(let y=0;y<n;y++){
        let row=(k*n+y)*n, dest=(k*pitch+y+1)*pitch+1;
        for(let i=0;i<n;i++) padded[dest+i]=x[row+i];
      }
      let weight=0,write=0;
      for(let j=0;j<out;j++) {
        plane.fill(b[j]);
        for(let k=0;k<input;k++) {
          const a=w[weight++],d=w[weight++],e=w[weight++],f=w[weight++],g=w[weight++],h=w[weight++],
            l=w[weight++],q=w[weight++],r=w[weight++];
          let p=k*pitch*pitch,s=0;
          for(let y=0;y<n;y++,p+=2) for(let col=0;col<n;col++,p++,s++) {
            plane[s]+=padded[p]*a+padded[p+1]*d+padded[p+2]*e+
              padded[p+pitch]*f+padded[p+pitch+1]*g+padded[p+pitch+2]*h+
              padded[p+2*pitch]*l+padded[p+2*pitch+1]*q+padded[p+2*pitch+2]*r;
          }
        }
        for(let y=0;y<n;y+=2) for(let col=0;col<n;col+=2) {
          const p=y*n+col;
          result[write++]=Math.max(0,plane[p],plane[p+1],plane[p+n],plane[p+n+1]);
        }
      }
      return result;
    };
  });
  const w=take(rule.classes*768),b=take(rule.classes);
  if (pos!==data.length) throw Error('Incorrect checkpoint length');
  function extract(x){
    for(const forward of blocks)x=forward(x);
    const logits=Array.from(b,(bias,i)=>{
      let s=bias;
      for(let k=0;k<768;k++)s+=x[k]*w[i*768+k];
      return s/rule.temperature;
    });
    return {logits,vector:centerFeature(x,rule.center)};
  }
  const predict=(x,head)=>classify(extract(x),head);
  predict.extract=extract;
  return predict;
}
// A strong result can be submitted while drawing. A weaker result gets
// a chance after the user pauses, with a minimum absolute score
// so that eliminating a dominant wrong-length label cannot force a guess.
function guessStrength(ranked,rule,count,usedTentative,memory=null){
  const best=ranked[0];
  if(!best)return '';
  const lead=best.score/Math.max(1e-12,ranked[1]?.score||0);
  let quick;
  if(best.specialist){
    if(best.raw<rule.raw||best.score<rule.minimum||lead<rule.margin)return '';
    if(memory){
      if(!Number.isFinite(memory.value)||memory.value<memory.minimum)return '';
      quick=memory.value>=memory.quick;
    }else{
      const x=[Math.log(best.raw),Math.log(best.score),Math.log(Math.min(20,lead)),
               Math.log1p(20*best.shape),Math.log1p(20*best.peak)];
      const reliability=x.reduce((acc,v,i)=>acc+v*rule.coeff[i],rule.bias);
      if(!Number.isFinite(reliability)||reliability<rule.cutoff)return '';
      quick=reliability>=rule.quick;
    }
  }else{
    // No supervised positives for these labels. Keep this path independent
    // from the reliability classifier fitted on the 331 supported words.
    if(best.raw<rule.textMin||best.score<.12||lead<2)return '';
    quick=best.raw>=rule.textQuick;
  }
  if(quick && (count<2||best.score>=.18))return 'strong';
  return usedTentative?'':'tentative';
}
function newPolicy(temporal=null){
  let gate=temporal?recurrentGate(temporal):null,estimate=null;
  function reset(){
    pending='';stillInk='';estimate=null;
    gate=temporal?recurrentGate(temporal):null;
  }
  let pending='',since=0,last=-Infinity,lastInk='',spoken=[],usedTentative=false;
  let stillInk='',stillSince=0;
  const rejected=new Set();
  return {
    spoken,reset,
    isRejected:word=>rejected.has(word),
    reject(guess){
      if(!spoken.includes(guess)||rejected.has(guess.word))return false;
      rejected.add(guess.word);
      guess.rejected=true;
      // The timing gate describes the old leader. Preserve visual memory,
      // elapsed cooldown, guess budget and all feedback across canvas edits.
      reset();
      return true;
    },
    remaining(ranked){
      if(!rejected.size)return ranked;
      const keep=ranked.filter(item=>!rejected.has(item.word));
      // Recompute from the original model weights, including the entire tail.
      const mass=keep.reduce((sum,item)=>sum+item.raw,0);
      if(!(mass>0)||!Number.isFinite(mass))return [];
      return keep.map(item=>({...item,score:item.raw/mass}));
    },
    setTemporal(model){temporal=model;reset();},
    get estimate(){return estimate;},
    observe(ms,ink,ranked,rule,penDown=false) {
      if(ink!==stillInk||penDown){stillInk=ink;stillSince=ms;}
      const best=ranked[0];
      if(!ink||!best){reset();return null;}
      const mode=rule===DATA.decision.length?'length':'visual';
      estimate=gate?gate(ink,ranked,mode==='length'):null;
      const memory=gate?{...temporal.thresholds[mode],value:estimate}:null;
      const previous=spoken.at(-1);
      const sameInk=lastInk===ink;
      // One follow-up per unchanged drawing. Never turn a near-zero raw
      // score into a guess merely by removing a dominant wrong answer.
      const retry=previous?.rejected&&!previous.followup;
      const clearLead=best.score>=.25 && best.score>=2*(ranked[1]?.score||0);
      const extraTentative=usedTentative && retry && clearLead;
      const strength=guessStrength(ranked,rule,spoken.length,usedTentative&&!extraTentative,memory);
      if(!strength||spoken.length>=20||spoken.some(g=>g.word===best.word)||
         (sameInk&&(!retry||penDown||(strength!=='strong'&&!clearLead)))){
        pending='';return null;
      }
      if(best.word!==pending){pending=best.word;since=ms;return null;}
      if(ms<1000||ms-since<500||ms-last<1500)return null;
      const tentative=strength==='tentative';
      if(tentative&&(penDown||ms-stillSince<1500))return null;
      const g={word:best.word,score:best.score,raw:best.raw,ms,tentative};
      if(sameInk||(tentative&&extraTentative))g.followup=true;
      if(tentative)usedTentative=true;
      spoken.push(g);last=ms;lastInk=ink;pending='';return g;
    },
    get pending(){return pending;}
  };
}

// Prompt selection is independent of inference. Only the picker knows the deal.
function createDealer(data,random=Math.random){
  const theme=new Map();
  for(const [name,group] of Object.entries(data.everyday)){
    for(const word of group)theme.set(word,name);
  }
  const everyday=[...theme.keys()];
  const familiar=data.rules.visual.indices.map(i=>data.words[i]).filter(w=>theme.has(w));
  const recent=[];
  const pick=pool=>pool[Math.floor(random()*pool.length)];
  function deal(full=false){
    const skip=new Set(recent);
    const choices=[];
    const usedThemes=new Set();
    for(let i=0;i<3;i++){
      const pool=full?data.words:i===0?familiar:everyday;
      const word=pick(pool.filter(w=>!skip.has(w)&&(full||!usedThemes.has(theme.get(w)))));
      choices.push(word);
      skip.add(word);usedThemes.add(theme.get(word));
    }
    // Hide the position of the directly trained option.
    const pos=Math.floor(random()*3);
    [choices[0],choices[pos]]=[choices[pos],choices[0]];
    recent.push(...choices);
    if(recent.length>24)recent.splice(0,3);
    return choices;
  }
  return {deal,has:word=>theme.has(word),size:everyday.length};
}
const trainedRows=new Set(DATA.rules.visual.indices);
// Strings encode word boundaries (e.g. '5+4'). Numeric hints preserve the
// total-only Free draw option and reproduce historical evaluation runs.
function wordPattern(word){
  return word ? word.split(' ').map(part=>part.length).join('+') : '';
}
const patternsByWord=new Map(DATA.words.map(w=>[w,wordPattern(w)]));
function matchesHint(word,hint){
  if(!hint)return true;
  if(typeof hint==='number')return letterCount(word)===hint;
  return (patternsByWord.get(word)??wordPattern(word))===hint;
}
function hintLabel(pattern){
  return pattern.replaceAll('+',' + ')+' letters';
}
function rankWords(probabilities,vocabulary,hint,features) {
  const ranked=[];
  let mass=0;
  for(let i=0;i<vocabulary.length;i++){
    const word=vocabulary[i];
    if(!matchesHint(word,hint))continue;
    const raw=probabilities[i];
    if(!Number.isFinite(raw)||raw<0)return [];
    ranked.push({word,raw,score:raw,specialist:trainedRows.has(i),shape:features?.shape?.[i]||0,peak:features?.peak||0});
    mass+=raw;
  }
  if(!mass)return [];
  // Condition on every matching answer, including those below the top three.
  if(hint)for(const item of ranked)item.score=item.raw/mass;
  return ranked.sort((a,b)=>b.score-a.score);
}
