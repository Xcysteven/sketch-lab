// Compare JS inference and decision policies on identical ink with empty personal weights.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const dir=path.resolve(__dirname,'../../../../work'),read=f=>fs.readFileSync(path.resolve(__dirname,f)),
  load=f=>JSON.parse(read(f)),floats=f=>{const a=read(f);return new Float32Array(a.buffer,a.byteOffset,a.length/4);};
const data=JSON.parse(read('../../simulator/dist/index.html').toString().split('const DATA=')[1].split(';\n')[0]);
const src=['visual.js','../gru.js','../../open5000/model.js'].map(f=>read(f).toString()).join('\n');
const {visualMemory,newPolicy}=Function('DATA',src+';return {visualMemory,newPolicy}')(data);
const weights=floats('visual.bin'),memory=visualMemory(weights),control=visualMemory(weights);
const num=w=>w.replaceAll(' ','').length;
const length=data.words.map(num),index=data.rules.visual.indices;
const ids=new Map(index.map((k,i)=>[k,i]));
const methods=['original','timing','clip','resetEveryFrame'];
function topPair(logits,delta,prior,answer,prob) {
 const ansLen=length[answer],peak=Math.max(...prior);
 let max=-Infinity,sum=0,filtered=0;
 for(let i=0;i<5000;i++){
   const value=delta?Math.fround(logits[i]+delta[i]):logits[i];
   prob[i]=value;if(value>max)max=value;
 }
 let a=-1,b=-1,c=-1,d=-1;
 for(let i=0;i<5000;i++){
  const p=prob[i]=Math.exp(prob[i]-max);sum+=p;
  if(a<0||prob[a]<p){b=a;a=i;}else if(b<0||prob[b]<p)b=i;
  if(length[i]!==ansLen)continue;
  filtered+=p;
  if(c<0||prob[c]<p){d=c;c=i;}else if(d<0||prob[d]<p)d=i;
 }
 function make(i,j,mass){
  return [{word:data.words[i],raw:prob[i]/sum,score:prob[i]/mass,specialist:ids.has(i),
   shape:prior[ids.get(i)]||0,peak},{score:prob[j]/mass}];
 }
 return {length:make(c,d,filtered),visual:make(a,b,sum)};
}
const blank=()=>({rounds:0,solved:0,firstCorrect:0,wrong:0,silent:0,halfwayTop1:0,finalTop1:0,times:[]});
const results={},examples=[],prob=new Float64Array(5000);
let parity=0,compared=0;
for(const j of [18,19]){
 const cache=dir+'/gru/'+j,work=dir+'/visual-gru/'+j;
 const rows=load(cache+'.json'),vec=floats(cache+'.vec'),base=floats(work+'.base'),
  prior=floats(work+'.prior'),duration=load(work+'.duration'),reference=floats(work+'.reference');
 let rp=0;
 for(const [r,row] of rows.entries()){
  const ans=data.words.indexOf(row.word),frames=new Map();
  memory.reset();control.reset();let last=null,updates=0;
  for(const [,i] of row.trace){
   if(frames.has(i))continue;
   const v=vec.subarray(i*512,(i+1)*512),logits=base.subarray(i*5000,(i+1)*5000);
   const p=prior.subarray(i*331,(i+1)*331);
   control.reset();
   if(!last||!Buffer.from(last.buffer,last.byteOffset,last.byteLength).equals(Buffer.from(v.buffer,v.byteOffset,v.byteLength)))updates++;
   last=v;
   const current=control.update(v),history=memory.update(v);
   if(!frames.size)assert.deepEqual(current,history);
   if(r<12)for(let k=0;k<5000;k++)parity=Math.max(parity,Math.abs(history[k]-reference[rp++]));
   const original=topPair(logits,null,p,ans,prob);
   frames.set(i,{original,timing:original,clip:topPair(logits,history,p,ans,prob),
    resetEveryFrame:topPair(logits,current,p,ans,prob)});
  }
  assert.equal(updates,memory.steps);
  const half=row.trace.filter(f=>f[0]<=duration[r]/2).at(-1)?.[1],end=row.trace.at(-1)[1];
  for(const mode of ['length','visual']){
   const record={split:j,word:row.word,mode};
   for(const method of methods){
    const metric=(results[mode]??={})[method]??=blank();
    const policy=newPolicy(method==='original'?null:data.temporal);
    const leader=i=>frames.get(i)?.[method][mode][0].word;
    const log=record[method]={half:leader(half)||null,final:leader(end),guesses:[]};
    metric.rounds++;
    if(leader(half)===row.word)metric.halfwayTop1++;
    if(leader(end)===row.word)metric.finalTop1++;
    for(const [ms,i,sig] of row.trace){
     const g=policy.observe(ms,sig,frames.get(i)[method][mode],data.decision[mode]);
     if(!g)continue;
     log.guesses.push([ms,g.word]);
     if(g.word===row.word){
      metric.solved++;metric.firstCorrect+=+(policy.spoken.length===1);metric.times.push(ms);
      log.solved=ms;break;
     }
     metric.wrong++;
    }
    metric.silent+=+(policy.spoken.length===0);
   }
   examples.push(record);
  }
 }
 assert.equal(rp,reference.length);compared+=rp;
}
assert.ok(parity<.0001);
for(const mode of Object.keys(results)){
 const paired=examples.filter(x=>x.mode===mode);
 for(const [method,m] of Object.entries(results[mode])){
  const t=m.times.sort((a,b)=>a-b);
  m.medianSeconds=(t[Math.floor((t.length-1)/2)]+t[Math.floor(t.length/2)])/2000;
  delete m.times;
  if(method==='timing')continue;
  m.gainedVsTiming=paired.filter(x=>x[method].solved&&!x.timing.solved).length;
  m.lostVsTiming=paired.filter(x=>!x[method].solved&&x.timing.solved).length;
 }
 const old=load('../results.json').test[mode].gru;
 const matched=paired.filter(x=>x.split===18);
 assert.equal(matched.filter(x=>x.timing.solved).length,old.solved);
 assert.equal(matched.reduce((n,x)=>n+x.timing.guesses.length-Number(!!x.timing.solved),0),old.wrong);
}
const summary={maxLogitError:parity,compared,results};
fs.writeFileSync(__dirname+'/results.json',JSON.stringify(summary,null,2)+'\n');
fs.writeFileSync(__dirname+'/rounds.json',JSON.stringify(examples)+'\n');
console.log(JSON.stringify(summary));
