// Replay the actual CLIP-only submission rules on the same timed ink for each arm.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const root=path.resolve(__dirname,'../..'),dir=path.resolve(root,'../../work/unseen');
const str=f=>fs.readFileSync(f,'utf8'),json=f=>JSON.parse(str(f));
const binary=f=>{const b=fs.readFileSync(f);return new Float32Array(b.buffer,b.byteOffset,b.byteLength/4)};
const data={words:str(root+'/open5000/words.txt').trim().split('\n'),rules:{visual:{indices:[]}},decision:json(root+'/specialist/settings.json')};
const {newPolicy,visualMemory}=Function('DATA',str(root+'/open5000/model.js')+'\n'+str(root+'/temporal/visual/visual.js')+';return {newPolicy,visualMemory}')(data);
const arms=['clip','five','fifty','reset'],modes=['visual','length'];
let error=0,count=0;
const metrics=[],rounds=[],ids=new Set();
for(let f=0;f<5;f++){
 const v=binary(dir+'/probe-'+f+'.vec');
 for(const shots of [5,50]){
  const model=visualMemory(binary(__dirname+'/fold-'+f+'-'+shots+'.bin'));
  const expected=binary(dir+'/probe-'+f+'-'+shots+'.delta');
  for(let i=0,p=0;i<v.length;i+=512){
   const delta=model.update(v.subarray(i,i+512));
   for(const value of delta){error=Math.max(error,Math.abs(value-expected[p++]));count++;}
  }
 }
 const rows=json(dir+'/traces-'+f+'.json'),buf=binary(dir+'/top-'+f+'.bin');
 const test=json(__dirname+'/fold-'+f+'-50.json').test;
 for(const row of rows){
  assert(test.includes(row.word)&&!ids.has(row.id));ids.add(row.id);
  for(const [b,mode] of modes.entries()){
   const result={fold:f,id:row.id,word:row.word,mode};
   for(const [a,arm] of arms.entries()){
    const at=i=>(((row.start+i)*arms.length+a)*2+b)*5;
    const final=at(row.n-1),top=data.words[buf[final]];
    const r=result[arm]={final:top,top5:buf[final+4]};
    if(!row.trace)continue;
    const policy=newPolicy();
    const half=row.trace.filter(t=>t[0]<=row.duration/2).at(-1);
    r.half=half?data.words[buf[at(half[1])]]:null;r.guesses=[];
    for(const [ms,i,sig] of row.trace){
     const k=at(i);
     const ranked=[{word:data.words[buf[k]],raw:buf[k+1],score:buf[k+2],specialist:false},{score:buf[k+3]}];
     const g=policy.observe(ms,sig,ranked,data.decision[mode]);
     if(g){r.guesses.push([ms,g.word]);if(g.word===row.word){r.solved=ms;break;}}
    }
   }
   if(row.trace)rounds.push(result);
   metrics.push(result);
  }
 }
 console.log('Replayed fold',f,'cumulative rounds per mode',rounds.length/2);
}
assert.equal(ids.size,16550);assert.equal(rounds.length,5296);assert.ok(error<.0001);
console.log('Export parity',count,error);
fs.writeFileSync(dir+'/metrics.json',JSON.stringify(metrics));
fs.writeFileSync(__dirname+'/replays.json',JSON.stringify(rounds)+'\n');
fs.writeFileSync(__dirname+'/parity.json',JSON.stringify({count,error},null,2)+'\n');
