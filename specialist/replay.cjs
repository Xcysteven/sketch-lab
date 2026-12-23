// Run both actual JavaScript decision policies on identical sequences of model scores.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const work=path.resolve(__dirname,'../../../work/more');
const read=p=>fs.readFileSync(path.join(work,p));
const load=p=>fs.readFileSync(path.join(__dirname,p),'utf8');
const data=JSON.parse(load('../simulator/dist/index.html').split('const DATA=')[1].split(';\n')[0]);
const letterCount=w=>w.replaceAll(' ','').length;
const rounds=JSON.parse(read('rounds.json')),clip=new Float32Array(read('clip.bin').buffer);
const tiles=read('tiles.bin');
const results={};
for(const old of [true,false]){
 const source=load(old?'previous-policy.js':'../open5000/model.js');
 const {rankWords,newPolicy,loadModel}=Function('DATA','letterCount','centerFeature',source+
  ';return {rankWords,newPolicy,loadModel:typeof loadModel==="function"?loadModel:null}')(data,letterCount,x=>x);
 const cnn=new Float32Array(read(old?'prior.bin':'current.bin').buffer);
 const rule=data.rules.visual;
 const width=old?250:rule.classes;
 const net=old?null:loadModel(rule);
 const modes=results[old?'previous':'updated']={};
 let error=0;
 // Compare a spread of 32px masks against the PyTorch checkpoint.
 if(net)for(let i=0;i<tiles.length/1024;i+=25){
   const v=net.extract(Float32Array.from(tiles.subarray(i*1024,(i+1)*1024),x=>x/255));
   v.logits.forEach((x,j)=>error=Math.max(error,Math.abs(x-cnn[i*width+j])));
 }
 if(net){console.log('Maximum logit error',error);assert.ok(error<.0001);}
 for(const hint of [true,false]){
  const mode=hint?'length':'visual';
  const metrics=()=>({rounds:0,solved:0,wrongGuesses:0,silent:0,anyWrong:0});
  const sets=modes[mode]={all:metrics(),original:metrics(),added:metrics()};
  for(const row of rounds){
   const policy=newPolicy();
   let solved=false,wrong=0;
   for(const [ms,i,signature] of row.trace){
    const z=clip.slice(i*5000,(i+1)*5000);
    const soft=arr=>{const m=Math.max(...arr),p=Array.from(arr,x=>Math.exp(x-m)),total=p.reduce((s,x)=>s+x,0);return p.map(x=>x/total)};
    const prior=soft(Array.from(cnn.subarray(i*width,(i+1)*width),x=>x/(old?1.036950634638824:rule.temperature)));
    const shape=new Float32Array(5000);
    prior.forEach((v,j)=>{
      const k=old?j:rule.indices[j];shape[k]=v;
      z[k]+=(old?1.5:data.decision.strength)*Math.log1p(20*v);
    });
    const p=soft(z.map(x=>x/.85));
    const ranked=rankWords(p,data.words,hint?letterCount(row.word):0,{shape,peak:Math.max(...prior)});
    const g=policy.observe(ms,signature,ranked,old?(hint?.045:.18):data.decision[mode]);
    if(!g)continue;
    if(g.word===row.word){solved=true;break;}
    wrong++;
   }
   for(const m of [sets.all,row.added?sets.added:sets.original]){
     m.rounds++;m.solved+=+solved;m.wrongGuesses+=wrong;m.anyWrong+=+(wrong>0);m.silent+=+(!solved&&!wrong);
   }
  }
 }
}
console.log(JSON.stringify(results));
fs.writeFileSync(path.join(__dirname,'replays.json'),JSON.stringify(results,null,2)+'\n');
