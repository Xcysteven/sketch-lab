// Run the shipped decision policy. Choose operating points on validation only.
const fs=require('node:fs'),assert=require('node:assert/strict'),path=require('node:path');
const dir=path.resolve(__dirname,'../../../work/gru');
const read=p=>fs.readFileSync(path.resolve(__dirname,p),'utf8');
const load=p=>JSON.parse(read(p));
const data=JSON.parse(read('../simulator/dist/index.html').split('const DATA=')[1].split(';\n')[0]);
const model=load('weights.json');
const src=read('gru.js')+'\n'+read('../open5000/model.js');
const {newPolicy,recurrentGate}=Function('DATA',src+';return {newPolicy,recurrentGate}')(data);
const valid=load(dir+'/17.top'),parity=load(dir+'/parity.json');
function precompute(rows,check=false){
 let error=0;
 for(const [i,row] of rows.entries()){
  const gate=recurrentGate(model);
  let prev='',still=0,k=0;
  for(const frame of row.trace){
   const [,ink,ranked]=frame;
   const value=gate(ink,ranked,row.mode==='length');
   frame.push(value);
   still=ink===prev?still+1:0;prev=ink;
   if(check&&i<parity.length&&still<=3)error=Math.max(error,Math.abs(value-parity[i][k++]));
  }
 }
 return error;
}
const error=precompute(valid,true);
assert.ok(error<1e-5);
const cached=Function('DATA','recurrentGate',read('../open5000/model.js')+';return newPolicy')(data,()=>()=>cached.value);
function play(rows,mode,temporal,cache=false){
 const result={rounds:0,solved:0,wrong:0,silent:0,wrongRounds:0,firstCorrect:0};
 const times=[],outcomes=[];
 for(const row of rows){
  if(row.mode!==mode)continue;
  const policy=(cache?cached:newPolicy)(temporal);
  let wrong=0,msSolved=null;
  for(const [ms,ink,ranked,value] of row.trace){
   cached.value=value;
   const g=policy.observe(ms,ink,ranked,data.decision[mode]);
   if(!g)continue;
   if(g.word===row.word){msSolved=ms;times.push(ms);break;}
   wrong++;
  }
  result.rounds++;result.solved+=+(msSolved!==null);result.wrong+=wrong;
  result.wrongRounds+=+(wrong>0);result.silent+=+(msSolved===null&&!wrong);
  result.firstCorrect+=+(msSolved!==null&&!wrong);
  outcomes.push({word:row.word,wrong,msSolved});
 }
 const median=a=>{a.sort((a,b)=>a-b);return (a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2};
 result.medianSolveSeconds=median(times)/1000;
 return {result,outcomes};
}
const validation={},thresholds={};
for(const mode of ['length','visual']){
 const base=play(valid,mode,null).result;
 const choices=[];
 for(let i=4;i<=18;i++)for(let j=i;j<=20;j++){
  const threshold={minimum:i/20,quick:j/20};
  const r=play(valid,mode,{thresholds:{[mode]:threshold}},true).result;
  // Favor fewer incorrect submissions. Penalize lost coverage beyond 1 percentage point.
  const utility=r.solved-r.wrong-3*Math.max(0,base.solved-3-r.solved);
  choices.push({threshold,r,utility});
 }
 choices.sort((a,b)=>b.utility-a.utility||b.r.solved-a.r.solved||a.r.wrong-b.r.wrong);
 const best=choices[0];thresholds[mode]=best.threshold;
 const actual=play(valid,mode,{...model,thresholds}).result;
 assert.deepEqual(actual,best.r);
 validation[mode]={baseline:base,gru:actual};
}
fs.writeFileSync(__dirname+'/thresholds.json',JSON.stringify(thresholds,null,2)+'\n');
console.log({error,thresholds},JSON.stringify(validation));
if(process.argv.includes('--validate'))process.exit(0);
const test=load(dir+'/18.top'),seen=new Set([15,16,17].flatMap(j=>load(dir+'/'+j+'.json').map(r=>r.id)));
assert.ok(test.every(row=>!seen.has(row.id)));
const results={},paired={};
for(const mode of ['length','visual']){
 const before=play(test,mode,null),after=play(test,mode,{...model,thresholds});
 const rows=before.outcomes.map((r,i)=>({word:r.word,before:r,after:after.outcomes[i]}));
 const gained=rows.filter(r=>!r.before.msSolved&&r.after.msSolved).length;
 const lost=rows.filter(r=>r.before.msSolved&&!r.after.msSolved).length;
 const common=rows.filter(r=>r.before.msSolved&&r.after.msSolved);
 results[mode]={baseline:before.result,gru:after.result,gained,lost,both:common.length,
  meanDelaySecondsOnCommon:common.reduce((a,r)=>a+r.after.msSolved-r.before.msSolved,0)/common.length/1000};
 paired[mode]=rows;
}
fs.writeFileSync(__dirname+'/results.json',JSON.stringify({maxParityError:error,thresholds,validation,test:results},null,2)+'\n');
fs.writeFileSync(dir+'/paired.json',JSON.stringify(paired));
console.log(JSON.stringify(results));
