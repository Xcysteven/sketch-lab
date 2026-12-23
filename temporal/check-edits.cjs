// Scripted rollback and redraw on held-out traces. No genuine eraser labels.
const fs=require('node:fs'),assert=require('node:assert/strict');
const read=p=>fs.readFileSync(__dirname+'/'+p,'utf8');
const data=JSON.parse(read('../simulator/dist/index.html').split('const DATA=')[1].split(';\n')[0]);
const {newPolicy}=Function('DATA',read('gru.js')+'\n'+read('../open5000/model.js')+';return {newPolicy}')(data);
const test=JSON.parse(read('../../../work/gru/18.top'));
const result={rollbacks:0,withSpentGuesses:0,stepsCompared:0};
const examples={};
for(const {mode,trace,word} of test){
 const make=()=>newPolicy(data.temporal),before=make(),fresh=make(),rule=data.decision[mode];
 const cut=Math.floor(trace.length*.75),back=Math.floor(trace.length*.3);
 if(trace[cut-1][1]===trace[back][1])continue;
 let ms=0;
 for(const [,ink,ranked] of trace.slice(0,cut))before.observe(ms+=500,ink,ranked,rule);
 const spent=JSON.stringify(before.spoken);
 if(before.spoken.length)result.withSpentGuesses++;
 before.reset();
 assert.equal(before.estimate,null);assert.equal(before.pending,'');assert.equal(JSON.stringify(before.spoken),spent);
 for(const [,ink,ranked] of trace.slice(back)){
  ms+=500;
  before.observe(ms,ink,ranked,rule);fresh.observe(ms,ink,ranked,rule);
  assert.equal(before.estimate,fresh.estimate);
  assert.ok(Number.isFinite(before.estimate));
  result.stepsCompared++;
 }
 assert.equal(new Set(before.spoken.map(g=>g.word)).size,before.spoken.length);
 assert.ok(before.spoken.length<=20);
 result.rollbacks++;
}
assert.ok(result.withSpentGuesses>0);
for(const {mode,trace,word} of test){
 if(mode!=='length'||!['shoe','butterfly','cookie','pillow','guitar'].includes(word))continue;
 const base=newPolicy(),gru=newPolicy(data.temporal),rule=data.decision.length;
 const lines=examples[word]=[];
 for(const [ms,ink,ranked] of trace){
  const a=base.observe(ms,ink,ranked,rule),b=gru.observe(ms,ink,ranked,rule);
  lines.push({ms,leader:ranked[0].word,share:+ranked[0].score.toFixed(3),gate:+gru.estimate.toFixed(3),baseline:a?.word,gru:b?.word});
  if(b?.word===word)break;
 }
}
fs.writeFileSync(__dirname+'/checks.json',JSON.stringify({result,examples},null,2)+'\n');
console.log(result,examples.shoe);
