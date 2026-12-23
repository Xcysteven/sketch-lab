const fs=require('node:fs'),assert=require('node:assert/strict');
const src=fs.readFileSync(__dirname+'/model.js','utf8');
const data=JSON.parse(fs.readFileSync(__dirname+'/../simulator/dist/index.html','utf8').split('const DATA=')[1].split(';\n')[0]);
const {newPolicy,rankWords}=Function('DATA','letterCount',src+';return {newPolicy,rankWords}')(data,w=>w.replaceAll(' ','').length);
const {length,visual}=data.decision;
const scores=new Float32Array(5000);
function set(w,p){scores[data.words.indexOf(w)]=p;}
set('pillow',.08);set('circle',.05);set('ladder',.04);set('window',.03);set('ice cream',.8);
const shape=new Float32Array(5000);
shape[data.words.indexOf('pillow')]=.8;
const r=rankWords(scores,data.words,6,{shape,peak:.8});
assert.equal(r.length,728);
assert.ok(Math.abs(r[0].score-.4)<1e-6&&Math.abs(r[0].raw-.08)<1e-6);
assert.ok(Math.abs(r.reduce((s,v)=>s+v.score,0)-1)<1e-8);
assert.equal(rankWords(scores,data.words,8)[0].score,1);
assert.equal(rankWords(scores,data.words,8)[0].specialist,true);
assert.equal(rankWords(scores,data.words,0)[0].score,scores[data.words.indexOf('ice cream')]);
assert.deepEqual(rankWords(scores,data.words,5),[]);
assert.equal(data.rules.visual.classes,331);
function leader(word,score,raw=score,second=score/3){
 return [{word,score,raw,specialist:false},{word:'other',score:second,raw:second}];
}
function probe(policy,list,from,ink,rule=visual,pen=false){
 return [0,500,1000,1500,2000].map(dt=>policy.observe(from+dt,ink,list,rule,pen)).filter(Boolean);
}
const weak=leader('castle wall',.15);
const a=newPolicy();
assert.equal(probe(a,weak,500,'A',visual,true).length,0);
const first=probe(a,weak,3000,'B');
assert.equal(first.length,1);
assert.ok(first[0].tentative&&first[0].ms===4500);
assert.equal(probe(a,weak,5500,'C').length,0);
assert.equal(probe(a,leader('window',.15),8000,'D').length,0);
assert.equal(probe(a,leader('window',.8),10500,'B').length,0);
assert.equal(probe(a,leader('window',.8),13000,'D').length,1);
assert.equal(probe(newPolicy(),leader('pillow',.8,.0001),500,'A',length).length,0);
assert.equal(probe(newPolicy(),leader('pillow',.8,.8,.79),500,'A').length,0);
assert.equal(probe(newPolicy(),leader('pillow',.05),500,'A').length,0);
assert.equal(probe(newPolicy(),r,500,'A',length)[0].ms,1000);
assert.equal(probe(newPolicy(),rankWords(scores,data.words,6),500,'A',length).length,0);
const b=newPolicy();
for(let i=0;i<22;i++){
 const result=probe(b,leader(String(i),.4),500+i*2500,'s'+i);
 assert.equal(result.length,i<20?1:0);
}
const c=newPolicy();
c.observe(500,'A',weak,visual);c.observe(1000,'A',weak,visual);c.reset();
for(const ms of [2000,2500,3000])assert.equal(c.observe(ms,'A',weak,visual),null);
assert.equal(c.observe(3500,'A',weak,visual).word,'castle wall');
console.log('Passed class mapping, normalization, trained gate, timing, reset, duplicates and cap.');
