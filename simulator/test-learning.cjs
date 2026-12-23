// Run with Node after build.py. Uses only an in-memory copy of the model.
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm');
const html=fs.readFileSync(__dirname+'/dist/classic.html','utf8');
const data=JSON.parse(html.split('const DATA=')[1].split(';\n')[0]);
assert.equal(new Set(data.words).size,250);
assert.equal(data.examples.length,data.words.length+2);
const context={atob,console,DATA:data};
vm.createContext(context);
for(const file of ['learn.js','model.js'])vm.runInContext(fs.readFileSync(__dirname+'/'+file,'utf8'),context);
assert.deepEqual(data.words,fs.readFileSync(__dirname+'/../vocabulary250/words.txt','utf8').trim().split('\n'));
assert.deepEqual(new Set(data.examples.map(row=>row.word)),new Set([...data.words,'sheep','zebra']));
const uniform=data.words.map(()=>1/data.words.length);
for(const n of new Set(data.words.map(w=>w.length))){
 const ranked=context.rankWords(uniform,data.words,n);
 assert(ranked.length>=20);
 assert.equal(ranked.length,data.words.filter(w=>w.length===n).length);
 assert(ranked.every(r=>r.word.length===n&&r.score===1/data.words.length));
}
assert.equal(context.rankWords(uniform,data.words,0).length,250);
const policy=context.newPolicy();
for(let ms=500;ms<12000;ms+=500){
 assert.equal(policy.observe(ms,String(ms),context.rankWords(uniform,data.words,10)[0],data.rules.length.threshold),null);
}
const mask=new Float32Array(1024);
for(let y=1;y<31;y++)for(let x=1;x<31;x++){
 if((Math.abs(Math.hypot(x-16,y-16)-7)<1.2)||
 (Math.abs(x-16)<=1&&Math.abs(y-16)>10)||(Math.abs(y-16)<=1&&Math.abs(x-16)>10))mask[y*32+x]=1;
}
const label=data.words.indexOf('sun');
for(const key of ['length','visual']){
 const model=context.loadModel(data.rules[key]),sample=model.extract(mask);
 let last=null;
 const base=model(mask)[label];
 for(let round=0;round<25;round++){
   const prev=last?.slice();
   const {head,before,after}=context.learnHead(last,[sample],label);
   if(!round){assert(after>before); console.log(key,'first update',before,'to',after);}
   if(last)assert.deepEqual(prev,last);
   assert(Math.abs(after-model(mask,head)[label])<1e-7);
   assert.equal(model(mask)[label],base);
   for(let j=0;j<data.words.length;j++)assert(Math.hypot(...head.subarray(j*768,(j+1)*768))<=2.50001);
   last=head;
 }
 assert(model(mask,last)[label]>base);
 const other=context.learnHead(last,[sample,sample,sample],data.words.length-1);
 assert(other.after>other.before);
}
console.log('Both training heads passed.');
