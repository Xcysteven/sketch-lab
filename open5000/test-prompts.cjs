const fs=require('node:fs'),assert=require('node:assert/strict');
const read=name=>fs.readFileSync(__dirname+'/'+name,'utf8');
const data=JSON.parse(read('../simulator/dist/index.html').split('const DATA=')[1].split(';\n')[0]);
const createDealer=Function('DATA',read('model.js')+';return createDealer')(data);
let state=417;
function random(){
 state=(Math.imul(1664525,state)+1013904223)>>>0;
 return state/4294967296;
}
const picker=createDealer(data,random),recent=[],topics=new Map(),seen=new Set();
const trained=new Set(data.rules.visual.indices.map(i=>data.words[i]));
const bank=new Set(data.words);
for(const [name,words] of Object.entries(data.everyday)){
 for(const w of words){
  assert(bank.has(w)&&!topics.has(w));
  topics.set(w,name);
 }
}
assert.equal(picker.size,730);
assert.equal(topics.size,picker.size);
assert.equal(bank.size,5000);
for(const word of ['apple','cat','house','guitar','pizza','rocket','rain cloud','coral reef','ice cream','robot'])assert(picker.has(word));
const examples=[];
let outside=0;
for(let i=0;i<3000;i++){
 const full=i%10===9;
 const choices=picker.deal(full);
 assert.equal(new Set(choices).size,3);
 assert(choices.every(w=>bank.has(w)&&!recent.includes(w)));
 if(!full){
  assert.equal(new Set(choices.map(w=>topics.get(w))).size,3);
  assert(choices.some(w=>trained.has(w)));
  assert(choices.every(picker.has));
  choices.forEach(w=>seen.add(w));
  if(i<5)examples.push(choices);
 }else outside+=choices.filter(w=>!picker.has(w)).length;
 recent.push(...choices);if(recent.length>24)recent.splice(0,3);
}
assert(outside>0);
assert.equal(seen.size,picker.size);
console.log('Passed 3,000 deals with mixed pools, eight-deal cooldown, all everyday prompts reached and trained choice coverage.');
console.log(examples);
