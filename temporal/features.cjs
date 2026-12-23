const fs=require('node:fs'),path=require('node:path');
const work=path.resolve(__dirname,'../../../work/gru');
const {evidence}=Function(fs.readFileSync(__dirname+'/gru.js','utf8')+';return {evidence}')();
for(const j of process.argv.slice(2)){
 const rows=JSON.parse(fs.readFileSync(path.join(work,j+'.top')));
 const seq=rows.map(({word,id,mode,trace})=>{
  const step=evidence(),frames=[];
  for(const [,ink,ranked] of trace){
   const x=step(ink,ranked,mode==='length');
   if(x)frames.push([x,+(ranked[0].word===word),+ranked[0].specialist]);
  }
  return {id,frames};
 });
 fs.writeFileSync(path.join(work,j+'.seq'),JSON.stringify(seq));
}
