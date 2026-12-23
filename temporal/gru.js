// Inputs describe evidence for the current leader. No target or prompt IDs.
function evidence(){
  let prev=null, changes=0, streak=0, still=0;
  return (ink,ranked,hint)=>{
    const b=ranked[0],same=prev?.word===b.word, fresh=prev?.ink!==ink;
    if(fresh)changes++;
    still=fresh?0:still+1;
    // Do not let a long pause turn into arbitrarily many new observations.
    if(still>3)return null;
    streak=same?streak+Number(fresh):1;
    const raw=Math.log(Math.max(1e-9,b.raw)),score=Math.log(Math.max(1e-9,b.score));
    const margin=Math.log(Math.min(20,b.score/Math.max(1e-12,ranked[1]?.score||0)));
    const x=[raw,score,margin,Math.log1p(20*b.shape),Math.log1p(20*b.peak),
      +b.specialist,+hint,+same,+fresh,Math.log1p(Math.min(40,changes)),
      Math.log1p(Math.min(10,streak)),same?score-prev.score:0,same?margin-prev.margin:0];
    prev={word:b.word,ink,score,margin};
    return x;
  };
}
// PyTorch packs the reset, update and candidate weights in that order.
function recurrentGate(model){
  const {weights:w,mean,std,hidden:n}=model;
  const sigmoid=x=>1/(1+Math.exp(-x));
  const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
  let h=Array(n).fill(0),score=0;
  const step=evidence();
  return (ink,ranked,hint)=>{
    const x=step(ink,ranked,hint);
    if(!x)return score;
    const input=x.map((v,i)=>(v-mean[i])/std[i]);
    const a=w['gru.weight_ih_l0'].map((row,i)=>dot(row,input)+w['gru.bias_ih_l0'][i]);
    const b=w['gru.weight_hh_l0'].map((row,i)=>dot(row,h)+w['gru.bias_hh_l0'][i]);
    h=h.map((v,i)=>{
      const r=sigmoid(a[i]+b[i]),z=sigmoid(a[n+i]+b[n+i]);
      const candidate=Math.tanh(a[2*n+i]+r*b[2*n+i]);
      return z*v+(1-z)*candidate;
    });
    score=sigmoid(dot(w['out.weight'][0],h)+w['out.bias'][0]);
    return score;
  };
}
