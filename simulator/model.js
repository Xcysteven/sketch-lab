// Inference for the exported PyTorch Sequential model. Batch normalization is
// folded into each convolution at export. Tensor layout is channels, y, x.
function loadModel(rule) {
  const binary=atob(rule.weights), bytes=new Uint8Array(binary.length);
  for (let i=0;i<binary.length;i++) bytes[i]=binary.charCodeAt(i);
  const data=new Float32Array(bytes.buffer);
  let pos=0;
  function take(n) { const a=data.subarray(pos,pos+n); pos+=n;return a; }
  let c=1,side=32;
  const blocks=[16,32,48].map(out=>{
    const n=side,m=n/2,input=c,pitch=n+2;
    const w=take(out*input*9), b=take(out);
    const padded=new Float32Array(input*pitch*pitch), result=new Float32Array(out*m*m);
    const plane=new Float32Array(n*n);
    side=m;c=out;
    return function forward(x) {
      for(let k=0;k<input;k++)for(let y=0;y<n;y++){
        let row=(k*n+y)*n, dest=(k*pitch+y+1)*pitch+1;
        for(let i=0;i<n;i++) padded[dest+i]=x[row+i];
      }
      let weight=0,write=0;
      for(let j=0;j<out;j++) {
        plane.fill(b[j]);
        for(let k=0;k<input;k++) {
          const a=w[weight++],d=w[weight++],e=w[weight++],f=w[weight++],g=w[weight++],h=w[weight++],
            l=w[weight++],q=w[weight++],r=w[weight++];
          let p=k*pitch*pitch,s=0;
          for(let y=0;y<n;y++,p+=2) for(let col=0;col<n;col++,p++,s++) {
            plane[s]+=padded[p]*a+padded[p+1]*d+padded[p+2]*e+
              padded[p+pitch]*f+padded[p+pitch+1]*g+padded[p+pitch+2]*h+
              padded[p+2*pitch]*l+padded[p+2*pitch+1]*q+padded[p+2*pitch+2]*r;
          }
        }
        for(let y=0;y<n;y+=2) for(let col=0;col<n;col+=2) {
          const p=y*n+col;
          result[write++]=Math.max(0,plane[p],plane[p+1],plane[p+n],plane[p+n+1]);
        }
      }
      return result;
    };
  });
  const w=take(rule.classes*768),b=take(rule.classes);
  if (pos!==data.length) throw Error('Incorrect checkpoint length');
  function extract(x){
    for(const forward of blocks)x=forward(x);
    const logits=Array.from(b,(bias,i)=>{
      let s=bias;
      for(let k=0;k<768;k++)s+=x[k]*w[i*768+k];
      return s/rule.temperature;
    });
    return {logits,vector:centerFeature(x,rule.center)};
  }
  const predict=(x,head)=>classify(extract(x),head);
  predict.extract=extract;
  return predict;
}
function newPolicy(){
  let pending='',since=0,last=-Infinity,lastInk='',spoken=[];
  return {
    spoken,reset(){pending='';},
    observe(ms,ink,best,threshold) {
      const floor=spoken.length>=2?Math.max(.95,threshold):threshold;
      if(!best||!ink||best.score<floor||spoken.length>=20||lastInk===ink||spoken.some(g=>g.word===best.word)){
        pending='';return null;
      }
      if(best.word!==pending){pending=best.word;since=ms;return null;}
      if(ms<1000||ms-since<500||ms-last<1500)return null;
      const g={word:best.word,score:best.score,ms};
      spoken.push(g);last=ms;lastInk=ink;pending='';return g;
    },
    get pending(){return pending;}
  };
}

// The drawing prompts are sampled separately. The ranker always considers
// the whole vocabulary, using only the number of letters as a filter.
function dealWords(vocabulary, previous=[]) {
  const pool=vocabulary.filter(w=>!previous.includes(w));
  const result=[];
  while(result.length<3)result.push(pool.splice(Math.floor(Math.random()*pool.length),1)[0]);
  return result;
}
function rankWords(probabilities,vocabulary,length) {
  return vocabulary.map((word,i)=>({word,score:probabilities[i]}))
    .filter(c=>!length||c.word.length===length).sort((a,b)=>b.score-a.score);
}
