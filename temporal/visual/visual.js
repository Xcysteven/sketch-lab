// One causal GRU step per changed CLIP vector. Only the current round owns state.
function visualMemory(weights){
 const n=64,m=512,c=5000,gate=3*n;
 let pos=0;
 function take(size){const start=pos;pos+=size;return weights.subarray(start,pos);}
 const mean=take(m),std=take(m),input=take(gate*m),rec=take(gate*n),
       bi=take(gate),bh=take(gate),readout=take(c*n);
 if(pos!==weights.length)throw Error('Bad visual GRU checkpoint');
 const h=new Float32Array(n),x=new Float32Array(m),a=new Float32Array(gate),
       b=new Float32Array(gate),delta=new Float32Array(c);
 let previous=null,steps=0;
 function update(v){
  if(v?.length!==m)throw Error('Missing CLIP embedding');
  if(previous&&v.every((value,i)=>previous[i]===value))return delta;
  previous=v.slice();steps++;
  for(let j=0;j<m;j++)x[j]=(v[j]-mean[j])/std[j];
  // PyTorch packs reset, update and new gates, in that order.
  for(let i=0;i<gate;i++){
   let u=bi[i],w=bh[i];
   for(let j=0;j<m;j++)u+=input[i*m+j]*x[j];
   for(let j=0;j<n;j++)w+=rec[i*n+j]*h[j];
   a[i]=u;b[i]=w;
  }
  for(let j=0;j<n;j++){
   const r=1/(1+Math.exp(-a[j]-b[j])),z=1/(1+Math.exp(-a[n+j]-b[n+j]));
   h[j]=z*h[j]+(1-z)*Math.tanh(a[2*n+j]+r*b[2*n+j]);
  }
  for(let i=0,k=0;i<c;i++){
   let v=0;
   for(let j=0;j<n;j++)v+=h[j]*readout[k++];
   delta[i]=Math.max(-2,Math.min(2,v));
  }
  return delta;
 }
 return {update,reset(){h.fill(0);previous=null;steps=0;},get steps(){return steps;}};
}
