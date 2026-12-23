// Run on a dedicated local worker, keeping pen events responsive.
importScripts('./ort.wasm.min.js');
ort.env.wasm.numThreads=1;
ort.env.wasm.wasmPaths=new URL('./',self.location.href).href;
const plane=224*224,channels=new Float32Array(3*plane);
const means=[.48145466,.4578275,.40821073],sds=[.26862954,.26130258,.27577711];
let model,labels,offsets;
async function bytes(name){
 const response=await fetch(name);
 if(!response.ok)throw Error(name+' unavailable');
 return response.arrayBuffer();
}
async function init(){
 const [network,table,bias]=await Promise.all([bytes('vision.onnx'),bytes('labels.bin'),bytes(new URL(self.location.href).searchParams.get('bias'))]);
 labels=new Float32Array(table);
 offsets=new Float32Array(bias);
 if(labels.length!==5000*512||offsets.length!==5000)throw Error('Incorrect text feature size');
 model=await ort.InferenceSession.create(network,{executionProviders:['wasm'],graphOptimizationLevel:'all'});
 postMessage({ready:true});
}
let queue=init().catch(e=>postMessage({error:String(e)}));
onmessage=({data:{id,mask}})=>{
 queue=queue.then(async()=>{
  if(!model)throw Error('Model unavailable');
  for(let k=0;k<3;k++)for(let i=0;i<plane;i++)channels[k*plane+i]=(1-mask[i]/255-means[k])/sds[k];
  const tensor=new ort.Tensor('float32',channels,[1,3,224,224]);
  const {image_embeds:output}=await model.run({pixel_values:tensor});
  const vector=output.data,norm=Math.hypot(...vector);
  const scores=new Float32Array(offsets.length);
  for(let w=0,j=0;w<scores.length;w++){
   let sum=0;
   for(let k=0;k<512;k++)sum+=labels[j++]*vector[k];
   scores[w]=100*sum/norm-offsets[w];
  }
  const embedding=Float32Array.from(vector,x=>x/norm);
  tensor.dispose();output.dispose();
  postMessage({id,scores,embedding},[scores.buffer,embedding.buffer]);
 }).catch(e=>postMessage({id,error:String(e)}));
};
