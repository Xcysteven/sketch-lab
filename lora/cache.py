"""Cache frozen activations entering the last two adapted portions of CLIP ViT-B/32."""
from pathlib import Path
import sys,time,os,json
import onnx,onnxruntime as ort
import numpy as np
from onnx import helper,TensorProto,numpy_helper
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORK=ROOT.parents[1]/'work/lora'
WORK.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'transfer'))
from features import WORDS,UNKNOWN,BUNDLE,data,make_input

def session():
    m=onnx.load(BUNDLE/'vision.onnx')
    # Frozen MLP input to fc2 and the residual stream after the penultimate block.
    names=['/vision_model/encoder/layers.10/mlp/activation_fn/Mul_1_output_0',
           '/vision_model/encoder/layers.10/Add_1_output_0']
    for name,d in zip(names,[3072,768]):
        m.graph.output.append(helper.make_tensor_value_info(name,TensorProto.FLOAT,[1,50,d]))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=5;opts.inter_op_num_threads=1
    return ort.InferenceSession(m.SerializeToString(),opts,providers=['CPUExecutionProvider']),names

def extract():
    s,names=session();t=time.monotonic()
    mean=np.array([.48145466,.4578275,.40821073],np.float32)[:,None,None]
    std=np.array([.26862954,.26130258,.27577711],np.float32)[:,None,None]
    for i,word in enumerate(WORDS+UNKNOWN):
        dest=WORK/f'{i:03}.npy'
        if dest.exists():continue
        items=data(i,word,0,30 if i<len(WORDS) else 24)
        rows=[];keys=[]
        for j,item in enumerate(items):
            for frac in ([1.,.55] if j%6==0 else [1.]):
                strokes=item['drawing']
                cut=frac*strokes[-1][2][-1]
                paths=[]
                for stroke in strokes:
                    count=sum(t<=cut for t in stroke[2])
                    if count:paths.append([a[:count] for a in stroke])
                im,_=make_input(paths)
                pix=(1-im.astype('float32')/255-mean)/std
                act,res=s.run(names,{'pixel_values':pix[None]})
                rows.append(np.concatenate([act[0],res[0]],axis=1).astype('float16'))
                keys.append(item['key_id'])
        ref=np.load(WORK.parent/'transfer'/f'hidden-{i:03}.npz')
        assert list(ref['ids'])==keys[:28] and str(ref['word'])==word
        if i<len(WORDS):
            check=np.load(WORK.parent/'transfer'/f'confirm-{i:03}.npz')
            assert list(check['ids'])==keys[28:] and len(keys)==35
        a=np.stack(rows);assert np.isfinite(a).all()
        tmp=dest.with_suffix('.tmp.npy')
        np.save(tmp,a);tmp.replace(dest)
        if i%20==0:print(i,word,round(time.monotonic()-t,1),flush=True)
    print('Done',flush=True)
if __name__=='__main__':extract()
