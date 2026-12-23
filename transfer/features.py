"""Expose the input to CLIP ViT-B/32's actual image projection without changing the live model."""
from pathlib import Path
import json,sys,time
import numpy as np
import onnx,onnxruntime as ort
from onnx import helper,TensorProto,numpy_helper
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORK=ROOT.parents[1]/'work/transfer'
WORK.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(ROOT/'specialist'),str(ROOT/'open5000'),str(ROOT)]
from samples import WORDS,UNKNOWN,RAW,BANK
from measure import make_input,BUNDLE

def export():
    model=onnx.load(BUNDLE/'vision.onnx')
    weights={w.name:w for w in model.graph.initializer}
    product=next(n for n in model.graph.node if n.op_type=='MatMulInteger' and 'image_embeds_output_quantized' in n.output)
    quant=next(n for n in model.graph.node if product.input[0] in n.output)
    assert quant.op_type=='DynamicQuantizeLinear'
    get=lambda key:numpy_helper.to_array(weights[key]).astype('float32')
    w=(get(product.input[1])-get(product.input[3]))*get(product.input[1].replace('_quantized','_scale'))
    assert w.shape==(768,512)
    np.save(WORK/'projection.npy',w)
    # Dequantize activation values to match the shipped model at initialization.
    model.graph.node.append(helper.make_node('DequantizeLinear',list(quant.output),['hidden']))
    model.graph.output.append(helper.make_tensor_value_info('hidden',TensorProto.FLOAT,['batch_size',768]))
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=5
    opts.inter_op_num_threads=1
    return ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider']),w

def data(i,word,start=0,stop=24):
    d=ROOT/'challenge/data' if i<50 else ROOT/'expanded/data' if i<100 else ROOT/'vocabulary250/data' if i<250 else RAW
    return [json.loads(s) for s in (d/(word+'.ndjson')).read_text().splitlines()[start:stop]]

def run(confirm=False):
    sess,w=export()
    mean=np.array([.48145466,.4578275,.40821073],np.float32)[:,None,None]
    std=np.array([.26862954,.26130258,.27577711],np.float32)[:,None,None]
    t=time.monotonic();seen=set();error=0
    for i,word in enumerate(WORDS if confirm else WORDS+UNKNOWN):
        dst=WORK/(('confirm-' if confirm else 'hidden-')+f'{i:03}.npz')
        if dst.exists():continue
        items=data(i,word,24,30) if confirm else data(i,word)
        assert len(items)==(6 if confirm else 24)
        x=[];ids=[];partial=[]
        for j,row in enumerate(items):
            assert row['word']==word and row['key_id'] not in seen
            seen.add(row['key_id'])
            for fraction in ([1.,.55] if j%6==0 else [1.]):
                strokes=row['drawing']
                cutoff=fraction*strokes[-1][2][-1]
                paths=[]
                for s in strokes:
                    n=sum(v<=cutoff for v in s[2])
                    if n:paths.append([a[:n] for a in s])
                if not paths:continue
                im,_=make_input(paths)
                a=(1-im.astype('float32')/255-mean)/std
                original,hidden=sess.run(['image_embeds','hidden'],{'pixel_values':a[None]})
                if j==0:
                    rebuilt=np.einsum('ij,jk->ik',hidden,w,optimize=False)
                    error=max(error,float(np.abs(rebuilt-original).max()))
                    assert error<.0001,error
                x.append(hidden[0]);ids.append(row['key_id']);partial.append(fraction<1)
        assert np.isfinite(x).all()
        np.savez(dst,x=x,ids=ids,partial=partial,word=word)
        if i%15==0:print(i,word,round(time.monotonic()-t,1),'s max error',error,flush=True)
    print('done',len(seen),error,flush=True)
if __name__=='__main__':run('--confirm' in sys.argv)
