"""Independent calibration and evaluation originals. Keep all views of each drawing together."""
from samples import ROOT,HERE,WORK,RAW,WORDS,UNKNOWN,BANK
import sys,json,random
import numpy as np
import onnxruntime as ort
sys.path[:0]=[str(ROOT/'open5000'),str(ROOT)]
from measure import make_input,BUNDLE
from train250 import load_model
from train50 import pixels
import torch

def rows():
    seen=set()
    # Earlier bank calibration used only rows 0 through 3 of each original category.
    for i,word in enumerate(WORDS+UNKNOWN):
        folder=ROOT/'challenge/data' if i<50 else ROOT/'expanded/data' if i<100 else ROOT/'vocabulary250/data' if i<250 else RAW
        path=folder/(word+'.ndjson')
        items=path.read_text().splitlines()
        # Unrelated labels are partitioned by category, not merely by drawing.
        for j in (range(20) if i>=331 else range(6,14)):
            row=json.loads(items[j]);key=row['key_id']
            assert key not in seen and row['word']==word
            seen.add(key)
            strokes=row['drawing']
            fit=int(j<10) if i<331 else int((i-331)%2==0)
            for phase in ([1.,.55] if j%2==0 else [1.]):
                cut=strokes[-1][2][-1]*phase
                paths=[]
                for stroke in strokes:
                    n=sum(t<=cut for t in stroke[2])
                    if n:paths.append([a[:n] for a in stroke])
                if not paths:continue
                yield i,fit,phase,key,*make_input(paths)
if __name__=='__main__':
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=4
    opt.inter_op_num_threads=1
    sess=ort.InferenceSession(str(BUNDLE/'vision.onnx'),opt,providers=['CPUExecutionProvider'])
    torch.set_num_threads(3)
    mean=np.array([.48145466,.4578275,.40821073],np.float32)[:,None,None]
    std=np.array([.26862954,.26130258,.27577711],np.float32)[:,None,None]
    y,fit,phase,ids,x,t=map(np.stack,zip(*rows()))
    z=[]
    for i,im in enumerate(x):
        a=(1-im.astype(np.float32)/255-mean)/std
        v=sess.run(None,{'pixel_values':a[None]})[0][0]
        z.append(v/np.linalg.norm(v))
        if i%400==0:print(i,len(y),flush=True)
    base=load_model()
    with torch.inference_mode():
        cnn=torch.cat([base(pixels(b)) for b in torch.from_numpy(t).split(128)]).numpy()/1.036950634638824
    np.savez(WORK/'views.npz',y=y,fit=fit,phase=phase,ids=ids,x=t,vectors=np.stack(z),base=cnn)
    print('Saved',len(y),len(set(ids)),flush=True)
