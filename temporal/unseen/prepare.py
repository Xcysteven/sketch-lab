"""Assemble 50 distinct recordings per word, reusing exact frozen CLIP outputs."""
from pathlib import Path
import sys,json,time,random
import numpy as np
import onnxruntime as ort
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
WORK=ROOT.parents[1]/'work'
OUT=WORK/'unseen'
OUT.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(ROOT/'specialist'))
from samples import WORDS,RAW
def items(i,w):
    d=ROOT/'challenge/data' if i<50 else ROOT/'expanded/data' if i<100 else ROOT/'vocabulary250/data' if i<250 else RAW
    records={}
    for file in [d/(w+'.ndjson'),ROOT/'data'/(w+'.ndjson')]:
        if len(records)>=50:break
        for line in file.open():
            row=json.loads(line)
            assert row['word']==w
            records.setdefault(row['key_id'],row)
            if len(records)==50:break
    assert len(records)==50
    return list(records.values())
def mask(strokes,cut):
    paths=[]
    for x,y,t in strokes:
        n=sum(v<=cut for v in t)
        if n:paths.append(list(zip(x[:n],y[:n])))
    if not paths:return
    X,Y=zip(*(p for path in paths for p in path))
    x0,y0=min(X),min(Y)
    w,h=max(X)-x0,max(Y)-y0
    if max(w,h)<8:return
    k=188/max(w,h)
    img=Image.new('L',(224,224))
    draw=ImageDraw.Draw(img)
    for path in paths:
        pts=[((a-x0-w/2)*k+112,(b-y0-h/2)*k+112) for a,b in path]
        draw.line(pts,fill=255,width=7,joint='curve')
        for a,b in (pts[0],pts[-1]):draw.ellipse((a-3,b-3,a+3,b+3),255)
    return np.asarray(img)
def run():
    start=time.monotonic()
    opt=ort.SessionOptions();opt.intra_op_num_threads=5;opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(ROOT/'simulator/dist/open/vision.onnx'),opt,providers=['CPUExecutionProvider'])
    mean=np.array([.48145466,.4578275,.40821073],np.float32)[:,None,None]
    std=np.array([.26862954,.26130258,.27577711],np.float32)[:,None,None]
    projection=np.load(WORK/'transfer/projection.npy')
    dense={}
    for j in range(15,23):
        p=WORK/'gru'
        rows=json.loads((p/f'{j}.json').read_text())
        v=np.fromfile(p/f'{j}.vec','<f4').reshape(-1,512)
        for row in rows:
            ix=list(dict.fromkeys(i for _,i,_ in row['trace']))
            dense[row['id']]=v[ix]
    seen=set();calls=0
    for i,w in enumerate(WORDS):
        rows=items(i,w);ids=[row['key_id'] for row in rows]
        assert not seen.intersection(ids);seen.update(ids)
        dest=OUT/f'{i:03}.npz'
        if dest.exists():
            with np.load(dest) as old:assert list(old['ids'])==ids
            continue
        saved={}
        for prefix in ['hidden','confirm']:
            with np.load(WORK/'transfer'/f'{prefix}-{i:03}.npz') as f:
                assert str(f['word'])==w
                vec=np.einsum('ij,jk->ik',f['x'],projection,optimize=False)
                vec/=np.linalg.norm(vec,axis=1,keepdims=True)
                for key,partial,v in zip(f['ids'],f['partial'],vec):
                    saved[str(key),.55 if partial else 1.]=v
        seq=[];sizes=[]
        for j,row in enumerate(rows):
            key=row['key_id']
            if key in dense:
                arr=dense[key]
                assert (15<=j<=22) and np.max(np.abs(arr[-1]-saved[key,1.]))<1e-4,(i,j)
            else:
                path=row['drawing'];end=path[-1][2][-1]
                rng=random.Random('sketch-lab-'+str(key))
                frames=[];previous=None
                for frac in (rng.uniform(.22,.42),.55 if (key,.55) in saved else rng.uniform(.55,.8),1.):
                    if (key,frac) in saved:
                        frames.append(saved[key,frac]);continue
                    im=mask(path,frac*end)
                    if im is None or np.array_equal(previous,im):continue
                    previous=im
                    a=(1-im.astype('float32')/255-mean)/std
                    v=session.run(None,{'pixel_values':a[None]})[0][0]
                    frames.append(v/np.linalg.norm(v));calls+=1
                arr=np.stack(frames)
            keep=np.r_[True,np.any(arr[1:]!=arr[:-1],axis=1)]
            seq.append(arr[keep]);sizes.append(int(keep.sum()))
        x=np.concatenate(seq)
        assert np.isfinite(x).all() and min(sizes)>0
        tmp=dest.with_suffix('.tmp.npz')
        np.savez(tmp,word=w,ids=ids,x=x,sizes=sizes)
        tmp.replace(dest)
        if i%10==0:print(i,w,calls,round(time.monotonic()-start,1),flush=True)
    print('Complete',len(seen),calls,flush=True)
if __name__=='__main__':run()
