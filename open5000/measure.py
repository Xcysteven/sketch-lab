"""Compare full-drawing rankings for earlier classes and previously unsupported prompts."""
from pathlib import Path
import sys,json,random
import numpy as np
import onnxruntime as ort
from PIL import Image,ImageDraw
import torch
from encode import WORDS,BUNDLE,HERE
sys.path.insert(0,str(HERE.parent))
from train250 import load_model
from train50 import pixels
from sketch import render,normalize
from words250 import CACHE,ROOT
WORK=CACHE.parent/'large'
def make_input(strokes):
    points=[p for x,y,t in strokes for p in zip(x,y)]
    x,y=zip(*points)
    w=max(x)-min(x)
    h=max(y)-min(y)
    k=188/max(w,h,1)
    im=Image.new('L',(224,224))
    draw=ImageDraw.Draw(im)
    for x1,y1,_ in strokes:
        path=[((a-min(x)-w/2)*k+112,(b-min(y)-h/2)*k+112) for a,b in zip(x1,y1)]
        draw.line(path,fill=255,width=7,joint='curve')
        for a,b in (path[0],path[-1]):
            draw.ellipse((a-3,b-3,a+3,b+3),255)
    return np.asarray(im),np.asarray(normalize(render(strokes,1,4)))

def images():
    for i,w in enumerate(WORDS):
        if i<250:
            dirs=[ROOT/('challenge/data' if i<50 else 'expanded/data' if i<100 else 'vocabulary250/data')]
        else:
            dirs=[ROOT/'challenge/data',ROOT/'data',CACHE/'raw']
        p=next((d/(w+'.ndjson') for d in dirs if (d/(w+'.ndjson')).exists()),None)
        if not p:continue
        for j,s in enumerate(p.open()):
            if j>=(4 if i<250 else 12):break
            row=json.loads(s)
            assert row['word']==w
            yield i,j%2,*make_input(row['drawing'])

def embed():
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=5
    opt.inter_op_num_threads=1
    sess=ort.InferenceSession(str(BUNDLE/'vision.onnx'),opt,providers=['CPUExecutionProvider'])
    torch.set_num_threads(3)
    net=load_model()
    mean=np.array([.48145466,.4578275,.40821073],np.float32)[:,None,None]
    std=np.array([.26862954,.26130258,.27577711],np.float32)[:,None,None]
    y,split,x,t=map(np.stack,zip(*images()))
    print('Images',len(y),len(set(y[y>=250])),flush=True)
    z=[]
    for i,im in enumerate(x):
        a=(1-im.astype(np.float32)/255-mean)/std
        v=sess.run(None,{'pixel_values':a[None]})[0][0]
        z.append(v/np.linalg.norm(v))
        if i%200==0:print(i,flush=True)
    with torch.inference_mode():
        cnn=torch.cat([net(pixels(b)) for b in torch.from_numpy(t).split(128)]).numpy()/1.036950634638824
    np.savez(WORK/'measures.npz',y=y,split=split,vectors=np.stack(z),cnn=cnn)

if __name__=='__main__':embed()
