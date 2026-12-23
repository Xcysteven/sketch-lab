"""Balance object frequencies and add procedurally varied open-book outlines."""
from copy import deepcopy
import random
import math
import numpy as np
import torch
from torch.nn import functional as F
from words100 import CACHE, OUT, WORDS, KNOWN, OLD, FOCUS
from train100 import load_model
from train50 import pixels
from sketch import render, normalize


def open_books(count):
    rng=random.Random(114)
    def one():
        # Two page edges meeting at a variable gutter, with optional spine and text.
        w,h=rng.uniform(150,245),rng.uniform(85,178)
        mid=rng.uniform(.37,.63)*w
        skew=rng.uniform(-.17,.17)
        slope=rng.uniform(-.12,.12)
        curl=rng.uniform(.05,.35)*h
        marks=[]
        def point(x,y):
            return (x+skew*y+rng.uniform(-2,2),y+slope*x+rng.uniform(-2,2))
        def path(coords):
            marks.append([point(*pt) for pt in coords])
        def page(x,y,span,bow):
            return [(x+span*i/16,y-bow*math.sin(i*math.pi/16)) for i in range(17)]
        for left,width in [(0,mid),(mid,w-mid)]:
            bow=curl*rng.uniform(.6,1.4)
            path(page(left,0,width,bow))
            path(page(left,h,width,bow*rng.uniform(.45,1.3)))
        for x in [0,w]+([mid] if rng.random()<.66 else []):
            path([(x,0),(x+rng.uniform(-5,5),.6*h),(x,h)])
        for x,width in [(0,mid),(mid,w-mid)]:
            for k in range(rng.randint(0,6)):
                y=h*(.1+k*.14)
                path([(x+.14*width,y),(x+.48*width,y-curl*.24),(x+rng.uniform(.58,.9)*width,y)])
        strokes=[]
        t=0
        for mark in marks:
            xs,ys=zip(*mark)
            strokes.append([xs,ys,list(range(t,t+len(xs)))])
            t+=len(xs)
        return np.asarray(normalize(render(strokes,1,rng.choice([3,4,5,6,7]))))
    return torch.from_numpy(np.stack([one() for _ in range(count)]))


def refine():
    torch.set_num_threads(5)
    torch.manual_seed(311)
    net=load_model()
    original=deepcopy(net.state_dict())
    groups=[torch.from_numpy(np.load(CACHE/(w+'.npy'))) for w in WORDS]
    outside=torch.cat([torch.from_numpy(np.load(OLD/(w+'.npy'))).flatten(0,1) for w in ('outside','test')])
    synthetic=open_books(360)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0004)
    for epoch,rate in enumerate([.0005,.00035,.0002],1):
        net.train()
        optimizer.param_groups[0]['lr']=rate
        images,labels=[],[]
        for i,group in enumerate(groups):
            # Sample every class equally. Rotate through the larger focus pools.
            n=600
            if WORDS[i]=='book':
                images.append(synthetic[(epoch-1)*120:epoch*120])
                n-=120
            picks=torch.randperm(len(group))[:n]
            if len(picks)<n:
                picks=torch.cat([picks,torch.randperm(len(group))[:n-len(picks)]])
            stages=torch.tensor([0,1,1,2,2,3,3,3,3])[torch.randint(9,(n,))]
            images.append(group[picks,stages])
            labels.extend([i]*600)
        x=torch.cat(images)
        y=torch.tensor(labels)
        for ids in torch.randperm(len(x)).split(192):
            k=len(ids)//5
            batch=torch.cat([x[ids],outside[torch.randint(len(outside),(k,)),torch.randint(1,4,(k,))]])
            inputs=pixels(batch)
            if torch.rand(())<.5:
                inputs=inputs.flip(-1)
            z=net(inputs)
            loss=F.cross_entropy(z[:len(ids)],y[ids])-.25*F.log_softmax(z[len(ids):],dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print('Balanced epoch',epoch,flush=True)
    # Average with the first pass to retain its recall on real sketches.
    save_average(original,net.state_dict())


def save_average(original,updated):
    weights={k:original[k].lerp(value,.5) if value.is_floating_point() else value
             for k,value in updated.items()}
    torch.save(dict(words=WORDS,weights=weights),OUT/'shape100.pt')


if __name__=='__main__':
    refine()
