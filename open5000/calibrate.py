"""Estimate per-label background responses and report single-frame top-1 accuracy."""
from pathlib import Path
import numpy as np
import json
from encode import WORDS,BUNDLE,HERE

raw=np.load(HERE.parents[2]/'work/large/measures.npz')
labels=np.fromfile(BUNDLE/'labels.bin','<f4').reshape(len(WORDS),512)
lens=np.array([len(x.replace(' ','')) for x in WORDS])
fit=raw['split']==0
v=raw['vectors']
similarity=100*np.einsum('ij,kj->ik',v,labels,optimize=False)
assert np.isfinite(similarity).all()
offsets=.85*similarity[fit].mean(0)
offsets.astype('<f4').tofile(BUNDLE/'offsets.bin')
z=similarity[~fit]-offsets
y=raw['y'][~fit]
cnn=raw['cnn'][~fit]
p=np.exp(cnn-cnn.max(1,keepdims=True))
p/=p.sum(1,keepdims=True)
z[:,:250]+=1.5*np.log1p(20*p)
soft=np.exp((z-z.max(1,keepdims=True))/.85)
soft/=soft.sum(1,keepdims=True)
report={}
for group,take in [('original',y<250),('added',y>=250)]:
    data=report[group]={'words':len(set(y[take])),'drawings':int(take.sum())}
    for mode,cutoff in [('length',.045),('visual',.18)]:
        probs=soft if mode=='visual' else np.where(lens[None,:]==lens[y,None],soft,0)
        hit=probs.argmax(1)==y
        over=(probs.max(1)>=cutoff)&take
        data[mode]=dict(top1=int(hit[take].sum()),above_cutoff=int(over.sum()),correct_above=int(hit[over].sum()))
print(report)
(HERE/'results.json').write_text(json.dumps(report,indent=2)+'\n')
