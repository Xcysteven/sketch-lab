"""Word-disjoint CLIP residual GRUs. No existing GRU, CNN, fitted offsets or personal weights."""
from pathlib import Path
import copy,json,sys,time
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
WORK=ROOT.parents[1]/'work'
CACHE=WORK/'unseen'
CACHE.mkdir(exist_ok=True,parents=True)
ASSETS=ROOT/'simulator/dist/open'
BANK=(ROOT/'open5000/words.txt').read_text().splitlines()
WORDS=(ROOT/'specialist/words.txt').read_text().splitlines()
INDEX=torch.tensor([BANK.index(w) for w in WORDS])
TEXT=torch.from_numpy(np.fromfile(ASSETS/'labels.bin','<f4').reshape(-1,512))
FOLDS=[[WORDS.index(w) for w in group] for group in json.loads((ROOT/'transfer/folds.json').read_text())]
assert len(FOLDS)==5 and sorted(sum(FOLDS,[]))==list(range(331))
SMALL=[15,16,20,21,22]
torch.set_num_threads(4)
def save(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def split(f):
    test=FOLDS[f];valid=FOLDS[(f+1)%5]
    train=sorted(set(range(len(WORDS)))-set(test+valid))
    assert not set(train)&set(valid+test) and not set(valid)&set(test)
    return train,valid,test
def dense():
    seq={};traces={}
    for j in range(15,23):
        src=WORK/'gru'
        rows=json.loads((src/f'{j}.json').read_text())
        vec=torch.from_numpy(np.fromfile(src/f'{j}.vec','<f4').reshape(-1,512))
        assert len(rows)==len(WORDS)
        for i,r in enumerate(rows):
            assert r['word']==WORDS[i]
            frames=[];trace=[];prev=None
            for ms,k,sig in r['trace']:
                if prev is None or not torch.equal(prev,vec[k]):
                    prev=vec[k];frames.append(prev)
                trace.append((ms,len(frames)-1,sig))
            seq[i,j]=(str(r['id']),torch.stack(frames))
            traces[i,j]=trace
    assert len({key for key,x in seq.values()})==len(seq)
    return seq,traces
def expand(seq):
    for i,w in enumerate(WORDS):
        with np.load(CACHE/f'{i:03}.npz') as d:
            assert str(d['word'])==w and len(d['ids'])==50
            xs=torch.from_numpy(d['x']).split(d['sizes'].tolist())
            for j,(key,x) in enumerate(zip(d['ids'],xs)):
                assert torch.isfinite(x).all() and torch.allclose(x.norm(dim=1),torch.ones(len(x)),atol=1e-5)
                if (i,j) in seq:
                    assert seq[i,j][0]==key and torch.equal(seq[i,j][1],x)
                seq[i,j]=(str(key),x)
    assert len(seq)==len({key for key,x in seq.values()})==16550
    save(HERE/'dataset.json',dict(categories=len(WORDS),drawings=len(seq),frames=sum(len(x) for _,x in seq.values()),
        singleFrame=sum(len(x)==1 for _,x in seq.values()),dense=331*8,
        sparse=331*42,byWord={w:[seq[i,j][0] for j in range(50)] for i,w in enumerate(WORDS)}))
class GRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(512,64,batch_first=True)
        self.direction=nn.Linear(64,512,bias=False)
        nn.init.zeros_(self.direction.weight)
    def forward(self,x):
        return self.direction(self.gru(F.dropout(x,p=.2,training=self.training))[0])
def batches(seq,classes,rows,size=128):
    # Contiguous length buckets avoid expensive padding. Shuffle samples in each bucket.
    groups={}
    for label,i in enumerate(classes):
        for j in rows:
            x=seq[i,j][1];groups.setdefault((len(x)-1)//5,[]).append((x,label))
    for key,group in groups.items():
        for k in range(0,len(group),size):
            chunk=group[k:k+size]
            x=pad_sequence([r[0] for r in chunk],batch_first=True)
            n=torch.tensor([len(r[0]) for r in chunk])
            y=torch.tensor([r[1] for r in chunk])
            mask=torch.arange(x.size(1))[None,:]<n[:,None]
            yield x,y,mask
def training_data(seq,classes,rows,mean,std,center):
    tab=TEXT[INDEX[classes]]
    batches_out=[]
    for x,y,mask in batches(seq,classes,rows,256):
        z=((x-center)@tab.T)*(100/.85)
        batches_out.append(((x-mean)/std,y,mask,z))
    return batches_out
def fit(seq,f,shots):
    torch.manual_seed(401+f)
    train,valid,test=split(f)
    rows=SMALL if shots==5 else list(range(50))
    tr=[seq[i,j] for i in train for j in rows]
    fit_ids={k for k,x in tr}
    assert len(fit_ids)==len(train)*shots
    assert not fit_ids.intersection(k for (i,j),(k,x) in seq.items() if i in valid+test)
    # All arms use the exact same training-only calibration, based on five finals.
    center=.85*torch.stack([seq[i,j][1][-1] for i in train for j in SMALL]).mean(0)
    x=torch.cat([x for key,x in tr]);mean=x.mean(0);std=x.std(0).clamp_min(.001)
    frames=len(x);del x
    train_data=training_data(seq,train,rows,mean,std,center)
    val_data=training_data(seq,valid,list(range(15,23)),mean,std,center)
    tx=TEXT[INDEX[train]];origin=tx.mean(0);tx=tx-origin
    vx=TEXT[INDEX[valid]]-origin
    model=GRU()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03)
    history=[];best=float('inf');strengths=[.25,.5,.75,1.]
    for epoch in range(1,13):
        model.train()
        for b in torch.randperm(len(train_data)):
            x,y,mask,z=train_data[b]
            for ix in torch.randperm(len(x)).split(128):
                m=mask[ix]
                delta=model(x[ix])[m]@tx.T
                score=z[ix][m]+delta.clamp(-2,2)
                labels=y[ix,None].expand_as(m)[m]
                loss=F.cross_entropy(score,labels,reduction='none')+.03*delta.square().mean(1)
                # Give an original one vote regardless of its duration or sampling rate.
                weights=(m.float()/m.sum(1,keepdim=True))[m]
                loss=(loss*weights).sum()/len(ix)
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval()
        with torch.inference_mode():
            losses=torch.zeros(len(strengths))
            for x,y,m,z in val_data:
                delta=model(x)[m]@vx.T
                target=y[:,None].expand_as(m)[m]
                weights=(m.float()/m.sum(1,keepdim=True))[m]
                for s,scale in enumerate(strengths):
                    losses[s]+=(F.cross_entropy(z[m]+(scale*delta).clamp(-2,2),target,reduction='none')*weights).sum()
            losses/=len(valid)*8
            history.append(losses.tolist())
            if losses.min().item()<best:
                best=losses.min().item();chosen=epoch;strength=strengths[int(losses.argmin())]
                state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    name=f'fold-{f}-{shots}'
    # Only after selection do we project onto the full English vocabulary.
    with torch.no_grad():
        readout=strength*((TEXT-origin)@model.direction.weight)
        bias=(TEXT@center)*100
        arrays=[mean,std,*model.gru.parameters(),readout]
        buf=torch.cat([a.flatten() for a in arrays]).numpy().astype('<f4')
        assert len(buf)==432000 and np.isfinite(buf).all()
        buf.tofile(HERE/(name+'.bin'))
        bias.numpy().astype('<f4').tofile(HERE/f'fold-{f}.bias')
    torch.save(dict(state=state,mean=mean,std=std,center=center,strength=strength,origin=origin),CACHE/(name+'.pt'))
    save(HERE/(name+'.json'),dict(fold=f,shots=shots,drawings=len(tr),frames=frames,
        train=[WORDS[i] for i in train],validation=[WORDS[i] for i in valid],test=[WORDS[i] for i in test],
        epoch=chosen,strength=strength,scales=strengths,validationLoss=history))
    print(name,'trained',len(tr),'drawings',frames,'steps; selected',chosen,strength,flush=True)
if __name__=='__main__':
    seq,traces=dense()
    for shots in map(int,sys.argv[1:] or [5,50]):
        if shots==50:expand(seq)
        for f in range(5):fit(seq,f,shots)
