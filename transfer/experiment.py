"""Five independent word-held-out runs. No specialist, learned guessing gate or production offsets."""
from pathlib import Path
import json,random,time
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORK=ROOT.parents[1]/'work/transfer'
BANK=(ROOT/'open5000/words.txt').read_text().splitlines()
WORDS=(ROOT/'specialist/words.txt').read_text().splitlines()
TEXT=torch.from_numpy(np.fromfile(ROOT/'simulator/dist/open/labels.bin','<f4').reshape(len(BANK),512))
LENGTH=torch.tensor([len(w.replace(' ','')) for w in BANK])
LABEL=torch.tensor([BANK.index(w) for w in WORDS])
SEED=817
ORDER=list(range(len(WORDS)))
random.Random(SEED).shuffle(ORDER)
FOLDS=[ORDER[i::5] for i in range(5)]
torch.set_num_threads(4)
assert len(set(WORDS))==331 and len(set(BANK))==5000 and torch.isfinite(TEXT).all()
assert torch.allclose(TEXT.norm(dim=1),torch.ones(len(BANK)),atol=1e-5)
def save(name,obj):
    (HERE/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def load():
    xs=[];ids=[];part=[];cats=[];row=[]
    for i,word in enumerate(WORDS):
        with np.load(WORK/f'hidden-{i:03}.npz') as d:
            assert str(d['word'])==word
            xs.append(d['x']);ids.extend(d['ids']);part.extend(d['partial'])
            cats.extend([i]*len(d['x']))
            row.extend((np.cumsum(~d['partial'])-1).tolist())
    assert len(set(ids))==len(WORDS)*24
    return (torch.from_numpy(np.concatenate(xs)),torch.tensor(cats),torch.tensor(np.array(part)),
            torch.tensor(row),np.array(ids))

def calibration(w,x):
    # Fit the same label-bias correction as the simulator using training ink only.
    # Subtract before the text dot product. No test text is needed to fit it.
    return .85*F.normalize(x@w,dim=-1).mean(0)

def output(w,center,x):
    return (F.normalize(x@w,dim=-1)-center)@TEXT.T*(100/.85)

@torch.no_grad()
def validate(w,center,x,y):
    logits=output(w,center,x)
    assert torch.isfinite(logits).all()
    visual=(logits.argmax(1)==y).float().mean().item()
    logits.masked_fill_(LENGTH[None,:]!=LENGTH[y,None],-torch.inf)
    hint=(logits.argmax(1)==y).float().mean().item()
    return visual,hint

def fit(fold,x,y,vx,vy,train_ids,initial):
    # Both arms train the original dequantized 768 x 512 image weights.
    # Only the training classes can supply positives OR negatives in the loss.
    targets=LABEL[train_ids]
    tx=TEXT[targets]
    local=torch.full((len(BANK),),-1,dtype=torch.long)
    local[targets]=torch.arange(len(targets))
    indices=local[y]
    assert (indices>=0).all() and (local[vy]<0).all()
    original=F.normalize(x@initial,dim=-1)
    center=calibration(initial,x)
    best=-1;history=[]
    for penalty in [2.,20.]:
        w=torch.nn.Parameter(initial.clone())
        opt=torch.optim.AdamW([w],lr=.00015,weight_decay=0.)
        rng=torch.Generator().manual_seed(SEED+fold)
        for epoch in range(1,9):
            total=0
            for batch in torch.randperm(len(x),generator=rng).split(256):
                v=F.normalize(x[batch]@w,dim=-1)
                logits=100*(v-center)@tx.T
                loss=F.cross_entropy(logits,indices[batch])+penalty*(1-(v*original[batch]).sum(1)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total+=loss.item()*len(batch)
            with torch.no_grad():
                center=calibration(w,x)
                if epoch in [1,2,4,8]:
                    visual,hint=validate(w,center,vx,vy)
                    record=dict(penalty=penalty,epoch=epoch,loss=total/len(x),visual=visual,length=hint)
                    history.append(record)
                    if visual+hint>best:
                        best=visual+hint
                        choice=record
                        chosen=w.detach().clone()
            if epoch==8:center=calibration(initial,x)
    assert torch.isfinite(chosen).all() and not torch.equal(chosen,initial)
    return chosen,calibration(chosen,x),choice,history

@torch.no_grad()
def predictions(w,center,x,y):
    results=[]
    for a,b in zip(x.split(512),y.split(512)):
        score=output(w,center,a)
        assert torch.isfinite(score).all()
        prob=score.softmax(1)
        for hint in [False,True]:
            flags=prob if not hint else prob.masked_fill(LENGTH[None,:]!=LENGTH[b,None],0)
            top,ix=flags.topk(5,dim=1)
            lead=top[:,0]/top[:,1].clamp_min(1.e-12)
            raw=top[:,0]
            share=raw/flags.sum(1).clamp_min(1.e-12)
            # Live CLIP-only policy on a static frame that has settled.
            submit=(raw>=(.02 if hint else .12))&(share>=.12)&(lead>=2)
            result=torch.stack([(ix[:,0]==b),(ix==b[:,None]).any(1),submit,ix[:,0],raw,share,lead],dim=1)
            if not hint:left=result
            else:results.append(torch.stack([left,result],dim=1))
    return torch.cat(results).numpy()

def run():
    t=time.monotonic()
    x,cat,partial,row,keys=load()
    initial=torch.from_numpy(np.load(WORK/'projection.npy'))
    save('folds.json',[[WORDS[i] for i in f] for f in FOLDS])
    logs=[];outputs=[]
    for fold,test in enumerate(FOLDS):
        val=FOLDS[(fold+1)%5]
        train=sorted(set(ORDER)-set(test)-set(val))
        assert not set(train)&set(test) and not set(test)&set(val)
        is_train=torch.isin(cat,torch.tensor(train))
        fit_mask=is_train&(row<20)
        seen=is_train&(row>=20)&~partial
        valid=torch.isin(cat,torch.tensor(val))&~partial
        test_mask=torch.isin(cat,torch.tensor(test))
        assert not set(keys[fit_mask])&(set(keys[test_mask])|set(keys[valid])|set(keys[seen]))
        train_x=x[fit_mask]
        chosen,center,choice,history=fit(fold,train_x,LABEL[cat[fit_mask]],x[valid],LABEL[cat[valid]],train,initial)
        basecenter=calibration(initial,train_x)
        seen_before=validate(initial,basecenter,x[seen],LABEL[cat[seen]])
        seen_after=validate(chosen,center,x[seen],LABEL[cat[seen]])
        log=dict(fold=fold,train_words=len(train),validation_words=len(val),unseen_words=len(test),
                 train_frames=len(train_x),seen_eval_frames=int(seen.sum()),baseline_seen=seen_before,
                 tuned_seen=seen_after,selected=choice,history=history)
        logs.append(log)
        np.savez(HERE/f'fold-{fold}.npz',projection=chosen.numpy(),center=center.numpy(),
                 original_center=basecenter.numpy(),test_words=[WORDS[i] for i in test])
        y=LABEL[cat[test_mask]]
        pair=[predictions(w,c,x[test_mask],y) for w,c in [(initial,basecenter),(chosen,center)]]
        outputs.append(dict(result=np.stack(pair,axis=1),cat=cat[test_mask].numpy(),
                            partial=partial[test_mask].numpy(),fold=np.full(len(y),fold),ids=keys[test_mask]))
        print('completed fold',fold,'selected',choice,'elapsed',round(time.monotonic()-t,1),flush=True)
    save('history.json',logs)
    np.savez_compressed(WORK/'predictions.npz',**{k:np.concatenate([r[k] for r in outputs]) for k in outputs[0]})
if __name__=='__main__':run()
