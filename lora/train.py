"""Evaluate the same CLIP vision tail with frozen, projection-only or LoRA weights."""
from model import *
from copy import deepcopy
import json,time
from experiment import WORDS,LABEL,FOLDS,SEED,TEXT,calibration,validate,predictions
torch.set_num_threads(5)
BATCH=96
STEPS=(1,2,4,6)
def save(name,obj):
    tmp=HERE/(name+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(HERE/name)
def cached(i):
    return np.load(WORK/f'{i:03}.npy',mmap_mode='r')
def get(src,idx):
    return torch.from_numpy(np.stack([src[i//35][i%35] for i in idx.tolist()]))
@torch.no_grad()
def embed(model,src,ids):
    z=torch.cat([model.hidden(get(src,b)) for b in ids.split(BATCH)])
    assert torch.isfinite(z).all()
    return z

def dataset():
    xs=[];keys=[];parts=[];order=[];wordids=[]
    for i,word in enumerate(WORDS):
        for name,start in [('hidden',0),('confirm',24)]:
            d=np.load(exp.WORK/f'{name}-{i:03}.npz')
            assert str(d['word'])==word
            xs.append(d['x']);keys.extend(d['ids']);parts.extend(d['partial'])
            order.extend((np.cumsum(~d['partial'])-1+start).tolist())
            wordids.extend([i]*len(d['ids']))
    assert len(set(keys))==331*30 and len(keys)==331*35
    return (torch.tensor(wordids),torch.tensor(order),torch.tensor(np.array(parts)),np.array(keys),
            torch.from_numpy(np.concatenate(xs)))

def fit(model,src,train,valid,cat,original,train_ids,fold):
    train_text=TEXT[LABEL[train_ids]]
    local=torch.full((len(WORDS),),-1,dtype=torch.long)
    local[train_ids]=torch.arange(len(train_ids))
    targets=local[cat]
    assert targets[train].min()>=0 and (targets[valid]<0).all()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    rng=torch.Generator().manual_seed(SEED+fold)
    w=model.projection
    center=.85*original[train].mean(0)
    history=[];best=-1
    t=time.monotonic()
    n=sum(p.numel() for p in model.parameters())
    assert n==55296 and all(not t.requires_grad for t in model.buffers())
    for epoch in range(1,max(STEPS)+1):
        loss_sum=0.
        for b in train[torch.randperm(len(train),generator=rng)].split(BATCH):
            v=F.normalize(model(get(src,b)),dim=-1)
            score=100*(v-center)@train_text.T
            loss=F.cross_entropy(score,targets[b])+20*(1-(v*original[b]).sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            loss_sum+=float(loss.detach())*len(b)
        if epoch in STEPS:
            with torch.no_grad():
                center=calibration(w,embed(model,src,train))
                vis,hint=validate(w,center,embed(model,src,valid),LABEL[cat[valid]])
            record=dict(epoch=epoch,loss=loss_sum/len(train),visual=vis,length=hint)
            history.append(record)
            if vis+hint>best:
                best=vis+hint
                chosen=dict(state=deepcopy(model.state_dict()),center=center.clone(),epoch=epoch)
            print('fold',fold,'epoch',epoch,'loss %.3f'%(loss_sum/len(train)),'val %.4f %.4f'%(vis,hint),
                  round(time.monotonic()-t,1),'s',flush=True)
    assert all(torch.isfinite(v).all() and v.abs().sum()>0 for v in chosen['state'].values())
    model.load_state_dict(chosen['state'])
    return chosen,history

def run():
    base=weights()
    src=[cached(i) for i in range(len(WORDS))]
    cat,row,partial,keys,reference=dataset()
    all_ids=torch.arange(len(cat))
    initial=Tail(base)
    original=embed(initial,src,all_ids)
    w=initial.projection
    orig_vec=F.normalize(original@w,dim=-1)
    cos=F.cosine_similarity(orig_vec,reference@w)
    print('Frozen cosine with browser quantized model',cos.mean().item(),cos.min().item(),flush=True)
    assert cos.mean()>.995
    np.save(WORK/'base.npy',original.numpy())
    assert json.loads((exp.HERE/'folds.json').read_text())==[[WORDS[i] for i in ids] for ids in FOLDS]
    logs=[];outputs=[]
    for fold,held in enumerate(FOLDS):
        valid=FOLDS[(fold+1)%5]
        train_ids=sorted(set(range(len(WORDS)))-set(held)-set(valid))
        tr=torch.isin(cat,torch.tensor(train_ids))
        train=all_ids[tr & (row<20)]
        seen=all_ids[tr & (row>=20)&(row<24)&~partial]
        val=all_ids[torch.isin(cat,torch.tensor(valid))&(row<24)&~partial]
        test=all_ids[torch.isin(cat,torch.tensor(held))]
        assert not set(keys[train])&(set(keys[val])|set(keys[test])|set(keys[seen]))
        assert not set(held)&set(valid) and not set(held)&set(train_ids)
        torch.manual_seed(SEED+fold)
        model=Tail(base)
        proj=np.load(exp.HERE/f'fold-{fold}.npz')
        assert list(proj['test_words'])==[WORDS[i] for i in held]
        pw=torch.from_numpy(proj['projection'])
        frozen_center=calibration(w,original[train])
        proj_center=calibration(pw,original[train])
        assert torch.equal(model(get(src,train[:8])),initial(get(src,train[:8])))
        ck,history=fit(model,src,train,val,cat,orig_vec,train_ids,fold)
        ck.update(rank=8,alpha=16,held=[WORDS[i] for i in held],fold=fold,history=history)
        torch.save(ck,HERE/f'fold-{fold}.pt')
        results=[];control=[]
        for mat,c,trained in [(w,frozen_center,False),(pw,proj_center,False),(w,ck['center'],True)]:
            y=LABEL[cat[test]]
            feats=embed(model,src,test) if trained else original[test]
            results.append(predictions(mat,c,feats,y))
            control.append(validate(mat,c,embed(model,src,seen) if trained else original[seen],LABEL[cat[seen]]))
        outputs.append(dict(result=np.stack(results,axis=1),cat=cat[test].numpy(),row=row[test].numpy(),
                            partial=partial[test].numpy(),fold=np.full(len(test),fold),ids=keys[test]))
        logs.append(dict(fold=fold,train_words=len(train_ids),validation_words=len(valid),unseen_words=len(held),
                         train_frames=len(train),history=history,epoch=ck['epoch'],seen=control,seen_n=len(seen)))
        save('history.json',logs)
        np.savez_compressed(WORK/f'pred-{fold}.npz',**outputs[-1])
        print('completed',fold,'selected epoch',ck['epoch'],flush=True)
    save('verification.json',dict(frozen_cosine_mean=float(cos.mean()),frozen_cosine_min=float(cos.min()),frames=len(cat)))
    np.savez_compressed(WORK/'predictions.npz',**{k:np.concatenate([o[k] for o in outputs]) for k in outputs[0]})
if __name__=='__main__':run()
