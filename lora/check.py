"""Verify saved adapters, merged low-rank updates and false submissions outside the bank."""
from train import *
from copy import deepcopy

@torch.inference_mode()
def run():
    d=np.load(WORK/'predictions.npz')
    frozen=weights()
    original=Tail(frozen)
    base=torch.from_numpy(np.load(WORK/'base.npy'))
    cat,row,part,keys,_=dataset()
    mismatches=[];outside=[];sums=np.zeros(4,int)
    for fold,held in enumerate(FOLDS):
        ck=torch.load(HERE/f'fold-{fold}.pt',map_location='cpu',weights_only=True)
        assert ck['held']==[WORDS[i] for i in held] and ck['fold']==fold
        model=Tail(frozen)
        model.load_state_dict(ck['state'],strict=True)
        src=[cached(i) for i in held[:2]]
        x=get(src,torch.arange(70))
        adapted=model(x)
        merged=deepcopy(model)
        for adapter,key in [(merged.query,'q_proj'),(merged.value,'v_proj')]:
            getattr(merged,key).add_(adapter.a@adapter.b,alpha=adapter.scale)
            adapter.b.zero_()
        # The penultimate base contribution was already included in the cache.
        patch=x.float()
        p=merged.penultimate_fc2
        patch[:,:,3072:]+=(patch[:,:,:3072]@(p.a@p.b))*p.scale
        p.b.zero_()
        delta=(merged(patch)-adapted).abs().max().item()
        assert delta<.001 and torch.equal(original(x),Tail(frozen)(x))
        feat=model.hidden(x)
        out=predictions(model.projection,ck['center'],feat,LABEL[held[:2]].repeat_interleave(35))
        saved=np.concatenate([d['result'][d['cat']==i,2] for i in held[:2]])
        assert np.array_equal(out[:,:,:4],saved[:,:,:4])
        mismatches.append(delta)
        valid=FOLDS[(fold+1)%5]
        train=(~torch.isin(cat,torch.tensor(held+valid)))&(row<20)
        proj=torch.tensor(np.load(exp.HERE/f'fold-{fold}.npz')['projection'])
        oldcenter=calibration(original.projection,base[train])
        projcenter=calibration(proj,base[train])
        for i in range(331+fold,345,5):
            meta=np.load(exp.WORK/f'hidden-{i:03}.npz')
            x=torch.from_numpy(cached(i)[~meta['partial']])
            assert str(meta['word']) not in exp.BANK
            h=original.hidden(x)
            arms=[]
            for w,c,z in [(original.projection,oldcenter,h),(proj,projcenter,h),(model.projection,ck['center'],model.hidden(x))]:
                arms.append(predictions(w,c,z,torch.zeros(len(z),dtype=torch.long))[:,0])
            votes=[int(v[:,2].sum()) for v in arms]
            votes.append(int(((arms[2][:,2]>0)&(arms[0][:,3]==arms[2][:,3])).sum()))
            sums+=votes
            outside.append(dict(word=str(meta['word']),drawings=len(x),guesses=votes))
    record={'max_merge_error':max(mismatches),'prediction_checks':350,'outside_n':sum(o['drawings'] for o in outside),
            'methods':['frozen','projection','lora','agreement'],'outside_guesses':sums.tolist(),'detail':outside}
    save('checks.json',record)
    print('Merged adapter max absolute error',max(mismatches),'outside submissions',sums)
if __name__=='__main__':run()
