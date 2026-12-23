"""Paired evaluation. Bootstrap words together so related drawings stay together."""
from experiment import *

def metrics(a):
    correct,top5,submit=(a[:,i].astype(bool) for i in range(3))
    n=len(a);hit=int((correct&submit).sum());wrong=int((~correct&submit).sum())
    return dict(n=n,top1=int(correct.sum()),top5=int(top5.sum()),right=hit,wrong=wrong,wait=n-hit-wrong,
                precision=round(hit/max(1,hit+wrong),5))

def report():
    f=np.load(WORK/'predictions.npz')
    r=f['result'];cat,part=f['cat'],f['partial']
    assert np.isfinite(r).all() and len(set(f['ids'][~part]))==331*24
    assert np.all(np.bincount(cat[~part])==24) and np.all(np.bincount(cat[part])==4)
    rng=np.random.default_rng(256)
    boot=rng.integers(0,len(WORDS),(5000,len(WORDS)))
    results={}
    for name,mask in [('finished',~part),('partial',part)]:
        results[name]={}
        for j,mode in enumerate(['drawing','length']):
            pairs=r[mask,:,j]
            a,b=pairs[:,0],pairs[:,1]
            d={'frozen':metrics(a),'tuned':metrics(b)}
            changes={}
            for label,delta in [('top1',b[:,0]-a[:,0]),('correct_guesses',b[:,0]*b[:,2]-a[:,0]*a[:,2]),
                                ('wrong_guesses',(1-b[:,0])*b[:,2]-(1-a[:,0])*a[:,2])]:
                rates=np.bincount(cat[mask],weights=delta)/np.bincount(cat[mask])
                lo,hi=np.quantile(rates[boot].mean(1),[.025,.975])
                changes[label]=dict(delta_pp=round(float(rates.mean()*100),3),paired_95_pp=[round(100*float(t),3) for t in (lo,hi)])
            d['changes']=changes
            results[name][mode]=d
            print(name,mode,d)
    byword={}
    for i,w in enumerate(WORDS):
        which=(cat==i)&~part
        item=byword[w]={'fold':int(f['fold'][which][0])}
        assert w in [WORDS[k] for k in FOLDS[item['fold']]]
        for j,mode in enumerate(['drawing','length']):
            item[mode]=[metrics(r[which,k,j]) for k in range(2)]
    save('by-word.json',byword)
    logs=json.loads((HERE/'history.json').read_text())
    results['seen_control']={}
    for arm in ['baseline_seen','tuned_seen']:
        val=np.average([l[arm] for l in logs],axis=0,weights=[l['seen_eval_frames'] for l in logs])
        results['seen_control'][arm]=dict(drawing=float(val[0]),length=float(val[1]))
    print('seen control',results['seen_control'])
    save('results.json',results)
if __name__=='__main__':report()
