"""Paired scores on unseen categories, using word-level resampling."""
from train import *
from results import metrics
NAMES=['frozen','projection','lora','agreement']
def run():
    data=np.load(WORK/'predictions.npz')
    r=data['result'];cats=data['cat'];phase=data['partial'];primary=data['row']<24
    assert r.shape==(331*35,3,2,7) and np.isfinite(r).all()
    assert len(set(data['ids']))==331*30
    for f,words in enumerate(FOLDS):assert set(cats[data['fold']==f])==set(words)
    # Agreement is a separate conservative check. The original three methods
    # use exactly the same static CLIP-only thresholds as the preceding study.
    agree=r[:,2].copy()
    agree[:,:,2]*=(r[:,0,:,3]==r[:,2,:,3])
    all_r=np.concatenate([r,agree[:,None]],axis=1)
    rng=np.random.default_rng(817)
    boot=rng.integers(0,len(WORDS),(5000,len(WORDS)))
    report={}
    for title,mask in [('main',primary&~phase),('partial',primary&phase),('extra',~primary&~phase),('extra_partial',~primary&phase)]:
        group=report[title]={}
        count=np.bincount(cats[mask]);assert count.min()==count.max()
        for k,mode in enumerate(['drawing','length']):
            scores=all_r[mask,:,k]
            row=group[mode]={name:metrics(scores[:,j]) for j,name in enumerate(NAMES)}
            for arm,ref in [(2,0),(2,1),(3,0)]:
                diffs={}
                a,b=scores[:,arm],scores[:,ref]
                for key,d in [('top1',a[:,0]-b[:,0]),('right',a[:,0]*a[:,2]-b[:,0]*b[:,2]),
                              ('wrong',(1-a[:,0])*a[:,2]-(1-b[:,0])*b[:,2])]:
                    word_delta=100*np.bincount(cats[mask],weights=d)/count
                    ci=np.quantile(word_delta[boot].mean(1),[.025,.975])
                    diffs[key]=[round(float(x),3) for x in [word_delta.mean(),*ci]]
                row[NAMES[arm]+'_minus_'+NAMES[ref]+'_pp']=diffs
            print(title,mode,[(name,*[row[name][m] for m in ('top1','right','wrong','wait')]) for name in NAMES])
    history=json.loads((HERE/'history.json').read_text())
    report['familiar_control']=dict(zip(NAMES[:3],np.average([o['seen'] for o in history],axis=0,weights=[o['seen_n'] for o in history]).tolist()))
    save('results.json',report)
    detail={}
    for i,word in enumerate(WORDS):
        select=primary&~phase&(cats==i)
        e=detail[word]={'fold':int(data['fold'][select][0])}
        for k,mode in enumerate(['drawing','length']):
            e[mode]={name:metrics(all_r[select,j,k]) for j,name in enumerate(NAMES)}
    save('by-word.json',detail)
    folds={}
    for f,words in enumerate(FOLDS):
        select=primary&~phase&(data['fold']==f)
        folds[f]={mode:{name:metrics(all_r[select,j,k]) for j,name in enumerate(NAMES)}
                  for k,mode in enumerate(['drawing','length'])}
    save('fold-results.json',folds)
if __name__=='__main__':run()
