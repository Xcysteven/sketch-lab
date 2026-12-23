"""Exploratory agreement rule, followed by a separate, fixed fresh-drawing check."""
from experiment import *
from results import metrics

def summarize(result,cat,partial):
    report={}
    for title,select in [('finished',~partial),('partial',partial)]:
        report[title]={}
        for j,mode in enumerate(['drawing','length']):
            a,b=result[select,:,j,:].transpose(1,0,2)
            dual=b.copy()
            dual[:,2]*=(a[:,3]==b[:,3])
            out={'frozen':metrics(a),'tuned':metrics(b),'agreement':metrics(dual)}
            mask=cat[select]
            rng=np.random.default_rng(881)
            boot=rng.integers(0,331,(5000,331))
            for metric,delta in [('correct',dual[:,0]*dual[:,2]-a[:,0]*a[:,2]),
                                 ('wrong',(1-dual[:,0])*dual[:,2]-(1-a[:,0])*a[:,2])]:
                d=np.bincount(mask,weights=delta)/np.bincount(mask)
                ci=np.quantile(d[boot].mean(1),[.025,.975])
                out[metric+'_change_pp']={'point':round(100*float(d.mean()),3),'paired_95_pp':[round(100*float(k),3) for k in ci]}
            report[title][mode]=out
    return report

def main():
    val=np.load(WORK/'predictions.npz')
    orig=summarize(val['result'],val['cat'],val['partial'])
    initial=torch.from_numpy(np.load(WORK/'projection.npy'))
    new=[];category=[];part=[];seen=set()
    for fold,held in enumerate(FOLDS):
        chk=np.load(HERE/f'fold-{fold}.npz')
        assert list(chk['test_words'])==[WORDS[i] for i in held]
        samples=[];truth=[]
        for i in held:
            d=np.load(WORK/f'confirm-{i:03}.npz')
            assert str(d['word'])==WORDS[i] and len(d['x'])==7
            assert not (set(d['ids'])&seen)
            seen.update(d['ids'])
            samples.extend(d['x']);truth.extend([i]*len(d['x']));part.extend(d['partial'])
        category.extend(truth)
        x=torch.from_numpy(np.stack(samples));y=LABEL[truth]
        test=[predictions(w,torch.from_numpy(c),x,y) for w,c in [(initial,chk['original_center']),
              (torch.from_numpy(chk['projection']),chk['center'])]]
        new.append(np.stack(test,axis=1))
    assert len(seen)==331*6 and not seen.intersection(val['ids'])
    fresh=summarize(np.concatenate(new),np.asarray(category),np.asarray(part))
    save('agreement.json',{'exploratory':orig,'fresh_drawings':fresh})
    print(json.dumps(fresh,indent=2))
if __name__=='__main__':main()
