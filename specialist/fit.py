"""Fit a small binary classifier for the risk of submitting a CNN-backed leader."""
from evaluate import *
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold

def logistic(x,y):
    # Explicit sums avoid platform-specific BLAS warnings on narrow matrices.
    assert np.isfinite(x).all() and set(np.unique(y))=={0,1}
    def loss(w):
        pred=np.einsum('ij,j->i',x,w[:-1],optimize=False)+w[-1]
        diff=expit(pred)-y
        value=(np.logaddexp(0,pred)-y*pred).sum()+np.square(w[:-1]).sum()/.6
        grad=np.einsum('ij,i->j',x,diff,optimize=False)+w[:-1]/.3
        return value,np.r_[grad,diff.sum()]
    result=minimize(loss,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B')
    assert result.success and np.isfinite(result.x).all(),result.message
    return result.x

def fit(f,config):
    p=f.fusion(config)
    baseline=f.fusion()
    for h in [True,False]:
        key='length' if h else 'visual'
        r=f.ranked(p,h)
        old=f.ranked(baseline,h,True)
        base=submit(old,h)
        use=r['specialist']&(~f.unknown if h else True)
        x=signals(r)
        y=r['correct'].astype(int)
        # Split folds by word, so unfinished and final views cannot cross folds.
        pred=np.zeros(len(y))
        for tr,va in GroupKFold(5).split(x,y,f.y):
            tr=tr[use[tr]]
            gate=logistic(x[tr],y[tr])
            pred[va]=np.einsum('ij,j->i',x[va],gate[:-1],optimize=False)+gate[-1]
        gate=logistic(x[use],y[use])
        rule={'coeff':gate[:-1].tolist(),'bias':float(gate[-1]),'raw':.01 if h else .075,
              'minimum':.075,'margin':1.25,'textMin':.02 if h else .12,'textQuick':.12 if h else .25,'quick':.65 if h else .50}
        # Keep CLIP-only eligibility independent of a classifier that has
        # never seen positive training cases from the other 4,669 labels.
        groups=f.groups(h)
        budget={name:int((base & ~old['correct'] & group).sum()*.65) for name,group in groups.items() if name in ('full','partial','outside')}
        choices=[]
        for cutoff in np.arange(-1.,1.51,.05):
            rule['cutoff']=round(float(cutoff),3)
            active=submit(r,h,rule,pred)
            if any((active & ~r['correct'] & groups[name]).sum()>limit for name,limit in budget.items()):continue
            choices.append(rule['cutoff'])
        rule['cutoff']=min(choices)
        rule['quick']=max(rule['quick'],rule['cutoff']+.25)
        config[key]=rule
        print(key,rule,'budget',budget,flush=True)
    return config

if __name__=='__main__':
    torch.set_num_threads(4)
    f=Frames(True,HERE/'shape331.pt')
    config=fit(f,dict(temperature=1.,strength=2.))
    print(compare(f,config))
    (HERE/'settings.json').write_text(json.dumps(config,indent=2)+'\n')
