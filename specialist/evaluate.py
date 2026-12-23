"""Tune on calibration drawings only. Compare fixed frames at the first guess opportunity."""
from samples import ROOT,HERE,WORK,RAW,WORDS,NEW,UNKNOWN,BANK
import sys,json
import numpy as np
import torch
sys.path.insert(0,str(ROOT))
from train50 import pixels
from sketch import classifier
BUNDLE=ROOT/'simulator/dist/open'
ids=np.array([BANK.index(w) for w in WORDS])
lens=np.array([len(w.replace(' ','')) for w in BANK])
EPS=1e-12

def soft(z):
    p=np.exp(z-z.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)

def trained(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    assert state['words']==WORDS
    model=classifier(len(WORDS))
    model.load_state_dict(state['weights'])
    return model.eval().to(memory_format=torch.channels_last)

class Frames:
    def __init__(self,calibration,ckpt):
        raw=np.load(WORK/'views.npz')
        take=raw['fit']==int(calibration)
        self.y=y=raw['y'][take]
        self.fit=calibration
        self.phase=raw['phase'][take]
        self.label=np.array([ids[i] if i<len(ids) else -1 for i in y])
        self.allowed=lens[None,:]==lens[self.label,None]
        self.old=soft(raw['base'][take])
        self.rec=np.arange(len(y))
        text=np.fromfile(BUNDLE/'labels.bin','<f4').reshape(len(BANK),512)
        offset=np.fromfile(BUNDLE/'offsets.bin','<f4')
        self.clip=100*np.einsum('ij,kj->ik',raw['vectors'][take],text,optimize=False)-offset
        assert np.isfinite(self.clip).all()
        net=trained(ckpt)
        with torch.inference_mode():
            self.logits=torch.cat([net(pixels(b)) for b in torch.from_numpy(raw['x'][take]).split(192)]).numpy()
        self.complete=(self.phase==1)&(y<len(ids))
        self.partial=(self.phase<1)&(y<len(ids))
        self.unknown=y>=len(ids)
    def fusion(self,config=None):
        z=self.clip.copy()
        prior=self.old if config is None else soft(self.logits/config['temperature'])
        if config is not None:self.prior=prior
        factor=1.5 if config is None else config['strength']
        z[:,ids[:prior.shape[1]]]+=factor*np.log1p(20*prior)
        return soft(z/.85)
    def ranked(self,probs,hint,old=False):
        masked=np.where(self.allowed,probs,0) if hint else probs
        first=masked.argmax(1)
        raw=masked[self.rec,first]
        score=raw/np.maximum(masked.sum(1),EPS)
        masked[self.rec,first]=0
        lead=raw/np.maximum(masked.max(1),EPS)
        masked[self.rec,first]=raw
        specialist=np.isin(first,ids[:250] if old else ids)
        pos=np.full(len(BANK),-1,int)
        pos[ids]=np.arange(len(ids))
        cnn=np.where(specialist,self.prior[self.rec,pos[first]],0.) if not old else None
        peak=self.prior.max(1) if not old else None
        return dict(correct=first==self.label,cnn=cnn,peak=peak,raw=raw,score=score,lead=lead,specialist=specialist,first=first)
    def groups(self,hint):
        a={'full':self.complete,'original':self.complete&(self.y<250),
           'added':self.complete&(self.y>=250),'partial':self.partial}
        if not hint:a['outside']=self.unknown
        return a

def signals(r):
    return np.stack([np.log(np.maximum(r['raw'],EPS)),np.log(np.maximum(r['score'],EPS)),
                     np.log(np.minimum(r['lead'],20)),np.log1p(20*r['cnn']),np.log1p(20*r['peak'])],1)

def submit(r,hint,rule=None,pred=None):
    raw,score,lead,trained=[r[k] for k in ['raw','score','lead','specialist']]
    if rule is None:
        return (raw>=(.045 if hint else .18))|((raw>=.01)&(score>=.075)&(lead>=np.where(trained,1.25,2)))
    if pred is None:pred=np.einsum('ij,j->i',signals(r),rule['coeff'],optimize=False)+rule['bias']
    assert np.isfinite(pred).all()
    good=(raw>=rule['raw'])&(score>=rule['minimum'])&(lead>=rule['margin'])
    text=(raw>=rule['textMin'])&(score>=.12)&(lead>=2.)
    return np.where(trained,good&(pred>=rule['cutoff']),text)
def counts(r,active,which):
    n=int(which.sum())
    correct=int((active & which & r['correct']).sum())
    wrong=int((active & which & ~r['correct']).sum())
    return dict(frames=n,top1=int((r['correct']&which).sum()),correct=correct,wrong=wrong,silent=n-correct-wrong)

def compare(f,config):
    result={}
    for previous in (True,False):
        p=f.fusion(None if previous else config)
        out=result['previous' if previous else 'updated']={}
        for hint in [True,False]:
            key='length' if hint else 'visual'
            r=f.ranked(p,hint,previous)
            active=submit(r,hint,None if previous else config[key])
            out[key]={name:counts(r,active,group) for name,group in f.groups(hint).items()}
    return result
if __name__=='__main__':
    torch.set_num_threads(4)
    config=json.loads((HERE/'settings.json').read_text())
    f=Frames(False,HERE/'shape331.pt')
    result=compare(f,config)
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
