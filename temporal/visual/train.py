"""A causal CLIP GRU learns a bounded correction to the frozen ranker."""
from pathlib import Path
import sys,json,copy
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.nn import functional as F
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=ROOT.parents[1]/'work/gru'
WORK=CACHE.parent/'visual-gru'
WORK.mkdir(exist_ok=True,parents=True)
ASSETS=ROOT/'simulator/dist/open'
BANK=(ROOT/'open5000/words.txt').read_text().splitlines()
WORDS=(ROOT/'specialist/words.txt').read_text().splitlines()
indices=torch.tensor([BANK.index(w) for w in WORDS])
texts=torch.from_numpy(np.fromfile(ASSETS/'labels.bin','<f4').reshape(-1,512))
centered=texts-texts[indices].mean(0)
offsets=torch.from_numpy(np.fromfile(ASSETS/'offsets.bin','<f4'))
rule=json.loads((ROOT/'specialist/browser.json').read_text())
settings=json.loads((ROOT/'specialist/settings.json').read_text())
torch.set_num_threads(4)
def data(j):
    rows=json.loads((CACHE/f'{j}.json').read_text())
    vec=torch.from_numpy(np.fromfile(CACHE/f'{j}.vec','<f4').reshape(-1,512))
    cnn=torch.from_numpy(np.fromfile(CACHE/f'{j}.cnn','<f4').reshape(-1,331))
    assert torch.isfinite(vec).all() and torch.allclose(vec.norm(dim=1),torch.ones(len(vec)),atol=1e-5)
    z=100*(vec@texts[indices].T)-offsets[indices]
    prior=(cnn/rule['temperature']).softmax(1)
    z+=settings['strength']*torch.log1p(20*prior)
    return rows,vec,z/.85,prior

def batch(splits):
    seq=[];gold=[];ids=set()
    for j in splits:
        rows,v,z,_=data(j)
        for row in rows:
            assert row['id'] not in ids
            ids.add(row['id'])
            # Ignore repeated unchanged frames, including the end-of-round pause.
            ix=list(dict.fromkeys(i for _,i,_ in row['trace']))
            # A 32px CNN tile can change while CLIP returns the identical embedding.
            ix=[k for a,k in enumerate(ix) if not a or not torch.equal(v[k],v[ix[a-1]])]
            seq.append(torch.cat([v[ix],z[ix]],1))
            gold.append(torch.full((len(ix),),WORDS.index(row['word'])))
    whole=pad_sequence(seq,batch_first=True)
    return whole[:,:,:512],whole[:,:,512:],pad_sequence(gold,batch_first=True,padding_value=-1),ids

class VisualGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(512,64,batch_first=True)
        self.direction=nn.Linear(64,512,bias=False)
        nn.init.zeros_(self.direction.weight)
    def forward(self,x,table):
        state,_=self.gru(F.dropout(x,p=.2,training=self.training))
        return self.direction(state)@table.T

def run(splits,trial=False):
    torch.manual_seed(427)
    x,z,y,ids=batch(splits)
    vx,vz,vy,vids=batch([17])
    assert not ids&vids
    valid=vy>=0
    mean=x[y>=0].mean(0)
    std=x[y>=0].std(0).clamp_min(.001)
    x=(x-mean)/std
    vx=(vx-mean)/std
    model=VisualGRU()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.03)
    best=float('inf');history=[]
    table=centered[indices]
    baseline=F.cross_entropy(vz[valid],vy[valid]).item()
    print('train, valid, frames, baseline loss:',len(ids),len(vids),int((y>=0).sum()),baseline,flush=True)
    for epoch in range(1,21):
        model.train()
        for ix in torch.randperm(len(x)).split(64):
            n=int((y[ix]>=0).sum(1).max())
            mask=y[ix,:n]>=0
            delta=model(x[ix,:n],table)[mask]
            logits=z[ix,:n][mask]+delta.clamp(-2.,2.)
            loss=F.cross_entropy(logits,y[ix,:n][mask])+.03*delta.square().mean()
            optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            delta=model(vx,table)[valid]
            losses=[]
            for strength in (.25,.5,.75,1.):
                score=vz[valid]+(strength*delta).clamp(-2.,2.)
                err=F.cross_entropy(score,vy[valid]).item()
                losses.append(err)
                if err<best:
                    best=err;chosen=epoch;scale=strength
                    state=copy.deepcopy(model.state_dict())
            history.append(losses)
        if epoch%4==0:print(epoch,losses,'best:',chosen,scale,best,flush=True)
    model.load_state_dict(state)
    info=dict(trainRows=splits,drawings=len(ids),frames=int((y>=0).sum()),validationDrawings=len(vids),parameters=sum(p.numel() for p in model.parameters()),chosenEpoch=chosen,scale=scale,baselineValidationCE=baseline,bestValidationCE=best,strengths=[.25,.5,.75,1.],validationCE=history)
    if trial: return
    torch.save(dict(state=state,mean=mean,std=std,scale=scale),WORK/'visual.pt')
    # Fold the fixed text projection and scale into one readout for the browser.
    with torch.no_grad():
        arrays=[mean,std,*model.gru.parameters(),scale*(centered@model.direction.weight)]
        buf=torch.cat([a.flatten() for a in arrays]).numpy().astype('<f4')
        assert np.isfinite(buf).all()
        buf.tofile(HERE/'visual.bin')
    (HERE/'training.json').write_text(json.dumps(info,indent=2)+'\n')
if __name__=='__main__':
    run([15,16] if '--trial' in sys.argv else [15,16,20,21,22], '--trial' in sys.argv)
