"""Learn P(current leader correct) using causal histories and disjoint drawings."""
from pathlib import Path
import copy,json
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[2]/'work/gru'
torch.set_num_threads(3)
torch.manual_seed(112)
def dataset(*splits):
    rows=sum((json.loads((WORK/f'{j}.seq').read_text()) for j in splits),[])
    seq=[torch.tensor([x+[y,mask] for x,y,mask in r['frames']]) for r in rows]
    data=pad_sequence(seq,batch_first=True)
    return data[:,:,:-2],data[:,:,-2],data[:,:,-1].bool(),set(r['id'] for r in rows)
x,y,m,ids=dataset(15,16)
v,t,k,held=dataset(17)
assert not ids&held
mean=x[m].mean(0)
std=x[m].std(0).clamp(min=.1)
x=(x-mean)/std
v=(v-mean)/std
class Gate(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru=nn.GRU(x.shape[-1],16,batch_first=True)
        self.out=nn.Linear(16,1)
    def forward(self,z):
        return self.out(self.gru(z)[0]).squeeze(-1)
model=Gate()
opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
loss=nn.BCEWithLogitsLoss()
best=float('inf')
history=[]
for epoch in range(1,31):
    for ix in torch.randperm(len(x)).split(64):
        opt.zero_grad()
        logits=model(x[ix])
        error=loss(logits[m[ix]],y[ix][m[ix]])
        error.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
    with torch.no_grad():
        err=loss(model(v)[k],t[k]).item()
        history.append(err)
        if err<best:
            best=err;chosen=epoch;state=copy.deepcopy(model.state_dict())
    if epoch%5==0:print(epoch,err,flush=True)
model.load_state_dict(state)
export=dict(mean=mean.tolist(),std=std.tolist(),hidden=16,weights={key:a.tolist() for key,a in state.items()})
(HERE/'weights.json').write_text(json.dumps(export,separators=(',',':'))+'\n')
with torch.no_grad():
    (WORK/'parity.json').write_text(json.dumps(model(v[:12]).sigmoid().tolist()))
stats=dict(trainDrawings=len(ids),validationDrawings=len(held),trainEligibleSteps=int(m.sum()),parameters=sum(a.numel() for a in model.parameters()),epoch=chosen,validationBCE=history)
(HERE/'training.json').write_text(json.dumps(stats,indent=2)+'\n')
print(stats)
