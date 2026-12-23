"""Expand the 100-word model. Fit a new readout, then fine-tune on live drawing stages."""
from time import monotonic
import json
import numpy as np
import torch
from torch.nn import functional as F
from words250 import CACHE, BEFORE, WORDS, PREVIOUS, MORE, OUT, OUTSIDE
from train100 import load_model as previous_model
from train50 import pixels
from refine100 import open_books
from sketch import classifier


def load_model():
    ckpt=torch.load(OUT/'shape250.pt',map_location='cpu',weights_only=True)
    assert tuple(ckpt['words'])==WORDS
    net=classifier(len(WORDS))
    net.load_state_dict(ckpt['weights'])
    return net.eval().to(memory_format=torch.channels_last)


def training_data():
    groups=[np.load((BEFORE if w in PREVIOUS else CACHE)/(w+'.npy')) for w in WORDS]
    np.savez_compressed(OUT/'anchors.npz',words=WORDS,images=np.stack([g[:20,-1] for g in groups]))
    labels=torch.cat([torch.full((len(g),),i) for i,g in enumerate(groups)])
    return torch.from_numpy(np.concatenate(groups)),labels


def pretrain(net,x,y):
    # Cache one late or complete view per original. Update only the new readout.
    net.eval()
    with torch.no_grad():
        views=torch.randint(2,4,(len(x),))
        features=torch.cat([net[:-1](pixels(x[b,views[b]])) for b in torch.arange(len(x)).split(320)])
    print('Extracted',len(features),'features',flush=True)
    head=net[-1]
    opt=torch.optim.AdamW(head.parameters(),lr=.002)
    for i,lr in enumerate([.002,.0018,.0015,.001,.0005],1):
        opt.param_groups[0]['lr']=lr
        for ids in torch.randperm(len(x)).split(512):
            loss=F.cross_entropy(head(features[ids]),y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        print('Readout pass',i,flush=True)


def train():
    torch.set_num_threads(5)
    torch.manual_seed(250)
    net=classifier(len(WORDS)).to(memory_format=torch.channels_last)
    base=previous_model()
    net[:-1].load_state_dict(base[:-1].state_dict())
    with torch.no_grad():
        net[-1].weight[:len(PREVIOUS)].copy_(base[-1].weight)
        net[-1].bias[:len(PREVIOUS)].copy_(base[-1].bias)
    x,y=training_data()
    print('Labeled drawings',len(y),flush=True)
    pretrain(net,x,y)
    # Reuse the procedural book variation from the previous model.
    synthetic=open_books(200)
    outside=torch.from_numpy(np.concatenate([np.load(CACHE/(w+'.npy')) for w in OUTSIDE]))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.0008)
    history=[]
    for epoch,rate in enumerate([.0008,.00075,.00055,.00035,.0002],1):
        start=monotonic()
        net.train()
        optimizer.param_groups[0]['lr']=rate
        views=torch.tensor([0,1,1,2,2,2,3,3,3,3])[torch.randint(10,(len(x),))]
        inputs=torch.cat([x[torch.arange(len(x)),views],synthetic])
        targets=torch.cat([y,torch.full((len(synthetic),),WORDS.index('book'))])
        exposure=.08 if epoch<=2 else .16
        total=0
        for ids in torch.randperm(len(targets)).split(224):
            k=max(1,len(ids)//8)
            other=outside[torch.randint(len(outside),(k,)),torch.randint(1,4,(k,))]
            batch=pixels(torch.cat([inputs[ids],other]))
            if torch.rand(())<.5:
                batch=batch.flip(-1)
            z=net(batch)
            loss=F.cross_entropy(z[:len(ids)],targets[ids])
            total+=loss.detach().item()*len(ids)
            loss=loss-exposure*F.log_softmax(z[len(ids):],dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        info=dict(epoch=epoch,lr=rate,exposure=exposure,loss=round(total/len(targets),4))
        print(info,round(monotonic()-start,1),'seconds',flush=True)
        history.append(info)
        torch.save(dict(words=WORDS,weights=net.state_dict()),CACHE/f'epoch-{epoch}.pt')
        (OUT/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    torch.save(dict(words=WORDS,weights=net.state_dict()),OUT/'shape250.pt')


if __name__=='__main__':
    train()
