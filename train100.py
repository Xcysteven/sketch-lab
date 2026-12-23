"""Fine-tune all layers of the 50-word CNN on a balanced old/new drawing mix."""
from time import monotonic
import json
import numpy as np
import torch
from torch.nn import functional as F
from words100 import OUT, CACHE, OLD, WORDS, KNOWN, EXTRA, FOCUS
from decision import network
from sketch import classifier
from train50 import pixels, predict


def load_model():
    checkpoint = torch.load(OUT/'shape100.pt',map_location='cpu',weights_only=True)
    assert tuple(checkpoint['words']) == WORDS
    net = classifier(len(WORDS))
    net.load_state_dict(checkpoint['weights'])
    return net.eval().to(memory_format=torch.channels_last)


def train():
    torch.manual_seed(107)
    torch.set_num_threads(5)
    base = network('random')
    net = classifier(len(WORDS)).to(memory_format=torch.channels_last)
    net[:-1].load_state_dict(base[:-1].state_dict())
    with torch.no_grad():
        net[-1].weight[:len(KNOWN)].copy_(base[-1].weight)
        net[-1].bias[:len(KNOWN)].copy_(base[-1].bias)
    groups = [np.load(CACHE/(w+'.npy')) for w in WORDS]
    np.savez_compressed(OUT/'anchors.npz',words=WORDS,images=np.stack([g[:20,-1] for g in groups]))
    y = torch.cat([torch.full((len(g),),i) for i,g in enumerate(groups)])
    x = torch.from_numpy(np.concatenate(groups))
    del groups
    outside = torch.cat([torch.from_numpy(np.load(OLD/(w+'.npy'))).flatten(0,1) for w in ('outside','test')])
    valid = torch.from_numpy(np.load(OLD/'known.npy')[:,60:120,-1].copy()).flatten(0,1)
    truth = torch.arange(len(KNOWN)).repeat_interleave(60)
    print('training',len(x),'outside',len(outside),'threads',torch.get_num_threads(),flush=True)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0014)
    log = []
    for epoch,lr in enumerate([.0014,.0016,.0014,.0012,.001,.0008,.0006,.0004,.00025],1):
        start=monotonic()
        net.train()
        optimizer.param_groups[0]['lr']=lr
        weight = 0 if epoch<=4 else .12 if epoch<=6 else .25
        loss_sum=0
        # The earliest strokes often do not yet identify the object.
        stages=torch.tensor([0,1,1,2,2,2,3,3,3,3])[torch.randint(10,(len(x),))]
        for ids in torch.randperm(len(x)).split(192):
            inputs=x[ids,stages[ids]]
            if weight:
                k=len(ids)//5
                inputs=torch.cat([inputs,outside[torch.randint(len(outside),(k,)),torch.randint(1,4,(k,))]])
            inputs=pixels(inputs)
            if torch.rand(())<.5:
                inputs=inputs.flip(-1)
            outputs=net(inputs)
            loss=F.cross_entropy(outputs[:len(ids)],y[ids])
            loss_sum+=float(loss.detach())*len(ids)
            if weight:
                loss=loss-weight*F.log_softmax(outputs[len(ids):],dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        pred=predict(net,valid).argmax(1)
        row=dict(epoch=epoch,lr=lr,exposure=weight,loss=round(loss_sum/len(x),4),
                 original_val_full=round(float((pred==truth).float().mean()),4),
                 **{w:int(((truth==WORDS.index(w)) & (pred==truth)).sum()) for w in FOCUS})
        print(row,round(monotonic()-start,1),'s',flush=True)
        log.append(row)
        torch.save(dict(words=WORDS,weights=net.state_dict()),CACHE/f'epoch-{epoch}.pt')
        (OUT/'history.json').write_text(json.dumps(log,indent=2)+'\n')
    torch.save(dict(words=WORDS,weights=net.state_dict()),OUT/'shape100.pt')


if __name__=='__main__':
    train()
