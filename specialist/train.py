"""Fit an expanded readout and fine-tune the drawing model on partial and full sketches."""
from samples import ROOT,HERE,WORK,RAW,WORDS,NEW,UNKNOWN
from concurrent.futures import ProcessPoolExecutor
import sys,random,json,time
import numpy as np
from PIL import Image
sys.path.insert(0,str(ROOT))
from sketch import normalize,render

def prepare(word):
    dest=WORK/(word+'.npy')
    if dest.exists():return
    rng=random.Random('stage:'+word)
    data=[json.loads(row) for row in (RAW/(word+'.ndjson')).read_text().splitlines()]
    assert len(data)==560 and len(set(d['key_id'] for d in data))==560
    frames=np.stack([[np.asarray(normalize(render(row['drawing'],fraction,rng.choice([2,3,3,4,5,6,6,7,8]))))
                    for fraction in (.30,.55,.8,1.)] for row in data[60:]])
    np.save(dest,frames)
def load_groups():
    for i,w in enumerate(WORDS):
        folder=WORK.parent/'cache100' if i<100 else WORK.parent/'cache250' if i<250 else WORK
        yield np.load(folder/(w+'.npy'))
def train():
    import torch
    from torch.nn import functional as F
    from sketch import classifier
    from train250 import load_model,pretrain
    from train50 import pixels
    from refine100 import open_books
    torch.set_num_threads(5)
    torch.manual_seed(331)
    base=load_model()
    net=classifier(len(WORDS)).to(memory_format=torch.channels_last)
    net[:-1].load_state_dict(base[:-1].state_dict())
    with torch.no_grad():
        net[-1].weight[:250].copy_(base[-1].weight)
        net[-1].bias[:250].copy_(base[-1].bias)
    groups=list(load_groups())
    labels=torch.cat([torch.full((len(g),),i) for i,g in enumerate(groups)])
    x=torch.from_numpy(np.concatenate(groups))
    del groups
    print('Training originals',len(labels),'new',int((labels>=250).sum()),flush=True)
    pretrain(net,x,labels)
    synthetic=open_books(200)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00055)
    history=[]
    for epoch,rate in enumerate((.00055,.00035,.00015),1):
        t=time.monotonic()
        net.train()
        optimizer.param_groups[0]['lr']=rate
        views=torch.tensor([0,1,1,2,2,2,3,3,3,3])[torch.randint(10,(len(x),))]
        inputs=torch.cat([x[torch.arange(len(x)),views],synthetic])
        targets=torch.cat([labels,torch.full((len(synthetic),),WORDS.index('book'))])
        total=0.
        for ids in torch.randperm(len(targets)).split(256):
            batch=pixels(inputs[ids])
            if torch.rand(())<.5:batch=batch.flip(-1)
            z=net(batch)
            loss=F.cross_entropy(z,targets[ids],label_smoothing=.025)
            total+=loss.detach().item()*len(ids)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        info=dict(epoch=epoch,lr=rate,loss=round(total/len(targets),5),originals=len(labels))
        history.append(info)
        print(info,round(time.monotonic()-t,1),'seconds',flush=True)
        torch.save({'words':WORDS,'weights':net.state_dict()},WORK/f'epoch{epoch}.pt')
        (HERE/'history.json').write_text(json.dumps(history,indent=2)+'\n')
    torch.save({'words':WORDS,'weights':net.state_dict()},HERE/'shape331.pt')
    net.eval()
    with torch.inference_mode():
        anchors=torch.cat([x[labels==i][:12,-1] for i in range(len(WORDS))])
        center=torch.cat([net[:-1](pixels(b)) for b in anchors.split(256)]).mean(0)
        np.save(WORK/'center.npy',center.numpy())
    print('Saved shape331.pt',flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        for i,_ in enumerate(pool.map(prepare,list(NEW)),1):
            if i%10==0:print('Rendered',i,flush=True)
    train()
