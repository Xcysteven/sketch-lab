"""Score each held-out category once. Write compact per-step inputs for the JS policy."""
from train import *
sys.path.insert(0,str(ROOT/'specialist'))
from samples import RAW
LENGTH=torch.tensor([len(w.replace(' ','')) for w in BANK])
ARMS=['clip','five','fifty','reset']
def path_for(i):
    d=ROOT/'challenge/data' if i<50 else ROOT/'expanded/data' if i<100 else ROOT/'vocabulary250/data' if i<250 else RAW
    return d/(WORDS[i]+'.ndjson')
def load_model(f,shots):
    checkpoint=torch.load(CACHE/f'fold-{f}-{shots}.pt',map_location='cpu',weights_only=True)
    model=GRU()
    model.load_state_dict(checkpoint.pop('state'))
    model.eval()
    return model,checkpoint
@torch.inference_mode()
def predict(seq,trace,f):
    train,valid,test=split(f)
    models=[load_model(f,n) for n in [5,50]]
    assert torch.equal(models[0][1]['center'],models[1][1]['center'])
    center=models[0][1]['center']
    entries=[];series=[];targets=[];start=0
    for i in test:
        lines=path_for(i).read_text().splitlines()
        for j in range(50):
            key,x=seq[i,j]
            dense=(i,j) in trace
            if dense:
                a=json.loads(lines[j]);assert a['key_id']==key
                duration=a['drawing'][-1][2][-1]
            else:duration=None
            entries.append(dict(word=WORDS[i],id=key,row=j,start=start,n=len(x) if dense else 1,
                                duration=duration,trace=trace.get((i,j))))
            series.append(x);start+=entries[-1]['n'];targets.extend([int(INDEX[i])]*entries[-1]['n'])
    lengths=torch.tensor([len(x) for x in series])
    x=pad_sequence(series,batch_first=True)
    chosen=torch.arange(x.size(1))[None,:].expand(len(x),-1)
    mask=(chosen<lengths[:,None]) & ((chosen==lengths[:,None]-1)|torch.tensor([e['duration'] is not None for e in entries])[:,None])
    images=x[mask];assert len(images)==len(targets)
    y=torch.tensor(targets)
    directions=[]
    for model,ck in models:
        out=torch.cat([model((sub-ck['mean'])/ck['std']) for sub in x.split(128)])
        directions.append(out[mask]*ck['strength'])
    model,ck=models[-1]
    flat=((images-ck['mean'])/ck['std'])[:,None,:]
    directions.append(torch.cat([model(sub)[:,0] for sub in flat.split(512)])*ck['strength'])
    first=[e['start'] for e in entries if e['duration'] is not None]
    assert (directions[1][first]-directions[2][first]).abs().max()<.0001
    # PyTorch references for a complete test sequence, checked against both browser exports.
    e=next(e for e in entries if e['duration'] is not None and e['n']>=5)
    sel=slice(e['start'],e['start']+e['n'])
    images[sel].numpy().astype('<f4').tofile(CACHE/f'probe-{f}.vec')
    for idx,shots in enumerate([5,50]):
        ref=(directions[idx][sel]@(TEXT-models[idx][1]['origin']).T).clamp(-2,2)
        ref.numpy().astype('<f4').tofile(CACHE/f'probe-{f}-{shots}.delta')
    origin=ck['origin'];assert torch.equal(origin,models[0][1]['origin'])
    readout=(TEXT-origin).T
    chunks=[]
    for a in range(0,len(images),256):
        s=slice(a,a+256);target=y[s]
        base=((images[s]-center)@TEXT.T)*(100/.85)
        arms=[]
        for d in [None]+directions:
            z=base if d is None else base+(d[s]@readout).clamp(-2,2)
            p=z.softmax(1)
            modes=[]
            for hinted in [False,True]:
                q=p.masked_fill(LENGTH[None,:]!=LENGTH[target,None],0) if hinted else p
                top,ix=q.topk(5,dim=1)
                mass=q.sum(1)
                modes.append(torch.stack((ix[:,0],top[:,0],top[:,0]/mass,top[:,1]/mass,
                                         (ix==target[:,None]).any(1)),1))
            arms.append(torch.stack(modes,1))
        chunks.append(torch.stack(arms,1))
    vals=torch.cat(chunks)
    assert torch.isfinite(vals).all()
    vals.numpy().astype('<f4').tofile(CACHE/f'top-{f}.bin')
    (CACHE/f'traces-{f}.json').write_text(json.dumps(entries,separators=(',',':')))
    print('scored',f,len(entries),len(images),flush=True)
if __name__=='__main__':
    seq,traces=dense();expand(seq)
    for f in range(5):predict(seq,traces,f)
