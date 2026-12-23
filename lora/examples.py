from train import *
from features import data
from experiment import BANK
@torch.no_grad()
def make(fold,picks):
    src=[cached(i) for i in range(331)]
    model=Tail(weights())
    ck=torch.load(HERE/f'fold-{fold}.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(ck['state'])
    cat,row,partial,keys,_=dataset()
    train=torch.where((row<20)&~torch.isin(cat,torch.tensor(FOLDS[fold]+FOLDS[(fold+1)%5])))[0]
    entries=[];indices=[]
    for w,j in picks:
        assert w in ck['held']
        i=WORDS.index(w)
        k=torch.where((cat==i)&(row==j)&~partial)[0].item()
        indices.append(k)
        sketch=data(i,w)[j]
        assert keys[k]==sketch['key_id']
        strokes=sketch['drawing']
        xy=np.concatenate([np.array(s[:2]).T for s in strokes])
        mid=(xy.min(0)+xy.max(0))/2
        scale=188/max(np.ptp(xy,axis=0))
        paths=[np.round((np.array(s[:2]).T-mid)*scale+112,1).tolist() for s in strokes]
        entries.append(dict(word=w,paths=paths,values=[]))
    for strength in [0,.25,.5,.75,1.]:
        for a in [model.query,model.value,model.penultimate_fc2]:a.scale=2*strength
        center=calibration(model.projection,embed(model,src,train))
        h=embed(model,src,torch.tensor(indices))
        z=exp.output(model.projection,center,h)
        y=LABEL[cat[indices]]
        preds=predictions(model.projection,center,h,y)
        z.masked_fill_(exp.LENGTH[None,:]!=exp.LENGTH[y,None],-torch.inf)
        tops,ix=z.softmax(1).topk(3)
        for n,item in enumerate(entries):
            top=[[BANK[int(i)],round(100*float(s),1)] for i,s in zip(ix[n],tops[n])]
            item['values'].append(dict(top=top,guess=bool(preds[n,1,2])))
            if strength in [0,1]:
                d=np.load(WORK/f'pred-{fold}.npz')
                j=np.where((d['ids']==keys[indices[n]])&~d['partial'])[0][0]
                ref=d['result'][j,2 if strength else 0,1]
                assert int(ref[3])==int(ix[n,0]) and bool(ref[2])==bool(preds[n,1,2])
    print([(d['word'],[v['top'][0] for v in d['values']]) for d in entries])
    (WORK/f'demo-{fold}.json').write_text(json.dumps(entries,separators=(',',':')))
if __name__=='__main__':make(0,[('house',2),('zebra',17),('apple',8)])
