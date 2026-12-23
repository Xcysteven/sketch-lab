"""Calibrate on validation replays, then compare frozen policies on the same held-out drawings."""
from collections import Counter
import json
import numpy as np
import torch
from words100 import WORDS, EXTRA, FOCUS, KNOWN, OLD, CACHE, ROOT, OUT
from train100 import load_model
from train50 import pixels
from decision import network
from compare50 import split_data, fit_temperature, threshold, BUDGET
from replay import play_trace, summarize


def replays(test):
    rows,x,ids,_,_,_=split_data(OLD,test)
    for r in rows:
        if r['group']=='known':
            r['group']='original'
    blocks=[x.numpy()]
    extra=json.loads((CACHE/'ticks100.json').read_text())
    for word in EXTRA+FOCUS:
        raw=np.load(CACHE/(word+'_ticks.npy'),mmap_mode='r')
        offset=0
        for r in extra:
            if r['word']!=word:
                continue
            end=offset+r['ticks']
            if (r['split'] in ('focus','test'))==test:
                r['group']={'test':'new','validation':'new'}.get(r['split'],r['split'])
                rows.append(r)
                blocks.append(raw[offset:end])
            offset=end
        assert offset==len(raw)
    x=torch.from_numpy(np.concatenate(blocks))
    ids.extend(v.tobytes() if v.any() else b'' for v in x[len(ids):].numpy())
    assert len(set(r['key_id'] for r in rows))==len(rows)
    assert len(x)==len(ids)==sum(r['ticks'] for r in rows)
    return rows,x,ids


def traces(rows,ids,z,t,words,hint):
    p=(z/t).softmax(1)
    if hint:
        lens=torch.tensor([len(r['word']) for r in rows for _ in range(r['ticks'])])
        p.masked_fill_(lens[:,None]!=torch.tensor(list(map(len,words))),0)
    vals,idx=p.max(1)
    it=iter(zip(ids,idx.tolist(),vals.tolist()))
    for r in rows:
        events=[]
        for tick in range(1,r['ticks']+1):
            image,i,score=next(it)
            events.append((tick*500,image,words[i] if score else '',score))
        if r['group']!='fit':
            yield r,events


def report(samples,cutoff):
    groups={}
    for r,events in samples:
        game=play_trace(r['key_id'],r['word'],r['duration'],events,cutoff,20)
        groups.setdefault(r['group'],[]).append(game)
    results={k:summarize(v) for k,v in groups.items()}
    for target,other in (FOCUS,FOCUS[::-1]):
        games=[g for subset in ['original','focus'] for g in groups.get(subset,[]) if g['answer']==target]
        results[target]=dict(**summarize(games),confused_with_other=sum(any(
             p['word']==other for p in g['guesses']) for g in games),
             wrong_words=Counter(p['word'] for g in games for p in g['guesses'] if p['word']!=target))
    return results


@torch.inference_mode()
def logits(model,x):
    return torch.cat([model(pixels(b)) for b in x.split(256)])


def run():
    torch.set_num_threads(4)
    net=load_model()
    rows,x,ids=replays(False)
    z=logits(net,x)
    truth=torch.tensor([WORDS.index(r['word']) if r['group']=='fit' else -1 for r in rows for _ in range(r['ticks'])])
    temp=fit_temperature(z[truth>=0],truth[truth>=0])
    cfg=dict(budget=BUDGET,rules={},selected={})
    results={'validation':{},'test':{},'previous':{}}
    for mode in ['visual','length']:
        samples=list(traces(rows,ids,z,temp,WORDS,mode=='length'))
        cutoff=threshold(samples)
        cfg['selected'][mode]=mode
        cfg['rules'][mode]=dict(model='shape100',temperature=temp,threshold=cutoff,classes=len(WORDS))
        results['validation'][mode]=report(samples,cutoff)
        print(mode,cfg['rules'][mode],flush=True)
    (OUT/'policy.json').write_text(json.dumps(cfg,indent=2)+'\n')
    del samples,rows,x,ids,z,truth
    rows,x,ids=replays(True)
    z=logits(net,x)
    old=json.loads((ROOT/'challenge/policy.json').read_text())
    keep=torch.tensor([r['group']!='new' for r in rows for _ in range(r['ticks'])])
    oldrows=[r for r in rows if r['group']!='new']
    oldids=[image for image,use in zip(ids,keep.tolist()) if use]
    for mode in ['visual','length']:
        rule=old['rules'][old['selected'][mode]]
        previous=logits(network(rule['model']),x[keep])
        results['previous'][mode]=report(traces(oldrows,oldids,previous,rule['temperature'],KNOWN,mode=='length'),rule['threshold'])
        results['test'][mode]=report(traces(rows,ids,z,temp,WORDS,mode=='length'),cfg['rules'][mode]['threshold'])
        for k in ['previous','test']:
            data=results[k][mode]
            print(mode,k,{label:(v['solved'],v['rounds']-v['silent'],v.get('confused_with_other')) for label,v in data.items()},flush=True)
    (OUT/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    run()
