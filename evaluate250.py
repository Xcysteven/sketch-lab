"""Calibrate on validation data, then replay 30 timed drawings per answer and 1,200 unknowns."""
from collections import Counter,defaultdict
import json
import random
import numpy as np
import torch
from words250 import CACHE, ROOT, OUT, WORDS, MORE, PREVIOUS, LENGTHS, OUTSIDE
from train250 import load_model
from evaluate100 import replays,logits,traces
from compare50 import fit_temperature,threshold,BUDGET
from replay import play_trace,summarize


def dataset(test):
    rows,x,_=replays(test)
    selected,blocks=[],[]
    offset=0
    for row in rows:
        end=offset+row['ticks']
        part=x[offset:end]
        offset=end
        if row['group']=='unknown' and row['word'] in WORDS:
            continue  # Three old validation labels have become answers.
        if row['group']=='focus':
            continue  # Extra book and fish replays would unbalance the score.
        if not test and row['group']=='fit':
            tick=random.Random(row['key_id']).randrange(len(part))
            part=part[tick:tick+1]
            row['ticks']=1
        elif not test and row['group']!='unknown':
            continue
        if row['group'] in ('original','new'):
            row['group']='previous'
        selected.append(row)
        blocks.append(part.numpy())
    by_word=defaultdict(list)
    for row in json.loads((CACHE/'ticks250.json').read_text()):
        by_word[row['word']].append(row)
    for word in MORE:
        raw=np.load(CACHE/(word+'_ticks.npy'),mmap_mode='r')
        start=0
        for row in by_word[word]:
            end=start+row['ticks']
            if (row['group']=='added')==test:
                selected.append(row)
                blocks.append(raw[start:end])
            start=end
        assert start==len(raw)
    unknown={r['word'] for r in selected if r['group']=='unknown'}
    assert unknown.isdisjoint(WORDS+OUTSIDE)
    counts=Counter(r['word'] for r in selected if r['group']!='unknown')
    assert counts==Counter({w:30 for w in WORDS})
    assert len({r['key_id'] for r in selected})==len(selected)
    assert sum(r['group']=='unknown' for r in selected)==(1200 if test else 1020)
    data=np.concatenate(blocks)
    return selected,torch.from_numpy(data),[im.tobytes() if im.any() else b'' for im in data]


def score(samples,cutoff):
    groups=defaultdict(list)
    by_word=Counter()
    for r,events in samples:
        g=play_trace(r['key_id'],r['word'],r['duration'],events,cutoff,20)
        groups[r['group']].append(g)
        if r['group']!='unknown':
            groups['all'].append(g)
            groups[str(len(r['word']))].append(g)
            by_word[g['answer']]+=int(g['solved'])
    result={k:summarize(v) for k,v in groups.items()}
    result['solves_per_word']=dict(sorted(by_word.items()))
    return result


def run():
    torch.set_num_threads(5)
    net=load_model()
    rows,x,ids=dataset(False)
    z=logits(net,x)
    labels=torch.tensor([WORDS.index(r['word']) if r['group']=='fit' else -1
                         for r in rows for _ in range(r['ticks'])])
    temp=fit_temperature(z[labels>=0],labels[labels>=0])
    cfg=dict(budget=BUDGET,rules={},selected={})
    metrics={'length_counts':dict(sorted(LENGTHS.items())),'validation':{},'test':{}}
    for mode in ('length','visual'):
        samples=list(traces(rows,ids,z,temp,WORDS,mode=='length'))
        cutoff=threshold(samples)
        cfg['selected'][mode]=mode
        cfg['rules'][mode]=dict(model='shape250',temperature=temp,threshold=cutoff,classes=len(WORDS))
        metrics['validation'][mode]=score(samples,cutoff)['unknown']
        assert metrics['validation'][mode]['silent']>=867
        print(mode,cfg['rules'][mode],flush=True)
    (OUT/'policy.json').write_text(json.dumps(cfg,indent=2)+'\n')
    seen={r['key_id'] for r in rows}
    del x,ids,rows,z,samples
    rows,x,ids=dataset(True)
    assert seen.isdisjoint(r['key_id'] for r in rows)
    print('Test rounds',len(rows),'frames',len(x),flush=True)
    z=logits(net,x)
    for mode in ('length','visual'):
        result=score(traces(rows,ids,z,temp,WORDS,mode=='length'),cfg['rules'][mode]['threshold'])
        metrics['test'][mode]=result
        print(mode,{k:result[k]['solved'] for k in ['previous','added','all']},
              'false alarms',1200-result['unknown']['silent'],flush=True)
    (OUT/'results.json').write_text(json.dumps(metrics,indent=2)+'\n')


if __name__=='__main__':
    run()
