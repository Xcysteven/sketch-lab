"""Summarize paired results. Resample whole words, keeping both models' predictions together."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
WORK=HERE.parents[3]/'work/unseen'
rows=json.loads((WORK/'metrics.json').read_text())
arms=['clip','five','fifty','reset']
words=sorted(set(r['word'] for r in rows))
assert len(words)==331
rng=np.random.default_rng(51264)
draws=rng.integers(0,len(words),size=(10000,len(words)))
result={};by_word={}
def stats(items,arm):
    timed=[r for r in items if 'guesses' in r[arm]]
    times=[r[arm]['solved'] for r in timed if r[arm].get('solved')]
    return dict(finalTop1=sum(r[arm]['final']==r['word'] for r in items),
                finalTop5=sum(r[arm]['top5'] for r in items),
                halfway=sum(r[arm]['half']==r['word'] for r in timed),
                solved=len(times),wrong=sum(len(r[arm]['guesses']) for r in timed)-len(times),
                firstCorrect=sum(r[arm].get('solved') is not None and len(r[arm]['guesses'])==1 for r in timed),
                silent=sum(not r[arm]['guesses'] for r in timed),
                medianSeconds=float(np.median(times)/1000) if times else None)
for mode in ['length','visual']:
    subset=[r for r in rows if r['mode']==mode]
    assert len(subset)==16550
    grouped={w:[] for w in words}
    for r in subset:grouped[r['word']].append(r)
    assert all(len(g)==50 and len({r['fold'] for r in g})==1 and sum('guesses' in r['clip'] for r in g)==8 for g in grouped.values())
    per=by_word[mode]={w:{a:stats(grouped[w],a) for a in arms} for w in words}
    overall={a:stats(subset,a) for a in arms}
    print(mode,overall)
    pairs={}
    for base in ('clip','five','reset'):
        details={}
        for k in ['finalTop1','finalTop5','halfway','solved','wrong','firstCorrect']:
            deltas=np.array([per[w]['fifty'][k]-per[w][base][k] for w in words])
            interval=np.percentile(deltas[draws].sum(1),[2.5,97.5],method='nearest')
            details[k]=dict(delta=int(deltas.sum()),bootstrap95=interval.tolist(),wordsIncreased=int((deltas>0).sum()),wordsDecreased=int((deltas<0).sum()))
        pairs[base]=details
    result[mode]=dict(drawings=16550,replays=2648,metrics=overall,fiftyMinus=pairs,
        byFold=[{a:stats([r for r in subset if r['fold']==f],a) for a in arms} for f in range(5)])
for name,obj in [('results',result),('by-word',by_word)]:
    (HERE/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
