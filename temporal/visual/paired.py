"""Paired differences, resampling both drawings for each word together."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
rows=json.loads((HERE/'rounds.json').read_text())
rng=np.random.default_rng(734)
def stats(r,m):
    a=r[m]
    return np.array([int(bool(a.get('solved'))),len(a['guesses'])-int(bool(a.get('solved'))),int(a['half']==r['word'])])
result={}
for mode in ['length','visual']:
    current=[r for r in rows if r['mode']==mode]
    words=sorted(set(r['word'] for r in current))
    assert len(words)==331
    draws=rng.integers(0,len(words),size=(10000,len(words)))
    result[mode]={}
    for baseline in ['timing','resetEveryFrame']:
        word_deltas=np.stack([sum(stats(r,'clip')-stats(r,baseline) for r in current if r['word']==w) for w in words])
        boot=word_deltas[draws].sum(1)
        diff=result[mode][baseline]={}
        for i,name in enumerate(['solves','wrongGuesses','halfwayTop1']):
            diff[name]=dict(change=int(word_deltas[:,i].sum()),interval95=np.percentile(boot[:,i],[2.5,97.5]).tolist())
(HERE/'paired.json').write_text(json.dumps(result,indent=2)+'\n')
print(result)
