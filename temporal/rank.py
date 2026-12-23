"""Cache the two highest-scoring candidates under each hint setting."""
import sys,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DIR=ROOT.parents[1]/'work/gru'
assets=ROOT/'simulator/dist/open'
words=(ROOT/'open5000/words.txt').read_text().splitlines()
lengths=np.array([len(w.replace(' ','')) for w in words])
rule=json.loads((ROOT/'specialist/browser.json').read_text())
settings=json.loads((ROOT/'specialist/settings.json').read_text())
index=rule['indices']
labels=np.fromfile(assets/'labels.bin','<f4').reshape(-1,512)
offset=np.fromfile(assets/'offsets.bin','<f4')
def soft(z):
    p=np.exp(z.astype('float64')-z.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)
for j in sys.argv[1:]:
    rounds=json.loads((DIR/f'{j}.json').read_text())
    vec=np.fromfile(DIR/f'{j}.vec','<f4').reshape(-1,512)
    cnn=np.fromfile(DIR/f'{j}.cnn','<f4').reshape(-1,len(index))
    prior=soft(cnn/rule['temperature'])
    # NumPy on Accelerate may report spurious FP flags for SGEMM. Check the result directly.
    with np.errstate(all='ignore'):
        z=100*(vec@labels.T)-offset
    assert np.isfinite(z).all() and np.max(np.abs(z[::200]-(100*np.einsum('ij,kj->ik',vec[::200],labels,optimize=False)-offset)))<.001
    z[:,index]+=settings['strength']*np.log1p(20*prior)
    p=soft(z/.85)
    rows=[]
    for row in rounds:
        a=lengths[words.index(row['word'])]
        for mode,valid in [('length',np.where(lengths==a)[0]),('visual',np.arange(len(words)))]:
            trace=[]
            for ms,i,sig in row['trace']:
                vals=p[i,valid];k=vals.argmax();ix=int(valid[k])
                total=vals.sum()
                second=float(np.partition(vals,-2)[-2]/total)
                top=dict(word=words[ix],score=float(vals[k]/total),raw=float(vals[k]),specialist=ix in index,
                   shape=float(prior[i,index.index(ix)]) if ix in index else 0,peak=float(prior[i].max()))
                trace.append([ms,sig,[top,dict(score=second)]])
            rows.append(dict(word=row['word'],id=row['id'],mode=mode,trace=trace))
    (DIR/f'{j}.top').write_text(json.dumps(rows,separators=(',',':')))
    print(j,len(rows),len(p),flush=True)
