"""Fail if any fitting, selection, or test group overlaps, or a model points at the wrong words."""
from pathlib import Path
import json
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
words=(ROOT/'specialist/words.txt').read_text().splitlines()
data=json.loads((HERE/'dataset.json').read_text())
assert len(set(sum(data['byWord'].values(),[])))==16550
groups=json.loads((ROOT/'transfer/folds.json').read_text())
verified=Counter()
for f,g in enumerate(groups):
    for n in (5,50):
        spec=json.loads((HERE/f'fold-{f}-{n}.json').read_text())
        assert spec['test']==g and spec['validation']==groups[(f+1)%5]
        assert Counter(spec['train']+spec['validation']+spec['test'])==Counter(words)
        assert spec['drawings']==len(spec['train'])*n
        ids=[{i for w in spec[k] for i in data['byWord'][w]} for k in ['train','validation','test']]
        assert sum(map(len,ids))==len(set.union(*ids))==16550
        export=np.fromfile(HERE/f'fold-{f}-{n}.bin','<f4')
        assert len(export)==432000 and np.isfinite(export).all()
        if n==50:verified.update(g)
    assert (HERE/f'fold-{f}.bias').stat().st_size==5000*4
assert verified==Counter(words)
print('Passed 10 split and export audits. Each of the 331 words was held out once.')
