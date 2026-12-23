"""Separate originals by ID, then vary relative pen width on training sketches."""
from concurrent.futures import ProcessPoolExecutor
import json
import random
from pathlib import Path
import numpy as np
from words100 import CACHE, RAW, ROOT, OUT, WORDS, EXTRA, KNOWN, FOCUS, DATA
from data50 import originals
from challenge_data import NEW_VAL, NEW_TEST
from sketch import render, normalize


def prepare(word):
    rng = random.Random(3100+WORDS.index(word))
    train = originals(word)[120:] if word in KNOWN else []
    held = []
    if word in EXTRA + FOCUS:
        rows = [json.loads(s) for s in (RAW/(word+'.ndjson')).read_text().splitlines()]
        rng.shuffle(rows)
        n = 150 if word in FOCUS else 90
        held, extra = rows[:n], rows[n:]
        train.extend(extra)
        (OUT/'data'/(word+'.ndjson')).write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in held))
    # Each drawing supplies early, middle, late and completed views. Vary pen
    # thickness across views, with thin strokes common on large finished objects.
    frames = np.stack([[np.asarray(normalize(render(row['drawing'], fraction,
              rng.choice((3,4,5,6,6,7,9) if fraction<.7 else (2,3,3,4,5,6,6,7,8)))))
              for fraction in (.30,.55,.8,1)] for row in train])
    np.save(CACHE/(word+'.npy'),frames)
    return [r['key_id'] for r in train], [r['key_id'] for r in held]


def ticks(word):
    rows, frames = [], []
    for i,s in enumerate((OUT/'data'/(word+'.ndjson')).read_text().splitlines()):
        r = json.loads(s)
        duration = r['drawing'][-1][2][-1]
        start = len(frames)
        for ms in range(500,duration+1001,500):
            frames.append(np.asarray(normalize(render(r['drawing'],min(1,(ms+.001)/duration)))))
        group = 'focus' if word in FOCUS else ('test' if i<30 else 'fit' if i<60 else 'validation')
        rows.append(dict(word=word,key_id=r['key_id'],duration=duration,ticks=len(frames)-start,split=group))
    np.save(CACHE/(word+'_ticks.npy'),np.stack(frames))
    return rows


if __name__=='__main__':
    assert set(WORDS).isdisjoint(NEW_VAL+NEW_TEST)
    (OUT/'data').mkdir(exist_ok=True,parents=True)
    seen = {json.loads(s)['key_id'] for p in (ROOT/'challenge/data').glob('*.ndjson') for s in p.open()}
    seen.update(r['key_id'] for w in KNOWN for r in originals(w)[:120])
    n = 0
    with ProcessPoolExecutor(6) as pool:
        for w,(train,held) in zip(WORDS,pool.map(prepare,WORDS)):
            assert len(set(train+held))==len(train)+len(held) and seen.isdisjoint(train+held)
            seen.update(train+held)
            n += len(train)
            print(w,n,flush=True)
        print('TRAINING READY',flush=True)
        rows=[row for batch in pool.map(ticks,EXTRA+FOCUS) for row in batch]
        (CACHE/'ticks100.json').write_text(json.dumps(rows))
        print(len(rows),'held-out replays',flush=True)
