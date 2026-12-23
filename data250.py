"""Render new originals at several points with varied pen widths. Split before rendering."""
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from words250 import MORE, CACHE, RAW, OUT, OUTSIDE, ROOT, WORDS
from sketch import render,normalize


def prepare(word):
    rng=random.Random(2500+(MORE+OUTSIDE).index(word))
    rows=[json.loads(s) for s in (RAW/(word+'.ndjson')).read_text().splitlines()]
    rng.shuffle(rows)
    assert len(rows)==(560 if word in MORE else 160)
    held=rows[:60] if word in MORE else []
    if held:
        (OUT/'data'/(word+'.ndjson')).write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in held))
    frames=np.stack([[np.asarray(normalize(render(r['drawing'],fraction,
                      rng.choice((3,4,5,6,6,7,9) if fraction<.7 else (2,3,3,4,5,6,6,7,8)))))
                      for fraction in (.30,.55,.80,1.)] for r in rows[len(held):]])
    np.save(CACHE/(word+'.npy'),frames)
    return [r['key_id'] for r in rows]


def held_out(word):
    frames,rows=[],[]
    for i,line in enumerate((OUT/'data'/(word+'.ndjson')).read_text().splitlines()):
        r=json.loads(line)
        duration=r['drawing'][-1][2][-1]
        start=len(frames)
        if i<30:
            times=range(500,duration+1001,500)
        else:
            # A single uniformly sampled live tick per drawing for temperature fitting.
            times=[random.Random(r['key_id']).choice(range(500,duration+1001,500))]
        for ms in times:
            frames.append(np.asarray(normalize(render(r['drawing'],min(1,(ms+.001)/duration)))))
        rows.append(dict(word=word,key_id=r['key_id'],group='added' if i<30 else 'fit',
                         ticks=len(frames)-start,duration=duration))
    np.save(CACHE/(word+'_ticks.npy'),np.stack(frames))
    return rows


if __name__=='__main__':
    (OUT/'data').mkdir(exist_ok=True,parents=True)
    seen=set()
    with ProcessPoolExecutor(6) as pool:
        todo=set(MORE+OUTSIDE)
        running={}
        deadline=time.monotonic()+600
        while todo or running:
            for w in sorted(todo):
                if (RAW/(w+'.ndjson')).exists():
                    running[pool.submit(prepare,w)]=w
                    todo.remove(w)
            for job in list(running):
                if job.done():
                    ids=job.result()
                    assert len(ids)==len(set(ids)) and seen.isdisjoint(ids)
                    seen.update(ids)
                    print(running.pop(job),len(seen),'drawings',flush=True)
            if time.monotonic()>deadline:
                raise TimeoutError(sorted(todo))
            time.sleep(.4)
        print('TRAINING READY',flush=True)
        records=[r for batch in pool.map(held_out,MORE) for r in batch]
        (CACHE/'ticks250.json').write_text(json.dumps(records))
        print(len(records),'held out',flush=True)
