"""Compare two frozen policies on a disjoint section of each source file."""
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor
import json
import numpy as np
import torch
from words100 import RAW, ROOT, OUT, FOCUS, WORDS, KNOWN, BASE, DATA, CACHE
from train100 import load_model
from decision import network
from sketch import render, normalize
from evaluate100 import logits, traces, report


def fetch_audit(word,folder,offset,count,exclude=()):
    name=word+'.ndjson'
    path=OUT/folder/name
    if path.exists():
        return
    seen={json.loads(line)['key_id'] for folder in (RAW,DATA,ROOT/'challenge/data',*exclude) for line in (folder/name).open()}
    req=Request(BASE+name,headers={'Range':f'bytes={offset}-{offset+4999999}'})
    rows=[]
    with urlopen(req,timeout=45) as source:
        assert source.status==206
        next(source)
        for line in source:
            r=json.loads(line)
            if r['key_id'] in seen or r['word']!=word or not r['drawing'] or r['drawing'][-1][2][-1]<=0:
                continue
            seen.add(r['key_id'])
            rows.append({k:r[k] for k in ('word','drawing','key_id')})
            if len(rows)==count:
                break
    assert len(rows)==count
    path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))


def audit(folder):
    torch.set_num_threads(4)
    rows,images=[],[]
    for word in FOCUS:
        for r in map(json.loads,(OUT/folder/(word+'.ndjson')).open()):
            d=r['drawing'][-1][2][-1]
            start=len(images)
            for ms in range(500,d+1001,500):
                images.append(np.asarray(normalize(render(r['drawing'],min(1,(ms+.001)/d)))))
            rows.append(dict(key_id=r['key_id'],word=word,duration=d,ticks=len(images)-start,group='focus'))
    ids=[im.tobytes() if im.any() else b'' for im in images]
    x=torch.from_numpy(np.stack(images))
    output={}
    for key,words,net,model_dir in [('previous',KNOWN,network('random'),ROOT/'challenge'),('expanded',WORDS,load_model(),OUT)]:
        cfg=json.loads((model_dir/'policy.json').read_text())
        rule=cfg['rules'][cfg['selected']['length']]
        results=report(traces(rows,ids,logits(net,x),rule['temperature'],words,True),rule['threshold'])
        output[key]=results
        for word in FOCUS:
            g=results[word]
            print(key,word,g['solved'],g['confused_with_other'],g['incorrect'],g['wrong_words'])
    (OUT/(folder+'.json')).write_text(json.dumps(output,indent=2)+'\n')


def run(folder,offset,count,exclude=()):
    import sys
    from functools import partial
    if '--fetch' in sys.argv:
        (OUT/folder).mkdir(exist_ok=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(partial(fetch_audit,folder=folder,offset=offset,count=count,exclude=exclude),FOCUS))
    else:
        audit(folder)


if __name__=='__main__':
    run('audit',25_000_000,200)
