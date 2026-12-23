"""Local, resumable sampling for the 250-word simulator."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from urllib.request import Request, urlopen
from urllib.parse import quote
import time
import json
from words100 import ROOT, WORDS as PREVIOUS, CACHE as BEFORE, BASE, DATA

OUT = ROOT/'vocabulary250'
CACHE = BEFORE.parent/'cache250'
RAW = CACHE/'raw'
WORDS = tuple((OUT/'words.txt').read_text().splitlines())
MORE = WORDS[len(PREVIOUS):]
LENGTHS = Counter(map(len,WORDS))
OUTSIDE = tuple('alarm clock|baseball bat|birthday cake|ceiling fan|cell phone|coffee cup|cruise ship|diving board|fire hydrant|floor lamp|frying pan|garden hose|golf club|hockey puck|hot dog|ice cream|light bulb|palm tree|paper clip|police car|school bus|sea turtle|soccer ball|stop sign|swing set|wine glass'.split('|'))
assert len(set(WORDS))==len(WORDS)==250 and WORDS[:len(PREVIOUS)]==PREVIOUS
assert min(LENGTHS.values())>=18 and set(WORDS).isdisjoint(OUTSIDE)


def download(word):
    dest=RAW/(word+'.ndjson')
    if dest.exists():
        return
    old=DATA/dest.name
    seen={json.loads(s)['key_id'] for s in old.open()} if old.exists() else set()
    n=160 if word in OUTSIDE else 560
    for attempt in range(4):
        try:
            records={}
            req=Request(BASE+quote(dest.name),headers={'Range':'bytes=0-11999999'})
            with urlopen(req,timeout=45) as stream:
                for line in stream:
                    r=json.loads(line)
                    key,strokes=r['key_id'],r['drawing']
                    if key in seen or r['word']!=word or not strokes or strokes[-1][2][-1]<=0:
                        continue
                    if all(len(s)==3 and len(s[0])==len(s[1])==len(s[2])>0 for s in strokes):
                        records[key]={k:r[k] for k in ('key_id','drawing','word')}
                    if len(records)==n:
                        break
            if len(records)!=n:
                raise ValueError('short sample '+str(len(records)))
            tmp=dest.with_suffix('.part')
            tmp.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in records.values()))
            tmp.replace(dest)
            return
        except (OSError,ValueError) as error:
            print(word,error,flush=True)
            if attempt==3:
                raise
            time.sleep(2**attempt)


if __name__=='__main__':
    RAW.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(9) as pool:
        tasks={pool.submit(download,w):w for w in MORE+OUTSIDE}
        for i,f in enumerate(as_completed(tasks),1):
            f.result()
            print(i,tasks[f],flush=True)
