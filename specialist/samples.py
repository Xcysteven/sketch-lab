"""Collect disjoint Quick, Draw! originals for the expanded sketch classifier."""
from pathlib import Path
import json,random,time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request,urlopen
from urllib.parse import quote
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORK=ROOT.parents[1]/'work'/'more'
RAW=WORK/'raw'
BANK=(ROOT/'open5000/words.txt').read_text().splitlines()
SOURCE=(HERE/'categories.txt').read_text().splitlines()
ALIASES={'rollerskates':'roller skates','see saw':'seesaw','teddy-bear':'teddy bear',
         'hot air balloon':'air balloon','remote control':'tv remote','power outlet':'outlet'}
NEW={ALIASES.get(w,w):w for w in SOURCE if ALIASES.get(w,w) in BANK[250:]}
UNKNOWN=[w for w in SOURCE if w not in NEW.values() and w not in BANK[:250]]
WORDS=BANK[:250]+list(NEW)
assert len(set(WORDS))==331 and len(UNKNOWN)==14
def collect(word):
    src=NEW.get(word,word)
    dest=RAW/(word+'.ndjson')
    if dest.exists():return
    exclude=set()
    for d in [ROOT/'challenge/data',ROOT/'data',WORK.parent/'cache250/raw']:
        old=d/(src+'.ndjson')
        if old.exists():exclude.update(json.loads(s)['key_id'] for s in old.open())
    records={}
    goal=560 if word in NEW else 60
    for attempt,start in enumerate([12000000,0,18000000,24000000]):
        try:
            url='https://storage.googleapis.com/quickdraw_dataset/full/raw/'+quote(src)+'.ndjson'
            req=Request(url,headers={'Range':f'bytes={start}-{start+(5999999 if word in NEW else 999999)}'})
            with urlopen(req,timeout=45) as f:
                if start and f.status==206:next(f)
                for line in f:
                    if not line.endswith(b'\n'):break
                    row=json.loads(line)
                    key,drawing=row['key_id'],row['drawing']
                    if key in exclude or row['word']!=src or not drawing:continue
                    if not all(len(s)==3 and len(s[0])==len(s[1])==len(s[2])>0 for s in drawing):continue
                    if drawing[-1][2][-1]<=0:continue
                    records[key]={'key_id':key,'word':word,'drawing':drawing}
                    if len(records)==goal:break
            if len(records)==goal:break
        except (OSError,ValueError) as exc:
            print(src,exc,flush=True)
            time.sleep(1+attempt)
    if len(records)!=goal:raise ValueError((word,len(records)))
    rows=list(records.values())
    random.Random('specialist-'+word).shuffle(rows)
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows))
    tmp.replace(dest)
    print(word,len(rows),flush=True)
if __name__=='__main__':
    RAW.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(8) as pool:list(pool.map(collect,list(NEW)+UNKNOWN))
