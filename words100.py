"""Extend the vocabulary without reusing any of the prior unknown categories."""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from fetch import BASE, DATA
from words50 import KNOWN, EXPOSURE, VALID_UNKNOWN, TEST_UNKNOWN

EXTRA = tuple("""
angel axe bat basket bathtub belt binoculars boomerang bowtie brain
broom camel campfire canoe circle computer cookie diamond dragon drums
ear face feather flashlight foot fork hamburger headphones helmet hourglass
kangaroo keyboard lighthouse lollipop mailbox map microphone mouth nose panda
parachute parrot pillow popsicle potato radio snail snowflake sock tiger
""".split())
WORDS = KNOWN + EXTRA
FOCUS = ('book', 'fish')
ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'expanded'
CACHE = ROOT.parents[1] / 'work/cache100'
OLD = CACHE.parent / 'cache50'
RAW = CACHE / 'raw'
assert len(set(WORDS)) == 100 and set(WORDS).isdisjoint(EXPOSURE + VALID_UNKNOWN + TEST_UNKNOWN)


def download(word):
    dest = RAW / (word + '.ndjson')
    if dest.exists():
        return
    seen = set()
    if word in FOCUS:
        for folder in (DATA, ROOT/'challenge/data'):
            seen.update(json.loads(s)['key_id'] for s in (folder/dest.name).read_text().splitlines())
    count = 1350 if word in FOCUS else 690
    for attempt in range(4):
        try:
            rows = {}
            req = Request(BASE+dest.name, headers={'Range':'bytes=0-9999999'})
            with urlopen(req,timeout=45) as src:
                for line in src:
                    r = json.loads(line)
                    strokes = r['drawing']
                    if r['key_id'] in seen or r['word'] != word or not strokes or strokes[-1][2][-1] <= 0:
                        continue
                    if not all(len(s)==3 and len(s[0])==len(s[1])==len(s[2])>0 for s in strokes):
                        continue
                    rows[r['key_id']] = {k:r[k] for k in ('key_id','word','drawing')}
                    if len(rows)==count:
                        break
            if len(rows)!=count:
                raise ValueError(f'{word} short response {len(rows)}')
            dest.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in rows.values()))
            print(word, count, flush=True)
            return
        except (OSError, ValueError) as e:
            print(word, e, flush=True)
            if attempt==3:
                raise
            time.sleep(2**attempt)


if __name__ == '__main__':
    RAW.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(7) as pool:
        list(pool.map(download,FOCUS+EXTRA))
