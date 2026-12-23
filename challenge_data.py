"""Fetch small disjoint evaluation samples and render timestamped replays."""
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

import numpy as np

from fetch import DATA, BASE
from words50 import KNOWN, EXPOSURE, VALID_UNKNOWN, TEST_UNKNOWN
from sketch import render, normalize
from guess import TICK_MS

RESULTS = Path(__file__).parent/"challenge"
FRESH = RESULTS/"data"
NEW_VAL = "donut mouse ambulance bench garden lion rain van strawberry windmill".split()
NEW_TEST = ("zebra monkey pig owl sheep swan crocodile pineapple watermelon broccoli "
            "submarine tractor skateboard harp vase toaster sword knife table lightning").split()
assert len(set(KNOWN+EXPOSURE+VALID_UNKNOWN+TEST_UNKNOWN+tuple(NEW_VAL+NEW_TEST))) == 124


def download(word):
    target = FRESH/(word+".ndjson")
    if target.exists():
        return
    count = 30 if word in KNOWN else 60
    # Begin well beyond the original samples and discard the partial first row.
    offset = 12_000_000 if word in KNOWN else 0
    for attempt in range(3):
        try:
            req = Request(BASE+word+".ndjson", headers={"Range":f"bytes={offset}-{offset+999999}"})
            records = []
            with urlopen(req,timeout=40) as stream:
                if offset:
                    if stream.status != 206:
                        raise ValueError("Server did not honor byte range")
                    next(stream)
                for line in stream:
                    row = json.loads(line)
                    if row["word"] != word or not row["drawing"] or row["drawing"][-1][2][-1] <= 0:
                        continue
                    records.append({k:row[k] for k in ("word","drawing","key_id")})
                    if len(records)==count:
                        break
            if len(records)!=count:
                raise ValueError(word+" short response")
            target.write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in records))
            return
        except (OSError, ValueError):
            if attempt==2:
                raise
            time.sleep(2)


def frames(word):
    rows, images = [], []
    for line in (FRESH/(word+".ndjson")).read_text().splitlines():
        item = json.loads(line)
        duration = item["drawing"][-1][2][-1]
        start = len(images)
        for ms in range(TICK_MS,duration+1001,TICK_MS):
            images.append(np.asarray(normalize(render(item["drawing"], min(1,(ms+.001)/duration)))))
        rows.append(dict(word=word,key_id=item["key_id"],duration=duration,
                         ticks=len(images)-start,split="validation" if word in NEW_VAL else "test"))
    return rows, np.stack(images)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=Path("cache50"))
    cache = parser.parse_args().cache
    cache.mkdir(parents=True,exist_ok=True)
    FRESH.mkdir(parents=True,exist_ok=True)
    words = list(KNOWN)+NEW_VAL+NEW_TEST
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(download, words))
    old = {json.loads(line)["key_id"] for path in DATA.glob("*.ndjson") for line in path.open()}
    seen = set()
    rows, images = [], []
    with ProcessPoolExecutor(3) as pool:
        for entries, array in pool.map(frames, words):
            for row in entries:
                assert row["key_id"] not in old and row["key_id"] not in seen
                seen.add(row["key_id"])
            rows.extend(entries)
            images.append(array)
    assert len(seen) == 3300
    np.save(cache/"fresh.npy",np.concatenate(images))
    (cache/"fresh.json").write_text(json.dumps(rows))
    print(len(seen),"new drawings, no IDs shared with prior samples")
