"""Split originals before rendering. Keep the eight pilot test sets out of training."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random

import numpy as np

from fetch import DATA, WORDS
from sketch import render, normalize
from words50 import KNOWN, EXPOSURE, VALID_UNKNOWN, TEST_UNKNOWN

OUT = Path(__file__).parent / "fifty"


def originals(word):
    n = 1000 if word in WORDS else 600 if word in KNOWN else 150 if word in EXPOSURE else 60
    with (DATA / (word + ".ndjson")).open() as source:
        rows = [json.loads(next(source)) for _ in range(n)]
    assert all(row["word"] == word for row in rows)
    if word in KNOWN:
        random.Random(42 + KNOWN.index(word)).shuffle(rows)
        if word in WORDS:
            rows = rows[:60] + rows[100:160] + rows[200:680]
    return rows


def sample(word):
    rows = originals(word)
    frames = np.stack([[np.asarray(normalize(render(row["drawing"], f)))
                        for f in (.25, .50, .75, 1.)] for row in rows])
    return [r["key_id"] for r in rows], frames


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache50"))
    cache = parser.parse_args().cache
    cache.mkdir(exist_ok=True, parents=True)
    seen = set()
    with ProcessPoolExecutor(4) as pool:
        for words, group in ((KNOWN,"known"), (EXPOSURE,"outside"),
                             (VALID_UNKNOWN,"validation"), (TEST_UNKNOWN,"test")):
            arrays = []
            for ids, frames in pool.map(sample, words):
                assert len(set(ids)) == len(ids) and seen.isdisjoint(ids)
                seen.update(ids)
                arrays.append(frames)
            np.save(cache / (group + ".npy"), np.stack(arrays))
            print(group, len(words), "categories prepared", flush=True)
    print(len(seen), "distinct drawing IDs")
