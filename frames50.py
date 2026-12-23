"""Prepare replay frames separately so model comparisons see exactly the same ink."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from data50 import originals, KNOWN, VALID_UNKNOWN, TEST_UNKNOWN
from guess import TICK_MS
from sketch import normalize, render


def clips(word):
    rows = originals(word)
    rounds = []
    frames = []
    for i,row in enumerate(rows[:120] if word in KNOWN else rows):
        duration = row["drawing"][-1][2][-1]
        split = "test" if (word in TEST_UNKNOWN or (word in KNOWN and i < 60)) else "validation"
        start = len(frames)
        for ms in range(TICK_MS, duration + 1001, TICK_MS):
            frame = normalize(render(row["drawing"], min(1, (ms+.001)/duration)))
            frames.append(np.asarray(frame))
        rounds.append(dict(word=word, key_id=row["key_id"], duration=duration,
                           split=split, ticks=len(frames)-start))
    return rounds, np.stack(frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache50"))
    cache = parser.parse_args().cache
    cache.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        records, images = [], []
        for rows, frames in pool.map(clips, KNOWN + VALID_UNKNOWN + TEST_UNKNOWN):
            records += rows
            images.append(frames)
    np.save(cache/"ticks.npy", np.concatenate(images))
    (cache/"ticks.json").write_text(json.dumps(records))
    print(len(records), "drawings,", sum(r["ticks"] for r in records), "observations")
