"""Choose a threshold on validation replays, then measure on separate test categories."""
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch

from data50 import OUT, KNOWN
from guess import TICK_MS
from replay import play_trace, summarize
from sketch import classifier
from train50 import predict

# The constraint concerns a whole round. One mistaken guess anywhere counts.
BUDGET = 0.15
GRID = [i/1000 for i in range(50,1001)] + [1.0001]


def load_net(name):
    ckpt = torch.load(OUT/f"{name}.pt", map_location="cpu", weights_only=True)
    assert tuple(ckpt["words"]) == KNOWN
    net = classifier(len(KNOWN))
    net.load_state_dict(ckpt["weights"])
    return net.eval().to(memory_format=torch.channels_last)


def traces(net, cache, split):
    records = json.loads((cache/"ticks.json").read_text())
    images = np.load(cache/"ticks.npy", mmap_mode="r")
    keep, rows = [], []
    offset = 0
    for row in records:
        stop = offset + row["ticks"]
        if row["split"] == split:
            keep.append(images[offset:stop])
            rows.append(row)
        offset = stop
    assert offset == len(images)
    x = torch.from_numpy(np.concatenate(keep))
    scores, indices = predict(net, x).max(1)
    values = iter(zip(indices.tolist(), scores.tolist()))
    result = []
    for row, frames in zip(rows, keep):
        events = []
        for tick, im in enumerate(frames,1):
            idx, score = next(values)
            events.append((tick*TICK_MS, im.tobytes() if im.any() else b"", KNOWN[idx], score))
        result.append((row, events))
    return result


def choose_threshold(samples):
    # For the first guess, the highest qualifying threshold is the best of all
    # consecutive pairs that agree. Later guesses cannot undo a false alarm.
    peaks = []
    for row, events in samples:
        if row["word"] not in KNOWN:
            peaks.append(max((min(a[3],b[3]) for a,b in zip(events,events[1:])
                              if a[1] and b[1] and a[2] == b[2]), default=0))
    assert len(peaks) == 600
    return next(t for t in GRID if sum(p >= t for p in peaks) <= BUDGET*len(peaks))


def measure(samples, threshold, save=None):
    known, outside = [], []
    by_word = defaultdict(list)
    for row, events in samples:
        game = play_trace(row["key_id"], row["word"], row["duration"], events, threshold, 20)
        (known if row["word"] in KNOWN else outside).append(game)
        if row["word"] not in KNOWN:
            by_word[row["word"]].append(bool(game["guesses"]))
    assert len(known) == 3000 and len(outside) == 600
    if save:
        save.write_text("".join(json.dumps(g)+"\n" for g in known + outside))
    return dict(threshold=threshold, known=summarize(known), unknown=summarize(outside),
                unknown_rounds_with_guesses={w:sum(v) for w,v in by_word.items()})


def report(net, cache, split, threshold, name):
    samples = traces(net, cache, split)
    if threshold is None:
        assert split == "validation"
        threshold = choose_threshold(samples)
    tuned = measure(samples, threshold, OUT/f"{name}_rounds.jsonl" if split=="test" else None)
    if split == "validation":
        assert tuned["unknown"]["silent"] >= 600*(1-BUDGET)
    known = np.load(cache/"known.npy", mmap_mode="r")
    start = 60 if split == "validation" else 0
    labels = torch.arange(len(KNOWN)).repeat_interleave(60)
    stats = {}
    for stage, label in ((1,"half"), (3,"full")):
        x = torch.from_numpy(known[:,start:start+60,stage].copy()).flatten(0,1)
        stats[label] = int((predict(net,x).argmax(1)==labels).sum())
    print(split, name, threshold, "known solved", tuned["known"]["solved"],
          "unknown guesses", 600-tuned["unknown"]["silent"], "top1", stats, flush=True)
    return dict(tuned=tuned, fixed80=measure(samples,.80), correct_frames=stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache50"))
    cache = parser.parse_args().cache
    torch.set_num_threads(3)
    nets = {k:load_net(k) for k in ("control","exposed")}
    val = {k:report(net,cache,"validation",None,k) for k,net in nets.items()}
    chosen = max(nets, key=lambda k: val[k]["tuned"]["known"]["solved"])
    config = dict(model=chosen, threshold=val[chosen]["tuned"]["threshold"], budget=BUDGET)
    (OUT/"policy.json").write_text(json.dumps(config, indent=2)+"\n")
    test = {k:report(net,cache,"test",val[k]["tuned"]["threshold"],k) for k,net in nets.items()}
    (OUT/"metrics.json").write_text(json.dumps(dict(validation=val,test=test),indent=2)+"\n")
