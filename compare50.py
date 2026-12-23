"""Fit temperatures and decision thresholds on validation data before fresh testing."""
from collections import Counter
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from decision import network, rank, RESULTS, KNOWN
from guess import TICK_MS
from replay import play_trace, summarize
from train50 import pixels

MODELS = ("exposed","random","mined")
BUDGET = .15


def split_data(cache, test):
    rows, frames = [], []
    seen = Counter()
    for kind in (["fresh"] if test else ["ticks","fresh"]):
        raw = np.load(cache/(kind+".npy"), mmap_mode="r")
        start = 0
        for row in json.loads((cache/(kind+".json")).read_text()):
            stop = start + row["ticks"]
            if row["split"] == ("test" if test else "validation"):
                word = row["word"]
                row["group"] = "unknown" if word not in KNOWN else (
                    "fit" if not test and seen[word]<30 else "known")
                seen[word]+=1
                rows.append(row)
                frames.append(raw[start:stop])
            start = stop
        assert start == len(raw)
    counts = Counter(r["group"] for r in rows)
    assert counts["known"]==1500 and counts["unknown"]==1200
    assert counts["fit"]==(0 if test else 1500)
    assert len({r["key_id"] for r in rows})==len(rows)
    x = torch.from_numpy(np.concatenate(frames))
    ids = [im.tobytes() if im.any() else b"" for im in x.numpy()]
    truth = torch.tensor([KNOWN.index(r["word"]) if r["word"] in KNOWN else -1
                          for r in rows for _ in range(r["ticks"])])
    lens = torch.tensor([len(r["word"]) for r in rows for _ in range(r["ticks"])])
    fit = torch.tensor([r["group"]=="fit" for r in rows for _ in range(r["ticks"])])
    return rows,x,ids,truth,lens,fit


def fit_temperature(logits, truth):
    # NLL is convex in inverse temperature. Find its derivative's zero by bisection.
    low,high = .1,10.
    correct = logits.gather(1,truth[:,None]).mean()
    for _ in range(25):
        mid = (low+high)/2
        if ((logits*mid).softmax(1)*logits).sum(1).mean() > correct:
            high = mid
        else:
            low = mid
    return 2/(low+high)


def calibration(z, y, t):
    p, index = rank(z,t)
    hit = (index==y).float()
    ece = 0.
    for i in range(10):
        mask = (p*10).long().clamp_max(9)==i
        ece += abs(float((hit[mask]-p[mask]).sum()))/len(y)
    return dict(frames=len(y), nll=F.cross_entropy(z/t,y).item(), ece=ece,
                confidence=p.mean().item(),accuracy=hit.mean().item())


def traces(rows, ids, z, t, lens):
    vals, idx = rank(z,t,lens)
    it = iter(zip(ids,idx.tolist(),vals.tolist()))
    samples = []
    for r in rows:
        events=[]
        for tick in range(1,r["ticks"]+1):
            image, i, score = next(it)
            events.append((tick*TICK_MS,image,KNOWN[i] if i>=0 else "",score))
        if r["group"]!="fit":
            samples.append((r,events))
    return samples


def threshold(samples):
    peaks = []
    for row,events in samples:
        if row["group"]=="unknown":
            peaks.append(max((min(a[3],b[3]) for a,b in zip(events,events[1:])
                              if a[1] and b[1] and a[2] and a[2]==b[2]), default=0.))
    # Strictly exceed the largest disallowed score. Round upward to .001.
    boundary = sorted(peaks,reverse=True)[int(BUDGET*len(peaks))]
    return max(.05,(int(boundary*1000)+1)/1000)


def evaluate(samples, cutoff):
    known, unknown = [], []
    for r,events in samples:
        g = play_trace(r["key_id"],r["word"],r["duration"],events,cutoff,20)
        (known if r["group"]=="known" else unknown).append(g)
    breakdown = Counter(g["answer"] for g in unknown if g["guesses"])
    return dict(known=summarize(known), unknown=summarize(unknown),
                false_rounds={g["answer"]:breakdown[g["answer"]] for g in unknown}),known+unknown


@torch.inference_mode()
def compare(cache, test, config):
    rows,x,ids,truth,lens,fit = split_data(cache,test)
    held = (truth>=0) & ~fit
    measurements = {}
    for name in MODELS:
        model = network(name)
        z = torch.cat([model(pixels(batch)) for batch in x.split(256)])
        if not test:
            config["temperature"][name] = fit_temperature(z[fit],truth[fit])
        for calibrated in (False,True):
            t = config["temperature"][name] if calibrated else 1.
            metrics = calibration(z[held],truth[held],t)
            for hint in (False,True):
                tag = name+("_cal" if calibrated else "_raw")+("_length" if hint else "")
                samples = traces(rows,ids,z,t,lens if hint else None)
                if not test:
                    config["rules"][tag] = dict(model=name,temperature=t,threshold=threshold(samples))
                rule = config["rules"][tag]
                report,games = evaluate(samples,rule["threshold"])
                if not test:
                    assert report["unknown"]["silent"]>=1020
                if hint:
                    # Isolate the filter itself from the effect of changing the cutoff.
                    same = config["rules"][tag.removesuffix("_length")]["threshold"]
                    fixed,_ = evaluate(samples,same)
                    report["original_threshold"] = dict(threshold=same,solved=fixed["known"]["solved"],
                                                          false_rounds=1200-fixed["unknown"]["silent"])
                if test and tag in config["selected"].values():
                    (RESULTS/(tag+".jsonl")).write_text("".join(json.dumps(g)+"\n" for g in games))
                report["unfiltered_calibration"] = metrics
                measurements[tag] = report
                print("test" if test else "validation",tag,rule["threshold"],
                      report["known"]["solved"],1200-report["unknown"]["silent"],
                      "ECE", round(metrics["ece"],4),flush=True)
    return measurements


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=Path("cache50"))
    cache=parser.parse_args().cache
    torch.set_num_threads(4)
    config = dict(budget=BUDGET,temperature={},rules={},selected={})
    val = compare(cache,False,config)
    # Choose raw vs scaled by validation NLL, then maximize solved rounds.
    for length in (False,True):
        candidates=[]
        for name in MODELS:
            best = min([name+"_raw",name+"_cal"],key=lambda k:val[k]["unfiltered_calibration"]["nll"])
            candidates.append(best+("_length" if length else ""))
        config["selected"]["length" if length else "visual"] = max(
            candidates,key=lambda k:(val[k]["known"]["solved"],-val[k]["known"]["incorrect"]))
    (RESULTS/"policy.json").write_text(json.dumps(config,indent=2)+"\n")
    print("Locked",config["selected"],flush=True)
    test = compare(cache,True,config)
    (RESULTS/"results.json").write_text(json.dumps(dict(validation=val,test=test),indent=2)+"\n")
