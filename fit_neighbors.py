"""Train a guess-or-wait rule on top of the frozen 50-word networks."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from compare50 import split_data, threshold, evaluate
from data50 import originals, EXPOSURE, TEST_UNKNOWN
from decision import RESULTS, KNOWN, network, rank
from guess import TICK_MS
from sketch import normalize, render
from train50 import pixels
from neighbors import OUT, K, features, score


def negative_frames(word):
    frames = []
    for row in originals(word)[:50]:
        duration = row["drawing"][-1][2][-1]
        for ms in range(TICK_MS, duration + 1001, TICK_MS):
            fraction = min(1, (ms+.001)/duration)
            frames.append(np.asarray(normalize(render(row["drawing"], fraction))))
    return np.stack(frames)


def negatives(cache):
    path = cache/"gate_negatives.npz"
    if not path.exists():
        with ProcessPoolExecutor(3) as pool:
            xs = list(pool.map(negative_frames, EXPOSURE+TEST_UNKNOWN))
        lens = np.concatenate([np.full(len(x), len(w)) for x,w in zip(xs, EXPOSURE+TEST_UNKNOWN)])
        np.savez(path, images=np.concatenate(xs), lengths=lens)
    with np.load(path) as data:
        return torch.from_numpy(data["images"]), torch.from_numpy(data["lengths"])


@torch.no_grad()
def bank_for(net, cache):
    # One reference per training drawing. Keep the 120 held-out images per word out.
    images = torch.from_numpy(np.load(cache/"known.npy")[:,120:,3].copy())
    extractor = net[:-1]
    bank = torch.cat([F.normalize(extractor(pixels(b)), dim=1)
                      for b in images.flatten(0,1).split(256)])
    assert bank.shape == (24000,768)
    return bank.reshape(50,480,768), images


@torch.no_grad()
def signals(net, bank, x, lens, rule):
    out = []
    for j in range(0,len(x),1024):
        lengths = lens[j:j+1024] if rule["hint"] else None
        idx, p, sim, _ = features(net, bank, pixels(x[j:j+1024]), lengths, rule)
        out.append((idx,p,sim))
    return tuple(torch.cat(col) for col in zip(*out))


def fit_gate(p, sim, target):
    # Two scalar features, one bias. Standardize for optimization, then fold
    # that scaling back into the coefficients so the saved equation is readable.
    x = torch.stack([torch.logit(p,eps=1e-6),sim],1).double()
    y = target.double()
    mean, sd = x.mean(0), x.std(0)
    u = (x-mean)/sd
    w = torch.zeros(3, dtype=torch.double, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=80, line_search_fn="strong_wolfe")
    def loss():
        opt.zero_grad()
        value = F.binary_cross_entropy_with_logits(u @ w[:2]+w[2], y)
        value.backward()
        return value
    opt.step(loss)
    a,b = (w[:2].detach()/sd).tolist()
    c = float(w[2].detach()-mean[0]*a-mean[1]*b)
    return dict(confidence=a, similarity=b, bias=c, fit_frames=len(y), positives=int(y.sum()))


def samples(rows, ids, idx, values):
    it = iter(zip(ids,idx.tolist(),values.tolist()))
    for row in rows:
        trace = []
        for tick in range(1,row["ticks"]+1):
            im, i, val = next(it)
            trace.append((tick*TICK_MS,im,KNOWN[i] if i>=0 else "",val))
        if row["group"]!="fit":
            yield row,trace


def analyze(cache, mode, rule, net, bank, test, negative=None):
    rows,x,ids,y,lens,fit = split_data(cache,test)
    idx,p,sim = signals(net,bank,x,lens,rule)
    if not test:
        neg_idx,neg_p,neg_sim = signals(net,bank,*negative,rule)
        keep = fit & (idx>=0)
        outside = neg_idx>=0
        rule["gate"] = fit_gate(torch.cat([p[keep],neg_p[outside]]),
                                torch.cat([sim[keep],neg_sim[outside]]),
                                torch.cat([idx[keep]==y[keep],torch.zeros_like(neg_idx[outside],dtype=torch.bool)]))
        print(mode,rule["gate"],flush=True)
    result = {}
    games_by_method = {}
    for method,values in [("confidence",p),("similarity",sim),("combined",score(p,sim,rule))]:
        traces = list(samples(rows,ids,idx,values))
        if not test:
            rule["thresholds"][method] = threshold(traces)
        cutoff = rule["thresholds"][method]
        report,games = evaluate(traces,cutoff)
        if not test:
            assert report["unknown"]["silent"]>=1020
        result[method] = report
        games_by_method[method] = games
        print("test" if test else "val",mode,method,cutoff,report["known"]["solved"],
              1200-report["unknown"]["silent"],flush=True)
    if test:
        changes = {}
        for alt in ("similarity","combined"):
            gained,lost,prevented,added = [],[],[],[]
            for base,new in zip(games_by_method["confidence"],games_by_method[alt]):
                assert base["id"]==new["id"]
                if new["answer"] in KNOWN:
                    if new["solved"]!=base["solved"]:
                        (gained if new["solved"] else lost).append(new["id"])
                elif bool(new["guesses"])!=bool(base["guesses"]):
                    (added if new["guesses"] else prevented).append(new["id"])
            changes[alt] = dict(gained=gained,lost=lost,prevented=prevented,added=added)
        (OUT/(mode+"_changes.json")).write_text(json.dumps(changes,indent=2)+"\n")
        (OUT/(mode+"_rounds.jsonl")).write_text("".join(
            json.dumps(dict(id=g["id"],answer=g["answer"],duration_ms=g["duration_ms"],
                            **{m:gs[i]["guesses"] for m,gs in games_by_method.items()}))+"\n"
            for i,g in enumerate(games_by_method["confidence"])))
    return result


def run(cache):
    OUT.mkdir(exist_ok=True)
    negative = negatives(cache)
    old = json.loads((RESULTS/"policy.json").read_text())
    policy, val, test = {},{},{}
    for mode,key in old["selected"].items():
        item = old["rules"][key]
        rule = dict(model=item["model"], temperature=item["temperature"], hint=mode=="length",
                    k=K, thresholds={})
        net = network(rule["model"])
        bank, images = bank_for(net,cache)
        # Store just the compact reference images. The app embeds the requested
        # class on demand using the same frozen backbone as the current canvas.
        if mode=="visual":
            np.savez_compressed(OUT/"references.npz", images=images.numpy(), words=np.array(KNOWN))
        val[mode] = analyze(cache,mode,rule,net,bank,False,negative)
        assert rule["thresholds"]["confidence"]==item["threshold"]
        policy[mode] = rule
    (OUT/"policy.json").write_text(json.dumps(policy,indent=2)+"\n")
    for mode,rule in policy.items():
        net = network(rule["model"])
        bank,_ = bank_for(net,cache)
        test[mode] = analyze(cache,mode,rule,net,bank,True)
    (OUT/"results.json").write_text(json.dumps(dict(validation=val,test=test),indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path,default=Path("cache50"))
    torch.set_num_threads(4)
    run(parser.parse_args().cache)
