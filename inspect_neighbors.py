"""Step through real five-letter rounds and print what supported each guess."""
import json
import numpy as np
import torch
from challenge_data import FRESH
from decision import KNOWN, network
from sketch import normalize, render, tensor
from neighbors import OUT, features, score, load_banks
from guess import Guesser, TICK_MS

EXAMPLES = {"zebra":"4616355686907904","cloud":"6586655584550912","sheep":"5246546469715968"}


@torch.inference_mode()
def inspect(word, uid, rule, net, bank):
    row = next(row for row in map(json.loads,(FRESH/(word+".ndjson")).read_text().splitlines())
               if row["key_id"]==uid)
    duration=row["drawing"][-1][2][-1]
    timers = list(range(TICK_MS,duration+1001,TICK_MS))
    images = [normalize(render(row["drawing"],min(1,(ms+.001)/duration))) for ms in timers]
    idx,p,sim,nearest = features(net,bank,tensor(images),torch.full((len(images),),len(word)),rule)
    gate = score(p,sim,rule)
    baseline = Guesser(rule["thresholds"]["confidence"])
    combined = Guesser(rule["thresholds"]["combined"])
    print(f"\n{word}  {uid}    confidence cutoff {baseline.floor}    gate cutoff {combined.floor}")
    print("seconds  candidate    confidence  similarity   gate    confidence action  combined action")
    steps=[]
    for j,ms in enumerate(timers):
        label = int(idx[j])
        name = KNOWN[label]
        action = []
        for policy,value in ((baseline,p[j]),(combined,gate[j])):
            if policy.stopped:
                action.append("solved")
                continue
            guess = policy.observe(ms,images[j].tobytes(),name,float(value))
            if guess==word:
                policy.stopped=True
            action.append("guess "+guess if guess else "pending" if policy.pending else "wait")
        print(f"{ms/1000:6.1f}   {name:<12} {p[j]:.4f}      {sim[j]:.4f}      {gate[j]:.4f}   "
              f"{action[0]:<18} {action[1]}")
        steps.append(dict(time=ms/1000,word=name,p=float(p[j]),sim=float(sim[j]),gate=float(gate[j]),
                          actions=action,board=np.asarray(images[j]),refs=bank.images[label,nearest[j]].numpy()))
    return steps


def examples():
    rule = json.loads((OUT/"policy.json").read_text())["length"]
    net = network(rule["model"])
    bank = load_banks({"length":net})["length"]
    return {word:inspect(word,uid,rule,net,bank) for word,uid in EXAMPLES.items()}


if __name__=="__main__":
    torch.set_num_threads(2)
    examples()
