"""Paired, single-image color pilot. Never fit a model or choose cutoffs on these images."""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import duckdb
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from decision import KNOWN, RESULTS, network, rank
from neighbors import OUT, load_banks, score
from sketch import normalize, tensor

SAVE = Path(__file__).resolve().parent/"color"
SHA = "9e8bea427ab6aa62c5d0a227ce2c0fc72c9d142ff92c941a98ec61b901556c6f"
# This sample has exactly five non-neutral ink colors. Use common associations,
# not learned frequencies. At most double the unnormalized weight of a word.
PRIOR = {
    (255,10,30): "apple flower mushroom pizza rainbow",
    (240,240,0): "sun banana star crown key pizza moon flower rainbow bus",
    (30,255,90): "tree cactus snake apple flower rainbow",
    (30,50,255): "whale fish cloud sailboat rainbow",
    (120,60,30): "tree dog cat horse guitar hammer mountain mushroom ladder chair hat",
}


def extract(im):
    rgb = im.convert("RGB")
    colors = {color:n for n,color in rgb.getcolors(512*512)}
    assert set(colors) <= {(255,255,255),(0,0,0)} | set(PRIOR)
    ink = np.any(np.asarray(rgb)!=255,axis=2)
    frame = normalize(Image.fromarray(ink.astype("uint8")*255))
    chromatic = sum(colors.get(c,0) for c in PRIOR)
    bonus = torch.zeros(len(KNOWN))
    for c,words in PRIOR.items():
        for word in words.split():
            bonus[KNOWN.index(word)] += colors.get(c,0)/max(1,int(ink.sum()))
    return frame, chromatic, math.log(2)*bonus


def read_data(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA, "Dataset differs from pinned revision"
    frames, bonuses, labels, counts = [],[],[],[]
    for image,text in duckdb.read_parquet(str(path)).fetchall():
        with Image.open(BytesIO(image["bytes"])) as im:
            frame,n,b = extract(im)
        frames.append(frame)
        counts.append(n)
        bonuses.append(b)
        labels.append(text.strip().lower())
    return tensor(frames), torch.stack(bonuses), labels, counts


@torch.inference_mode()
def evaluate(path):
    x,bonus,labels,counts = read_data(path)
    matched = [i for i,w in enumerate(labels) if w in KNOWN]
    colored = [i for i in matched if counts[i]>0]
    outside = [i for i,w in enumerate(labels) if w not in KNOWN]
    report = dict(images=len(labels),labels=len(set(labels)),colored=sum(n>0 for n in counts),
                  known=len(matched),colored_known=len(colored),unknown=len(outside),
                  known_words=dict(Counter(labels[i] for i in matched)),
                  colored_words=dict(Counter(labels[i] for i in colored)),rules={})
    print(json.dumps(report))
    gate = json.loads((OUT/"policy.json").read_text())["length"]
    cfg = json.loads((RESULTS/"policy.json").read_text())["rules"]
    net = network("random")
    assert gate["model"]=="random" and gate["temperature"]==cfg["random_cal"]["temperature"]
    bank = load_banks({"length":net})["length"]
    hidden = net[:-1](x)
    logits = net[-1](hidden)/gate["temperature"]
    query = F.normalize(hidden,dim=1)
    lengths = torch.tensor([len(w) for w in labels])
    outputs = {}
    predictions = [dict(row=i, label=w, colored=counts[i]>0) for i,w in enumerate(labels)]
    for hint,use_gate in [(False,False),(True,False),(True,True)]:
        cutoff = (gate["thresholds"]["combined"] if use_gate else
                  cfg["random_cal_length" if hint else "random_cal"]["threshold"])
        for color in (False,True):
            tag = "shape"+("+color" if color else "")+("+length" if hint else "")+("+gate" if use_gate else "")
            p, idx = rank(logits+bonus if color else logits,1.,lengths if hint else None)
            values = p
            if use_gate:
                sim = torch.zeros_like(p)
                for c in idx.unique().tolist():
                    if c>=0:
                        mask = idx==c
                        sim[mask]=(query[mask] @ bank[c].T).topk(gate["k"],dim=1).values.mean(1)
                values = score(p,sim,gate)
            top = [KNOWN[i] if i>=0 else None for i in idx.tolist()]
            answers = [w if v>=cutoff else None for w,v in zip(top,values.tolist())]
            outputs[tag]=(top,answers)
            for i,row in enumerate(predictions):
                row[tag] = dict(top=top[i], score=round(float(values[i]),6), guess=answers[i])
            stats = dict(cutoff=cutoff,top_correct=sum(top[i]==labels[i] for i in matched),
                         colored_top_correct=sum(top[i]==labels[i] for i in colored),
                         correct=sum(answers[i]==labels[i] for i in matched),
                         wrong_known=sum(answers[i] not in [None,labels[i]] for i in matched),
                         false_unknown=sum(answers[i] is not None for i in outside))
            if color:
                before,previous=outputs[tag.replace("+color","")]
                assert all((top[i],answers[i])==(before[i],previous[i]) for i,n in enumerate(counts) if not n)
                stats["changed_known"]=[dict(label=labels[i],before=before[i],after=top[i],
                                              accepted_before=previous[i],accepted_after=answers[i])
                                         for i in matched if (before[i],previous[i])!=(top[i],answers[i])]
            report["rules"][tag]=stats
            print(tag,stats)
    SAVE.mkdir(exist_ok=True)
    (SAVE/"predictions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in predictions))
    (SAVE/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parquet",type=Path)
    torch.set_num_threads(3)
    evaluate(parser.parse_args().parquet)
