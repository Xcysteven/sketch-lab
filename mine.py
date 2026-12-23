"""Hold the outside pool and compute budget fixed while changing sampling."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch

from challenge_data import RESULTS
from evaluate50 import load_net
from train50 import fit, labeled, predict
from words50 import EXPOSURE, TEST_UNKNOWN


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache50"))
    cache = parser.parse_args().cache
    RESULTS.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    known = torch.from_numpy(np.load(cache/"known.npy"))
    train = labeled(known[:,120:])
    valid = labeled(known[:,60:120])
    # Retire the old test set of 10 categories into the training pool.
    pool = torch.cat([torch.from_numpy(np.load(cache/(key+".npy"))).flatten(0,1)
                      for key in ("outside","test")])
    names = [w for w in EXPOSURE for _ in range(150)] + [w for w in TEST_UNKNOWN for _ in range(60)]
    base = load_net("base").to(memory_format=torch.contiguous_format)
    # Use the old exposed network to identify negatives it mistakes for known words.
    probs = predict(load_net("exposed"), pool[:,1:].flatten(0,1))
    risk = probs.max(1).values.view(len(pool),3).max(1).values
    hard = risk.topk(len(pool)//4).indices
    report = dict(cutoff=float(risk[hard].min()),hard_examples=len(hard),
                  counts={w:sum(names[i]==w for i in hard.tolist()) for w in sorted(set(names))})
    (RESULTS/"mining.json").write_text(json.dumps(report,indent=2)+"\n")
    # Both branches sample the same random indices. In the second half of the
    # sampling table one branch substitutes examples from the hardest quarter.
    for name,extra in (("mined",pool[hard].repeat(4,1,1,1)),("random",pool)):
        fit(deepcopy(base),train,valid,torch.cat([pool,extra]),3,0.0007,name,19,output=RESULTS)
