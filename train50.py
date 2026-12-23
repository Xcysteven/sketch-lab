"""Train a 50-class CNN, then compare ordinary training with Outlier Exposure."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F

from data50 import KNOWN, OUT
from sketch import classifier

STAGES = torch.tensor([0, 1, 2, 2, 3, 3])
BATCH = 192


def pixels(x):
    return x.unsqueeze(1).float().div_(255).contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(net, x):
    net.eval()
    return torch.cat([net(pixels(b)).softmax(1) for b in x.split(256)])


def fit(net, train, valid, outside, epochs, rate, name, seed, output=OUT):
    optimizer = torch.optim.Adam(net.parameters(), lr=rate)
    # Separate generators keep known samples matched in both branches.
    rng = torch.Generator().manual_seed(seed)
    extra = torch.Generator().manual_seed(213)
    log = []
    x, labels = train
    for epoch in range(epochs):
        start = monotonic()
        net.train()
        order = torch.randperm(len(x), generator=rng)
        stages = STAGES[torch.randint(6, (len(x),), generator=rng)]
        total = 0.
        for batch in order.split(BATCH):
            inputs = x[batch, stages[batch]]
            if outside is not None:
                # Add one unrelated drawing for every four known ones.
                ids = torch.randint(len(outside), (len(batch)//4,), generator=extra)
                views = STAGES[torch.randint(6, ids.shape, generator=extra)]
                inputs = torch.cat([inputs, outside[ids, views]])
            logits = net(pixels(inputs))
            loss = F.cross_entropy(logits[:len(batch)], labels[batch])
            total += loss.item()*len(batch)
            if outside is not None:
                # Cross-entropy to the uniform distribution over all 50 answers.
                unknown_loss = -F.log_softmax(logits[len(batch):], dim=1).mean()
                loss = loss + 0.5 * unknown_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        images, truth = valid
        accuracy = (predict(net, images[:,3]).argmax(1) == truth).float().mean().item()
        print(f"{name} {epoch+1}/{epochs}  known loss {total/len(x):.3f}  "
              f"validation full {accuracy:.1%}  {monotonic()-start:.1f}s", flush=True)
        log.append(dict(epoch=epoch+1, known_loss=total/len(x), val_full=accuracy))
    torch.save(dict(words=KNOWN, weights=net.state_dict()), output/(name+".pt"))
    (output/(name+"_history.json")).write_text(json.dumps(log, indent=2)+"\n")


def labeled(x):
    return x.flatten(0,1), torch.arange(len(KNOWN)).repeat_interleave(x.shape[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("cache50"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(7)
    OUT.mkdir(exist_ok=True)
    known = torch.from_numpy(np.load(args.cache/"known.npy"))
    train = labeled(known[:,120:])
    valid = labeled(known[:,60:120])
    outside = torch.from_numpy(np.load(args.cache/"outside.npy")).flatten(0,1)
    base = classifier(len(KNOWN)).to(memory_format=torch.channels_last)
    fit(base, train, valid, None, 6, 0.002, "base", 7)
    fit(deepcopy(base), train, valid, outside, 3, 0.0007, "exposed", 19)
    fit(deepcopy(base), train, valid, None, 3, 0.0007, "control", 19)
