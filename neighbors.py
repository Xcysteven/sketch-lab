"""Candidate-specific cosine neighbors and a fitted guess-or-wait score."""
from pathlib import Path
import torch
from torch.nn import functional as F
from decision import rank

OUT = Path(__file__).resolve().parent/"embeddings"
K = 5


def features(net, bank, images, lengths, rule):
    """The final linear layer always chooses the word. Neighbors judge its support."""
    hidden = net[:-1](images)
    confidence, idx = rank(net[-1](hidden),rule["temperature"],lengths)
    query = F.normalize(hidden,dim=1)
    similarity = torch.zeros_like(confidence)
    nearest = torch.full((len(images),rule["k"]),-1,dtype=torch.long)
    for label in idx.unique().tolist():
        if label < 0:
            continue
        mask = idx==label
        values, indices = (query[mask] @ bank[label].T).topk(rule["k"],dim=1)
        similarity[mask] = values.mean(1)
        nearest[mask] = indices
    return idx, confidence, similarity, nearest


def score(p, similarity, rule):
    gate = rule["gate"]
    linear = gate["confidence"]*torch.logit(p,eps=1e-6) + gate["similarity"]*similarity + gate["bias"]
    return torch.sigmoid(linear).masked_fill(p==0,0.)


class ReferenceBank:
    """Compute each word's 480 embeddings once per session and per backbone."""
    def __init__(self, net, images):
        self.net = net
        self.images = images
        self.cache = {}

    @torch.inference_mode()
    def __getitem__(self, label):
        from train50 import pixels
        if label not in self.cache:
            self.cache[label] = torch.cat([
                F.normalize(self.net[:-1](pixels(b)),dim=1)
                for b in self.images[label].split(128)])
        return self.cache[label]


def load_banks(models):
    import numpy as np
    from decision import KNOWN
    with np.load(OUT/"references.npz") as data:
        assert tuple(data["words"]) == KNOWN
        images = torch.from_numpy(data["images"])
    return {mode:ReferenceBank(net,images) for mode,net in models.items()}
