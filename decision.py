"""Identical inference rules for the drawing window and replays."""
from pathlib import Path

import torch
from sketch import classifier
from words50 import KNOWN

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT/"challenge"


def network(name):
    folder = (ROOT/"fifty") if name=="exposed" else RESULTS
    params = torch.load(folder/(name+".pt"), map_location="cpu", weights_only=True)
    assert tuple(params["words"]) == KNOWN
    model = classifier(len(KNOWN))
    model.load_state_dict(params["weights"])
    return model.eval().to(memory_format=torch.channels_last)


def rank(logits, temperature=1., lengths=None, words=KNOWN):
    """A length can rule out a word but must never inflate its visual score."""
    scores = (logits/temperature).softmax(dim=1)
    if lengths is not None:
        allowed = lengths.reshape(-1,1) == torch.tensor([len(w) for w in words])
        scores = scores.masked_fill(~allowed, 0)
    value, index = scores.max(dim=1)
    return value, index.masked_fill(value==0, -1)
