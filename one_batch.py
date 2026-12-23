"""Reproduce the first batch of the partial model and inspect one update."""
import json
import random
from pathlib import Path

import torch

from fetch import DATA, WORDS
from sketch import classifier, normalize, render, tensor


def main():
    torch.set_num_threads(4)
    torch.manual_seed(7)
    model = classifier(len(WORDS))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    records = []
    for label, word in enumerate(WORDS):
        with (DATA / f"{word}.ndjson").open() as source:
            rows = [json.loads(next(source)) for _ in range(1000)]
        random.Random(42 + label).shuffle(rows)
        records.extend((row, label) for row in rows[200:])

    indices = torch.randperm(len(records))[:128]
    choices = torch.tensor([0.25, 0.5, 0.75, 1.0, 0.75, 1.0])
    fractions = choices[torch.randint(6, (len(records),))]
    batch = [records[i] for i in indices]
    images = tensor([normalize(render(row["drawing"], fractions[i].item()))
                     for i, (row, label) in zip(indices, batch)])
    targets = torch.tensor([label for row, label in batch])
    print("Input shape (batch, channels, height, width)", tuple(images.shape))
    print("Trainable numbers", sum(p.numel() for p in model.parameters()))
    print("First example", WORDS[targets[0]], f"at {fractions[indices[0]]:.0%} of drawing time")

    logits = model(images)
    print("Output shape (batch, classes)", tuple(logits.shape))
    probabilities = logits[0].detach().softmax(0)
    print("First prediction before any training")
    for word, probability in zip(WORDS, probabilities):
        print(f"    {word:<10} {probability:.2%}")
    print("First example loss", round(-probabilities[targets[0]].log().item(), 4))
    loss = torch.nn.functional.cross_entropy(logits, targets)
    print("Mean loss before update", round(loss.item(), 4))
    before = model[0].weight.detach().clone()
    optimizer.zero_grad()
    loss.backward()
    print("First convolution gradient norm", round(model[0].weight.grad.norm().item(), 4))
    optimizer.step()
    print("Mean absolute weight change", round((model[0].weight.detach()-before).abs().mean().item(), 6))
    with torch.no_grad():
        after = torch.nn.functional.cross_entropy(model(images), targets)
    print("Mean loss on this same batch after one update", round(after.item(), 4))
    print("A lower loss here shows learning on these examples. Validation uses separate drawings.")
    saved = Path(__file__).parent / "pilot" / "partial.pt"
    if saved.exists():
        model.load_state_dict(torch.load(saved, map_location="cpu", weights_only=True)["weights"])
        model.eval()
        with torch.no_grad():
            scores = model(images[:1])[0].softmax(0)
        print("The saved model after 400 updates on the original training set")
        print("Top guess", WORDS[scores.argmax()], f"{scores.max():.2%}")
        print("Score for the correct label", f"{scores[targets[0]]:.2%}")


if __name__ == "__main__":
    main()
