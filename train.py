"""Run paired experiments from random initialization on the same examples."""
import argparse
import json
import random
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from fetch import DATA, WORDS
from sketch import classifier, erase, normalize, render, tensor

HERE = Path(__file__).resolve().parent
VIEWS = ("25%", "50%", "75%", "100%", "75% erased", "100% erased")


def prepare(count, output):
    groups = {"train": [], "validation": [], "test": []}
    ids = set()
    preview = Image.new("RGB", (7*100, (len(WORDS)+1)*92), "white")
    pen = ImageDraw.Draw(preview)
    for col, view in enumerate(VIEWS, 1):
        pen.text((100*col+4, 50), view, fill="#293455", font_size=14)
    for label, word in enumerate(WORDS):
        with (DATA / f"{word}.ndjson").open() as source:
            records = [json.loads(next(source)) for _ in range(count)]
        random.Random(42 + label).shuffle(records)
        pen.text((10, (label+1)*92+32), word, fill="#293455", font_size=17)
        for i, row in enumerate(records):
            key = row["key_id"]
            if key in ids or row["word"] != word:
                raise ValueError(f"Duplicate or mislabeled drawing {key}")
            ids.add(key)
            group = "test" if i < count//10 else "validation" if i < 2*(count//10) else "train"
            raw = [render(row["drawing"], f) for f in (0.25, 0.5, 0.75, 1.0)]
            edits = [erase(im, key) for im in raw[2:]]
            good = [im is not None for im in edits]
            # If no plausible edit exists, fall back to clean for training and
            # exclude that edited view from both models' evaluation.
            frames = [normalize(im) for im in raw + [edits[j] or raw[j+2] for j in range(2)]]
            groups[group].append((tensor(frames), label, [True]*4 + good))
            if i == 2*(count//10):
                for col, frame in enumerate(frames, 1):
                    preview.paste(frame.point(lambda x: 255-x).resize((84,84)), (col*100, (label+1)*92))
        print(f"Prepared {word}", flush=True)
    preview.save(output / "samples.png")
    result = {}
    for name, rows in groups.items():
        images, labels, valid = zip(*rows)
        result[name] = (torch.stack(images), torch.tensor(labels), torch.tensor(valid))
    return result


@torch.inference_mode()
def score(model, data):
    images, labels, valid = data
    model.eval()
    logits = torch.cat([model(batch) for batch in images.flatten(0, 1).split(256)])
    ranked = logits.reshape(len(labels), len(VIEWS), -1).topk(3).indices
    hit = ranked == labels[:, None, None]
    result = {}
    for j, name in enumerate(VIEWS):
        correct = hit[valid[:, j], j]
        result[name] = dict(n=len(correct), top1=correct[:, 0].float().mean().item(),
                            top3=correct.any(1).float().mean().item())
    return result


def train(mode, data, args, output):
    torch.manual_seed(args.seed)
    model = classifier(len(WORDS))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    images, labels, _ = data["train"]
    # Matching slots keep the drawing order and progress distribution identical.
    slots = {"complete": [3]*6, "partial": [0,1,2,3,2,3], "edited": [0,1,2,3,4,5]}
    views = torch.tensor(slots[mode])
    history = []
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0
        order = torch.randperm(len(labels))
        selected = views[torch.randint(len(views), (len(labels),))]
        for idx in order.split(128):
            logits = model(images[idx, selected[idx]])
            loss = torch.nn.functional.cross_entropy(logits, labels[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(idx)
        val = score(model, data["validation"])
        history.append(dict(loss=total_loss/len(labels), validation=val))
        print(f"{mode} {epoch+1}/{args.epochs}  loss {total_loss/len(labels):.3f}  "
              f"validation full {val['100%']['top1']:.1%}  "
              f"half {val['50%']['top1']:.1%}", flush=True)
    torch.save(dict(words=WORDS, weights=model.state_dict()), output / f"{mode}.pt")
    return dict(history=history, test=score(model, data["test"]) if args.test else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--test", action="store_true", help="also score the final model on the test set")
    parser.add_argument("--run", default="practice", help="output folder name")
    parser.add_argument("--modes", nargs="+", choices=["complete","partial","edited"],
                        default=["complete","partial","edited"])
    args = parser.parse_args()
    if args.count < 10 or args.epochs < 1:
        parser.error("Use count >= 10 and epochs >= 1")
    torch.set_num_threads(4)
    output = HERE / args.run
    output.mkdir(exist_ok=True)
    data = prepare(args.count, output)
    results = dict(settings=vars(args), words=WORDS, models={})
    for mode in args.modes:
        results["models"][mode] = train(mode, data, args, output)
        (output / "results.json").write_text(json.dumps(results, indent=2))
    for view in VIEWS:
        print(view, "  ".join(f"{mode} {(r['test'] or r['history'][-1]['validation'])[view]['top1']:.1%}"
                              for mode, r in results["models"].items()))
