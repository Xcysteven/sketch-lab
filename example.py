"""Inspect one held-out bicycle without selecting for a good prediction."""
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from draw import load_models
from fetch import DATA
from sketch import erase, normalize, render, tensor


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    words, models = load_models()
    with (DATA / "bicycle.ndjson").open() as source:
        rows = [json.loads(next(source)) for _ in range(1000)]
    random.Random(42 + words.index("bicycle")).shuffle(rows)
    row = rows[0]  # first bicycle in the test split
    frames = [render(row["drawing"], f) for f in (.25, .5, .75, 1.0)]
    frames.append(erase(frames[-1], row["key_id"]))
    images = [normalize(frame) for frame in frames]
    batch = tensor(images)
    fig = plt.figure(figsize=(11.3, 4.4), facecolor="white")
    fig.text(.035,.88,"When does a bicycle look like a bicycle?", size=19, weight="bold", color="#152E43")
    fig.text(.035,.80,"Each row shows a model’s first guess for the same held-out sketch. The last frame has a simulated erasure.",
             size=10.5, color="#415368")
    for j, label in enumerate(["25%","50%","75%","Finished","After erasing"]):
        x = .29 + j*.152
        fig.text(x, .695, label, ha="center", size=11, weight="bold", color="#415368")
        ax = fig.add_axes([x-.058,.415,.116,.245])
        ax.imshow(images[j], cmap="gray_r", vmin=0, vmax=255, interpolation="bicubic")
        ax.axis("off")
    for i, (model, label) in enumerate(zip(models.values(), ["Finished only","Mixed progress","Mixed + erasures"])):
        y = .328-i*.088
        fig.text(.035,y,label, size=11, weight="bold", color="#152E43")
        for j, scores in enumerate(model(batch)):
            guess = words[scores.argmax()]
            ok = guess == "bicycle"
            fig.text(.29 + j*.152, y, guess, ha="center", size=12,
                     color="#007661" if ok else "#B04B25", weight="bold" if ok else "normal")
    fig.text(.035,.04,"Source  Google Quick, Draw!  /  CC BY 4.0     ·     Progress uses elapsed drawing time. Each frame is cropped to visible ink.",
             size=9, color="#54677B")
    fig.savefig(Path(__file__).parent / "bicycle.png", dpi=130)


if __name__ == "__main__":
    main()
