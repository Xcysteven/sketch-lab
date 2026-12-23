# Training the sketch classifier and deciding when to guess

[Open Sketch Lab](https://xcysteven.github.io/sketch-lab/) · [331 directly trained prompts](words.txt) · [Full word bank](../open5000/words.txt)

The updated sketch classifier learned 81 more labels from 40,500 additional drawings. For example, the model now has examples of ice cream, a traffic light and a zebra. The other 4,669 labels still depend on pretrained CLIP and any examples saved in the browser. We have no representative accuracy estimate for that group.

## Timed replays

Both versions ran on the same [165 recorded drawing sequences](replays.json), one from each of 81 added categories and one from each of 84 original categories. The simulation rendered the visible strokes every 500 ms, allowed two final seconds, ran each version’s JavaScript guess rules, and stopped on the first correct answer. A round can have both wrong guesses and a correct answer. A silent round has no guesses at all.

| Mode | Solved before → after | Wrong guesses before → after | Silent rounds before → after |
| --- | ---: | ---: | ---: |
| With word length | 59 → 112 | 88 → 40 | 45 → 30 |
| Drawing alone | 33 → 67 | 120 → 47 | 53 → 67 |
| With length, 81 added labels only | 13 → 57 | 54 → 20 | 28 → 14 |

These replays deliberately emphasize the new labels. They use a Python renderer, recorded pen timing and no personal weights. Browser drawing, erasing, device speed and personal training can change the outcome. The test does not measure performance across random draws from all 5,000 prompts.

## What changed

1. **Learn the new shapes.** Start with the 250-label network, expand the last layer to 331 outputs, and fit that layer for five passes over cached features. Then update all layers for three passes over 171,900 labeled originals, plus 200 synthetic open-book examples per pass. Each pass samples one stage per drawing from 30%, 55%, 80% and completion. Pen width and horizontal flips vary. AdamW uses learning rates of 0.00055, 0.00035 and 0.00015 with 2.5% label smoothing. [Training code](train.py) and [loss history](history.json) record the details.
2. **Combine shape and language evidence.** Preserve the order of the 5,000 labels. Map each trained category to its actual position in that bank. Add a bounded bonus of `2 × log(1 + 20 × shape probability)` to its CLIP score. The previous bonus used 1.5. Increasing the bonus can cause a familiar shape to crowd out an untrained word.
3. **Learn when to wait.** Two logistic regressions predict whether a leading trained label is right, one per hint mode. They use its original and filtered scores, its lead over the runner-up, its shape probability and the highest shape probability. Five calibration folds keep each word together. The decision thresholds target at least 35% fewer wrong submissions on the calibration frames in each tested group. CLIP-only words have separate score and margin requirements because these regressions lack positive examples for those words. See [fit.py](fit.py) and [settings.json](settings.json).
4. **Keep personal training separate.** The browser rebuilds its personal weights from saved masks under a new version key. It leaves the original records available. All 5,000 labels remain playable.

## Single-frame checks

The [fixed-frame evaluation](results.json) held each frame still long enough for the first eligible guess, without earlier guesses. These counts are separate from the timed replays.

| Test | Correct before → after | Wrong before → after | Silent before → after |
| --- | ---: | ---: | ---: |
| 1,324 finished, length hint | 615 → 815 | 305 → 143 | 404 → 366 |
| 662 partial, length hint | 144 → 219 | 185 → 101 | 333 → 342 |
| 1,324 finished, no hint | 383 → 473 | 352 → 115 | 589 → 736 |
| 662 partial, no hint | 65 → 65 | 214 → 84 | 383 → 513 |
| 210 outside-bank frames, no hint | 0 → 0 | 88 → 53 | 122 → 157 |

The outside-bank check covers seven categories excluded from decision fitting, including some near-synonyms of playable labels. It counts every submission as wrong. On the original 250 classes without a hint, correct finished-frame submissions fell from 365 to 352 while errors fell from 234 to 90. The stricter rule sometimes misses a plausible guess.

## Data and reproduction

[Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) provided the source sketches and [category list](categories.txt) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pipeline samples, rescales and rasterizes strokes. Of the additional categories, 75 match directly. Six use approximate or spelling aliases, such as “tv remote” for “remote control” and “outlet” for “power outlet”. See [samples.py](samples.py) for the full mapping. Each added category has 500 training drawings and 60 reserved originals. Calibration uses four reserved drawings per supported word and testing uses four different ones. Partial views share the split of their finished original. The timed test uses another reserved drawing.

The bundled simulator already contains the exported weights. To repeat training in this workspace, run the following from the Sketch Lab directory. The scripts use the previous training caches and checkpoints, the bundled CLIP assets, Python with PyTorch, NumPy, Pillow, SciPy, scikit-learn, ONNX Runtime and tokenizers, plus Node.js. The first step fetches missing samples. Reuse the existing caches to preserve the split.

```sh
export PYTHONPATH="../../work/large/deps${PYTHONPATH:+:$PYTHONPATH}"
python3 specialist/samples.py
python3 specialist/train.py
python3 specialist/frames.py
python3 specialist/fit.py
python3 specialist/evaluate.py
python3 specialist/export.py
python3 open5000/build.py
node open5000/test-policy.cjs
python3 specialist/timed.py
node specialist/replay.cjs
```

The script [replay.cjs](replay.cjs) also checks browser classifier outputs against PyTorch on a sample of frames. The maximum absolute difference in this run was below 0.000031.
