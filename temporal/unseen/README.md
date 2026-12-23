# Can a sketch GRU recognize a word it never trained on?

[Open the comparison lab](https://xcysteven.github.io/sketch-lab/unseen.html) · [Aggregate results](results.json) · [Word-by-word results](by-word.json) · [Timed guesses](replays.json)

## Findings

Going from five to 50 training drawings per word helped the GRU put the correct held-out word in the top five. The gain in live solves was uncertain, and the larger model made more wrong submissions than the smaller one. The main simulator keeps its existing model.

| Word length | Model | First on finished ink | Top five on finished ink | Solved replays | Incorrect submissions | Silent rounds |
|---|---|---:|---:|---:|---:|---:|
| Given | CLIP alone | 23.31% | 44.42% | 403 | 779 | 1,547 |
| Given | GRU, 5 per word | 23.81% | 44.58% | 382 | 568 | 1,735 |
| Given | GRU, 50 per word | 24.51% | 46.27% | 399 | 604 | 1,688 |
| Given | 50, memory cleared each step | 24.17% | 45.61% | 389 | 595 | 1,710 |
| Hidden | CLIP alone | 8.05% | 20.58% | 99 | 820 | 1,815 |
| Hidden | GRU, 5 per word | 8.22% | 21.22% | 92 | 553 | 2,051 |
| Hidden | GRU, 50 per word | 8.13% | 21.80% | 92 | 611 | 1,994 |
| Hidden | 50, memory cleared each step | 8.35% | 21.48% | 88 | 573 | 2,026 |

Each row uses 16,550 finished drawings and 2,648 timed replays. The no-hint setting requires selecting from all 5,000 words.

- **More data.** With length hints, the larger GRU ranked the answer first on 116 more completed sketches than the smaller GRU. The paired 95% interval ranged from 18 to 215 more. It solved 17 additional replays, with a range from 5 fewer to 39 more. Without hints, it solved exactly as many and made 58 more wrong submissions, with an interval of 17 to 98 more.
- **Compared with frozen CLIP.** With hints, the larger GRU made 175 fewer wrong guesses while solving four fewer rounds. It stayed silent in 141 more rounds. Gains in finished-image accuracy need to be considered alongside the willingness to submit.
- **What memory contributed.** Clearing the larger GRU before each step reduced hinted solves from 399 to 389. The paired interval for retaining memory ranged from 5 fewer to 25 more. Without hints, retaining memory added four solves and 38 wrong guesses. The experiment provides stronger support for improvements in candidate ranking than for a reliable increase in live solves.
- **One example.** On recording 5329864250884096 for motorbike, all four approaches put motorbike first at the end. Only the 50-drawing GRU with history submitted it, at 12.5 seconds. Ranking a word first and crossing the submission threshold are different outcomes.

The 16,550 recordings yielded 79,795 observations. Fourteen yielded a single usable observation. The split audit verified all ten checkpoints. For one sequence per fold, the PyTorch and browser implementations agreed within 0.000003 over 770,000 score adjustments. In browser testing, all three models guessed a held-out zigzag at 3.5 seconds. On a manually drawn microwave without hints, all guessed rectangle first and missed the intended word.

## Try a blind comparison

Pick a test group and leave **Length hint** on for a game-like round. Choose one of three prompts. Draw it yourself or click **Play recording** before drawing. The three systems share every canvas snapshot. Their cards show the leading word, its relative share of candidate scores and any submitted guesses. A correct guess locks that card. Restart the recording for a repeatable test, or start a new round and disable the hint. The page never saves the drawing or reads personal training data. The [ordinary simulator](https://xcysteven.github.io/sketch-lab/) is unchanged.

The group determines which two GRUs load **before** you pick a word. Only the scoring code checks the target. The visual models receive ink alone. If enabled, the ranker gets the number of letters. It still considers every eligible answer in the 5,000-word bank, including words outside the test group and the three offers.

## What counts as unseen?

Suppose **apple** is in the first test group. The first pair of GRUs never sees an apple sketch, uses apple as a training target or treats apple as a negative example. Their training statistics and score calibration exclude the entire test group. At evaluation, the frozen text encoder's description of apple is available along with all the other words. This is what allows an answer that has no dedicated trained output.

The claim is specific to the GRU. Pretrained CLIP may already understand apples. Similar concepts can appear in training. The experiment measures transfer to new category names within Quick, Draw! and cannot establish performance across the 4,669 other prompts.

## How to run a fair test

1. **Split words first.** Reuse the [five category groups](../../transfer/folds.json) set before this experiment. Use one for testing, the next for validation, and the other three for training. Rotate five times. Each fold has 198 or 199 training words, 66 or 67 validation words and 66 or 67 test words. Each word contributes test predictions to exactly one fold. Every frame of every drawing stays with its word.
2. **Keep the background knowledge identical.** Start each run from frozen CLIP. Calibrate its text scores using the same five completed training drawings per word in all arms. Exclude the production shape classifier, timing GRU, personal examples and precomputed production offsets. Those components have already seen categories in this benchmark. Use the same fixed CLIP-only submission rules for all words. Results therefore cannot be directly compared with the earlier hybrid benchmark.
3. **Change the amount of training data.** Train a fresh visual GRU on five drawings per training word, then another on 50 including the same five. Both use a normalized 512-number CLIP vector, a 64-value hidden state and a learned 512-dimensional correction. Compare this correction with fixed text vectors, cap the resulting adjustment at ±2 logit units, and add it to the frozen scores. The vocabulary stays open because the network predicts a direction in the shared embedding space.
4. **Select without the test answers.** Optimize cross-entropy against training descriptions only, plus a penalty of 0.03 times the mean squared adjustment before clipping. Average the step losses per drawing so long sketches do not dominate. Standardization uses training data only. Each model uses AdamW with learning rate 0.002, weight decay 0.03, input dropout 0.2, gradient clipping at 1 and batches of up to 128 sequences. Evaluate epochs 1 through 12 and strengths 0.25, 0.5, 0.75 and 1 on the validation words. Select the lowest validation cross-entropy over validation descriptions. Only then project onto all 5,000 descriptions. The individual fold files include word lists, validation curves, chosen settings and model weights.
5. **Score the same test ink four ways.** Compare CLIP alone, the five-drawing GRU, the 50-drawing GRU and a control that clears the 50-drawing GRU before every observation. The last comparison separates the benefit of carrying history from what the network learns about a single frame.
6. **Measure ranking and guess behavior separately.** Count top-one and top-five hits on all finished drawings. On the densely sampled subset, evaluate halfway leaders, solves, incorrect submissions, first-guess successes, silence and median solve time. Halfway uses the last eligible tick at or before half the actual drawing duration. Missing observations count as misses. Allow up to two seconds after the last stroke. Stop scoring submissions at the first correct guess. Wrong guesses include those before a later solve. Median time covers solved rounds only.
7. **Keep comparisons paired.** Resample the 331 test words 10,000 times with replacement, preserving every drawing and every model prediction for a sampled word. Report the 2.5th and 97.5th percentiles of the differences. These intervals describe variation among the observed words. They do not cover random training seeds, retraining uncertainty or a new data source.

## Data and limitations

[Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) provides the source strokes under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [data manifest](dataset.json) records the original IDs. We checked that all 16,550 IDs were unique. Each word contributes 50 original sketches, including eight full timed sequences sampled at 500 ms intervals. For each of the 42 additional sequences we sampled an early view, a later partial view and the finished drawing, skipping empty frames and repeated embeddings. The larger dataset therefore mixes sampling densities. The five-example baseline used densely sampled recordings. The 50-example comparison measures the practical expansion as implemented. It does not isolate sample count from sampling density.

Only the 2,648 densely sampled recordings support the timed benchmark. The other drawings contribute training sequences and final rankings in the appropriate folds. The numbers describe recorded strokes processed with a Python renderer and JavaScript guess policy. The browser renders actual strokes and runs local ONNX inference, so browser scores can differ. None of these trials measures natural eraser behavior.

## Reproduce

From the Sketch Lab directory with the existing source and frozen feature caches, run the following. The preparation script reuses the original CLIP image outputs and the unmodified projection on cached hidden features. No trained LoRA or prior GRU weights enter the new fits. The original caches come from the earlier transfer and temporal preparation scripts.

```sh
export PYTHONPATH=../../work/transfer/deps:../../work/large/deps
python3 temporal/unseen/prepare.py
python3 temporal/unseen/train.py 5 50
python3 temporal/unseen/check.py
python3 temporal/unseen/evaluate.py
node temporal/unseen/replay.cjs
python3 temporal/unseen/results.py
python3 temporal/unseen/build.py
python3 -m http.server 8765 --bind 127.0.0.1 --directory simulator/dist
```

[Data preparation](prepare.py) · [Training](train.py) · [Ranking](evaluate.py) · [Replay policy](replay.cjs) · [Uncertainty estimates](results.py) · [Browser parity check](parity.json)
