# When should the AI guess?

[Try GRU memory](https://xcysteven.github.io/sketch-lab/?gru=1) · [Original timing](https://xcysteven.github.io/sketch-lab/) · [Results](results.json) · [Five replay traces](checks.json)

This page covers **Timing only**. For the model that also updates word rankings, see [CLIP + timing](visual/README.md).

The switch works in Pick a word, Free draw and Replay. For a side-by-side experiment, run a replay, switch **GRU memory**, then restart the same replay with the same hint. The prediction bars show the current canvas in both modes. Watch the guesses and timestamps to see what changed. Turn memory off for the original timing. The switch lasts until the page reloads.

## One drawing, two decisions

In a held-out six-letter round the answer was **cookie**. At one second the current drawing gave **circle** 99.3% of the score among six-letter words. The original policy guessed circle. The GRU gave that leader a reliability score of 0.199 and waited. At 2.5 seconds, **cookie** led with 90.8% and a reliability score of 0.925. Both versions guessed cookie. Another replay shows the cost of waiting. The GRU skipped **peanut** on the way to **guitar**, but took 10 seconds to get guitar instead of 6.5.

## What the GRU learns

1. Every 500 ms the existing CLIP and shape models score the visible drawing. Optional word length filters the ranking. All colors contribute equally. No prompt identity, list of offers or future stroke goes into the temporal model.
2. The [feature extractor](gru.js) records 13 numbers. These include the leader's original and filtered support, its margin over second place, shape evidence, hint mode, whether the leader or ink changed, and changes in scores. A pause contributes at most three repeated observations.
3. A single [PyTorch GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) updates 16 memory values. Its learned reset gate controls how much previous memory contributes to a proposed replacement. Its update gate mixes that replacement with the old memory. A linear layer and sigmoid give a score for whether the leading word is correct. The score is used for decisions and has no guarantee of probability calibration.
4. During [training](train.py), the known answer supplies a binary target at every eligible step. The loss is binary cross-entropy on steps where a directly trained word leads. Gradients flow backward through the sequence. The app uses the model only when one of the 331 shape categories leads. The 4,669 other words keep their original rules. This is a timing experiment with the existing visual models held fixed.
5. With length hints, a score of 0.80 can qualify for a quick guess and 0.20 for a tentative one. Without hints these thresholds are 0.85 and 0.40. Existing score floors, a sustained leader, a 1.5-second cooldown, one tentative guess after a pause, and a 20-guess cap still apply. Saving a round continues to train the personal classifier. The GRU stays fixed.

## What happens when you erase

Touching the canvas with the eraser clears the GRU state, history features, pending candidate and stale rankings. The app discards outstanding predictions for the old canvas and suspends guesses while the eraser is down. At the next check it starts from the pixels still visible. Undo, redo and clear also reset memory. A blank canvas produces no guesses. Already submitted guesses, cooldown and tentative-guess usage survive. Even a small correction costs some context.

This is an explicit app rule. The recordings contain no real erase events for learning which parts of memory to retain. In the [browser check](browser-check.js), partially erasing a ray from a sun while the real vision worker was busy yielded the same next GRU score as a fresh model on the edited canvas. Undo, redo, clear and a timed sun replay also passed. The demonstration replay identified sun at 2.5 seconds. A separate [rollback test](check-edits.cjs) jumped back to earlier ink and replayed the suffix. All 9,108 score comparisons across 654 cases matched a fresh GRU, including 231 cases where the existing policy already had guesses. This checks state handling. It does not measure recognition accuracy on human erasing.

## Held-out results

Each mode used the same 331 recordings, one per trained category. Each test stopped at the first correct guess or two seconds after the final stroke. Wrong counts include every incorrect submission, including those before a correct one. Median time covers solved rounds only.

| Mode | Solved | Correct on first guess | Wrong guesses | Silent rounds | Median time |
|---|---:|---:|---:|---:|---:|
| Length, original | 220 | 184 | 96 | 59 | 4.5 s |
| Length, GRU | 212 | 197 | 69 | 68 | 5 s |
| Drawing only, original | 129 | 114 | 87 | 138 | 5 s |
| Drawing only, GRU | 145 | 140 | 81 | 113 | 7 s |

With hints, the GRU picked up 3 solves and lost 11. Across the 209 both solved, it took an extra 0.53 seconds on average. Without hints it picked up 21 and lost 5, with a mean delay of 1.93 seconds on the 124 shared solves. The default URL retains the original policy. Use the opt-in link if fewer wrong submissions matter more than speed.

These are simulated live decisions from original stroke times using a Python renderer, empty personal weights and the shipped JavaScript policy. A browser can skip frames on a slow device. These counts do not estimate results on the entire 5,000-word bank, unseen categories or real multiplayer sessions. They measure the whole change in timing policy, including adjusted thresholds.

## Reproducing the experiment

The existing [Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) data is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Strokes are cropped, scaled and rasterized. The [shape model notes](../specialist/README.md) describe the source cache, aliases and split. Two reserved originals per word train the GRU (rows 15 and 16, 662 drawings), one validates it (17), and one tests it (18). All frames and both hint settings for a drawing stay together. The training run used 16,721 eligible observations, 1,505 parameters, AdamW at 0.004, batches of 64 sequences and gradient clipping at 1.0. Epoch 11 of 30 minimized validation loss. The [threshold search](benchmark.cjs) maximized solves minus wrong guesses, with a penalty of three per lost solve beyond three relative to baseline on validation. The JavaScript output matched PyTorch on 12 validation sequences within 0.000001.

From the Sketch Lab folder, use the existing source caches and bundled vision assets. This workspace has local Python dependencies under work. Run these commands in order.

```sh
export PYTHONPATH=../../work/transfer/deps:../../work/large/deps
python3 temporal/prepare.py
python3 temporal/rank.py 15 16 17 18
node temporal/features.cjs 15 16 17 18
python3 temporal/train.py
node temporal/benchmark.cjs
python3 open5000/build.py
node open5000/test-policy.cjs
node temporal/check-edits.cjs
python3 temporal/qa.py
python3 -m http.server 8873 --bind 127.0.0.1 --directory ../../work/gru/browser
```

Open the disposable test page on port 8873 in a foreground tab until it reports **ALL PASSED**. The test uses its own database and real vision worker. Its pointer events are scripted. The ordinary app runs on port 8765.
