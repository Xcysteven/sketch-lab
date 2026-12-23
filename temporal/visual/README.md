# Visual memory for Sketch Lab

[Try CLIP + timing](https://xcysteven.github.io/sketch-lab/?gru=clip) · [Timing only](https://xcysteven.github.io/sketch-lab/?gru=1) · [Original](https://xcysteven.github.io/sketch-lab/)

In **Replay**, run a drawing, change the menu beside **GRU memory**, then restart that drawing. Keep the length hint fixed. Compare which words reach the top and which guesses appear in the history. In **Free draw**, try a circle followed by rays, then erase a ray. A change of mode resets memory. The ordinary URL preserves the original guesser.

## What changed

The original ranker compares the current ink to 5,000 text descriptions using [CLIP](https://github.com/openai/CLIP). A frozen sketch classifier also provides shape evidence for 331 words. The [timing GRU](../README.md) watches scores and decides whether to speak. The new **visual GRU** reads a sequence of image embeddings and changes the ranking before the timing decision.

1. About twice a second, the vision worker converts visible ink into 512 normalized CLIP features. Each changed embedding advances the visual GRU once. Repeated identical vectors during a pause add no evidence.
2. The model standardizes those features using training statistics. A [GRU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) keeps 64 numbers between frames. Its reset gate controls how previous memory contributes to a proposed new state. Its update gate mixes that proposal with the old state.
3. A learned projection maps that state to a direction in CLIP's 512-dimensional space. Dot products with centered text vectors give one score adjustment per word, capped at ±2 logit units. The browser combines the projection and text vectors into one precomputed matrix. The [export](visual.bin) is 1,728,000 bytes.
4. The app adds these corrections to the frozen scores, applies any personal classifier, then uses the optional letter count. The timing GRU keeps its original thresholds and the same 20-guess cap. The visual GRU never receives the target, candidate offers or hint. Personal training stays separate.

## Training

We sampled [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) stroke recordings at 500 ms intervals, cropped and rasterized the visible strokes, and cached the frozen CLIP embeddings and shape logits. The source is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the [drawing splits and aliases](../../specialist/README.md).

The [training loop](train.py) used five originals for each of 331 labels, or 1,655 drawings with 24,119 changed embeddings. All frames of a drawing stay together. The answer provides the training label at every step. If the target is helicopter, cross-entropy rewards the combined score for helicopter relative to the other 330 training descriptions. A penalty discourages large corrections. Backpropagation through time updates the GRU and output projection. CLIP, text embeddings, shape model and timing model stay frozen. The model is causal and gets no future strokes or time-to-finish signal.

The 143,744 trainable parameters used AdamW at 0.002 with weight decay 0.03, input dropout 0.2, a squared-correction penalty of 0.03, gradient clipping at 1 and 64 sequences per batch. We selected epoch 9 of 20 and correction strength 1.0 by validation cross-entropy on 331 separate drawings. [Training history](training.json) includes all four strength settings. Rows 15, 16, 20, 21 and 22 trained the model. Row 17 was reserved for validation. Rows 18 and 19 were held out for testing. The first test row was also used to evaluate the earlier timing system. No evaluation drawing entered either GRU fit.

## Live replay results

Each mode saw the same 662 recorded drawings, two per category. We replayed their original timing with a Python renderer and the browser's JavaScript models, no personal weights and up to two seconds after the last stroke. A correct submission ends scoring for that round. The ranking checks continue independently. Halfway means the last observation at or before half the recorded drawing time. Four drawings with no usable ink at that point count as misses. Wrong guesses count submissions, including those in rounds eventually solved. Median time covers solved rounds only.

| Hint | Model | Solved | Correct first guess | Wrong guesses | Silent | Right word first halfway | Median solve |
|---|---|---:|---:|---:|---:|---:|---:|
| Length | Original | 457 | 385 | 183 | 113 | 169 | 5 s |
| Length | Timing only | 442 | 405 | 135 | 128 | 169 | 5 s |
| Length | CLIP + timing | 456 | 428 | 102 | 136 | 192 | 5 s |
| Length | Visual state reset each frame | 451 | 419 | 120 | 127 | 187 | 5 s |
| None | Original | 257 | 224 | 183 | 272 | 86 | 5.5 s |
| None | Timing only | 292 | 277 | 156 | 237 | 86 | 7.5 s |
| None | CLIP + timing | 307 | 292 | 134 | 239 | 93 | 7.5 s |
| None | Visual state reset each frame | 302 | 288 | 133 | 245 | 91 | 7.5 s |

With hints the new mode solved 23 rounds that timing alone missed, and missed 9 it solved. One helicopter drawing ended with **jackrabbit** leading under timing only and **crustacean** leading with visual state reset each frame. With history the model guessed **helicopter** at 11.5 seconds. On a frying pan drawing, timing alone guessed correctly at 6 seconds while the new mode stayed silent.

The reset control uses the same trained network and preserves the timing GRU. Carrying visual history added five solves in each mode. That small difference is uncertain. Resampling 331 words with both drawings kept together 10,000 times gave approximate 95% intervals of −5 to +15 solves with hints and −7 to +16 without. With hints, visual history prevented 18 wrong guesses compared with the reset control, with an interval of 6 to 30 fewer. Without hints it made one more wrong guess. Much of the ranking gain survives on a single frame. These checks do not establish generalization to the 4,669 other words, real multiplayer games or personal drawing styles.

[Full metrics](results.json) · [Paired uncertainty estimates](paired.json) · [Per-round guesses and leaders](rounds.json)

## Erasing and browser checks

An erase invalidates in-flight predictions and clears both GRU states. After release, the next check starts from remaining pixels. Undo, redo, clear, changes of mode, and new rounds also reset memory. Submitted guesses and cooldown survive edits. This behavior is explicit because the source traces have no natural eraser events. A tiny correction can cost useful history.

The [browser test](../browser-check.js) used the real ONNX worker and scripted canvas edits. After a partial erase, all 5,000 scores matched a clean run on the remaining canvas to within 0.0000001. It checked that unchanged ink did not accumulate, stale worker replies were discarded, undo and redo restored the expected pixels, and a blank canvas stayed silent. A real-time demonstration replay identified sun at 2.5 seconds. JavaScript and PyTorch agreed within 0.000004 across 1,880,000 logit adjustments from 24 test recordings.

## Reproduce in this workspace

Use the existing Sketch Lab folder, local model assets and source caches. Skip extraction for rows already cached. The full ranking benchmark uses the shipped timing rules.

```sh
export PYTHONPATH=../../work/transfer/deps:../../work/large/deps
python3 temporal/prepare.py 15 16 17 18 19 20 21 22
python3 temporal/visual/train.py
python3 open5000/build.py
python3 temporal/visual/evaluate.py
node temporal/visual/benchmark.cjs
python3 temporal/visual/paired.py
node open5000/test-policy.cjs
python3 temporal/qa.py
python3 -m http.server 8873 --bind 127.0.0.1 --directory ../../work/gru/browser
```

The disposable test page uses its own database on port 8873. Open it in a foreground tab to run the live check. The playable app uses port 8765.
