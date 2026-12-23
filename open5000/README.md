# Sketch Lab with 5,000 prompts

[Play online](https://xcysteven.github.io/sketch-lab/) · [Browse every prompt](words.txt) · [Training and evaluation](../specialist/README.md)

Choose one of three prompts and start drawing. The default [Everyday set](common.txt) contains 730 familiar prompts across 12 themes. Each deal offers three different themes and includes at least one directly trained category. The picker skips the last eight deals, including shuffles. Select **All 5,000** for unrestricted prompts. In **Word bank**, use **Everyday prompts only** to browse the shorter list. The guesser sees only the visible ink and, if enabled, the length of each word in order. The game scores all 5,000 prompts before filtering. **Coral reef** matches 78 prompts with a 5 + 4 pattern. **Rain cloud** matches 46 with 4 + 5. **Rainstorm** is one of 430 single nine-letter words. Free draw also offers a total with any spacing. **Book** and **fish** are two of 560 four-letter answers.

The bank contains 4,257 single words and 743 short phrases. It favors familiar, concrete English nouns. Some choices are unusual, have several meanings or are hard to illustrate. Open **Word bank** to search. Toggle **Length hint** off to try all 5,000 at once.

## Test words the GRU never trained on

[Open Unseen words](https://xcysteven.github.io/sketch-lab/unseen.html) to compare CLIP and two independent GRUs on the same sketch. Each test group loads a model pair that excluded those words. You can draw or replay an example. This page keeps personal learning separate. Read the [held-out results and testing procedure](../temporal/unseen/README.md).

## Experimental visual memory

[Try CLIP + timing](https://xcysteven.github.io/sketch-lab/?gru=clip) to let recent drawing shapes adjust all 5,000 scores. [Timing only](https://xcysteven.github.io/sketch-lab/?gru=1) keeps the original rankings and uses memory to decide when to guess. Use the **GRU memory** switch and menu to compare them. Erasing, undo, redo and clear reset both memories while keeping submitted guesses. See the [visual GRU walkthrough and replay results](../temporal/visual/README.md).

## Drawing and learning

- Use P for pen, E for eraser, Command or Ctrl + Z for undo and add Shift for redo. The model checks the visible shape roughly twice a second. All pen colors count equally. Erasing changes the next prediction.
- In **Pick a word**, **New round** saves the drawing process and teaches a small personal classifier the chosen label, including after a miss. **Skip** discards the attempt. Free draw and Replay do not train. The replay set is smaller than the word bank.
- Open **Training** to inspect or export saved drawings. The browser stores examples and personal weights locally in IndexedDB. Use the same browser profile, host and port to keep access. Older saved examples can be reused. This version stores its own weights separately. Clearing site data removes the browser's copy.

## What the model learned

The live simulator combines a [331-category sketch classifier](../specialist/words.txt) with pretrained [CLIP](https://github.com/openai/CLIP). CLIP compares the 224 × 224 ink mask with descriptions for all 5,000 answers. The smaller network uses a 32 × 32 mask and adds evidence for labels it learned from drawings. A separate personal classifier learns corrections from your saved rounds. The app keeps up to three training masks per saved round and replays older masks into a separate checkpoint when the model changes.

## How the AI decides to guess

A length hint divides each compatible word’s original score by the sum of scores for all prompts matching that pattern. For example, if **pillow** gets 8% overall and matching single six-letter words together have 20%, pillow has a 40% share among those answers. Hover over a row to see the original score. The percentage describes relative support. It can overstate the chance of being right.

For a trained category, a second classifier checks the leader’s scores, its lead over the runner-up and how strongly the shape model supports it. Other words must have at least twice the runner-up score, 12% of matching scores and sufficient evidence across the whole bank. The AI checks the leader twice. After a wrong guess, the game excludes that answer and divides each remaining raw score by the sum of all remaining matching scores. This happens immediately and persists through edits. In Free draw, click **Wrong** to reject a guess manually.

Guesses are spaced at least 1.5 seconds apart. One follow-up is allowed on unchanged ink. Strong guesses still need their original evidence checks. A tentative follow-up needs a pause, at least 25% of the remaining score and twice the runner-up’s score, plus the original evidence checks. The limit is 20 guesses.

See [training and replay results](../specialist/README.md) for the comparison with the previous model. Run `node open5000/test-policy.cjs` from the Sketch Lab directory to test the rules.

## Restart and rebuild

If the local server has stopped, run this command from the Sketch Lab directory and open the play link above.

```sh
python3 -m http.server 8765 --bind 127.0.0.1 --directory simulator/dist
```

The web worker loads the bundled model, text vectors and WebAssembly runtime locally. Keep the assets together. Opening the HTML directly from disk blocks the full model. The [classic version](../simulator/dist/classic.html) works as a standalone file.

Run `python3 open5000/build.py` from the Sketch Lab directory to rebuild the page with the bundled assets. For changes to the sketch classifier, follow the [export instructions](../specialist/README.md). The bank order determines the rows in both binary tables. After changing labels, regenerate those tables before building. [encode.py](encode.py) takes the folder containing the tokenizer and ONNX text model. [measure.py](measure.py) and [calibrate.py](calibrate.py) regenerate the original CLIP offsets and historical 250-class baseline. The current evaluation lives in the specialist directory.

## Sources

- [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) provided strokes for training, evaluation and replay. Sketch Lab rescales and rasterizes them under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Xenova's ONNX conversion of CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523) and [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) support local inference. The bundle includes [CLIP](../simulator/dist/open/CLIP-LICENSE.txt) and [runtime](../simulator/dist/open/ORT-LICENSE.txt) licenses and [third-party notices](../simulator/dist/open/ORT-NOTICES.txt).
- Prompt selection used [Brysbaert, Warriner and Kuperman's English concreteness ratings](https://github.com/ArtsEngine/concreteness/blob/master/Concreteness_ratings_Brysbaert_et_al_BRM.txt), [Princeton WordNet 3.0](WordNet-LICENSE.txt) and Robyn Speer's [wordfreq 3.1.1](https://github.com/rspeer/wordfreq) English frequencies. The edited prompt lists are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
