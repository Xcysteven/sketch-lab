# Sketch Lab

[Play Sketch Lab](https://xcysteven.github.io/sketch-lab/) · [Compare three models](https://xcysteven.github.io/sketch-lab/unseen.html) · [Play the smaller version](https://xcysteven.github.io/sketch-lab/classic.html)

Choose one of three prompts and draw it. The default [Everyday set](open5000/common.txt) offers 730 familiar prompts. Switch to **All 5,000** for the full range. The AI sees your canvas and, optionally, the length of each word, including where spaces go. Try erasing part of the drawing, switching off the length hint or turning on [CLIP + GRU memory](https://xcysteven.github.io/sketch-lab/?gru=clip).

The full game downloads about 110 MB on first use. The browser runs inference locally. Personal examples stay in that browser's site storage. The 250-word version works as a standalone HTML file.

## What the models know

The guesser ranks [5,000 prompts](open5000/words.txt). A sketch classifier covers [331 categories](specialist/words.txt) directly. For the others, it relies on CLIP and any locally saved examples. The length hint filters guesses by word boundaries. For example, **coral reef** matches 5 + 4, which rules out **rain cloud** (4 + 5) and **rainstorm** (9). The selected word is used to check guesses and label saved examples.

The [comparison lab](https://xcysteven.github.io/sketch-lab/unseen.html) runs CLIP alongside two recurrent models trained with 5 or 50 drawings per training category. Choose a prompt or replay a public sketch. Each test category was withheld from both GRUs in its group. CLIP was pretrained separately. See the [test results and limitations](temporal/unseen/README.md).

## Run locally

The site includes its exported weights and browser runtime. From the repository root, run

```sh
python3 -m http.server 8765 --bind 127.0.0.1 --directory simulator/dist
```

Open [localhost](http://127.0.0.1:8765/). Use HTTP or HTTPS for the full model so the browser can load its worker and assets.

## Build and publish

The main branch holds source and bundled assets. To rebuild both pages and check the guessing policy, use Python 3 and Node.js. The last check also requires NumPy.

```sh
python3 open5000/build.py
python3 temporal/unseen/build.py
node open5000/test-policy.cjs
node open5000/test-prompts.cjs
node simulator/test-learning.cjs
python3 temporal/unseen/check.py
```

Commit the rebuilt files on main, then run `./publish.sh`. GitHub Pages serves the root of the gh-pages branch. Only the contents of `simulator/dist` go to that branch.

The training scripts document the experiments. Running them from scratch requires separately downloaded source datasets, pretrained models and intermediate features. Raw training data, personal drawings and local caches are excluded from this repository.
## Sources

- [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) provided strokes for training, evaluation and replay. Sketch Lab rescales and rasterizes them under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Xenova's ONNX conversion of CLIP ViT-B/32](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523) and [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) support local inference. The bundle includes [CLIP](simulator/dist/open/CLIP-LICENSE.txt) and [runtime](simulator/dist/open/ORT-LICENSE.txt) licenses and [third-party notices](simulator/dist/open/ORT-NOTICES.txt).
- Prompt selection used [Brysbaert, Warriner and Kuperman's English concreteness ratings](https://github.com/ArtsEngine/concreteness/blob/master/Concreteness_ratings_Brysbaert_et_al_BRM.txt), [Princeton WordNet 3.0](open5000/WordNet-LICENSE.txt) and Robyn Speer's [wordfreq 3.1.1](https://github.com/rspeer/wordfreq) English frequencies. The edited prompt lists are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
