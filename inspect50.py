"""Illustrate one correct guess, one abstention and one false guess."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data50 import OUT, originals, KNOWN
from evaluate50 import load_net
from sketch import render, normalize, tensor
from guess import TICK_MS


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    policy = json.loads((OUT/"policy.json").read_text())
    model = load_net(policy["model"])
    rounds = [json.loads(s) for s in (OUT/(policy["model"]+"_rounds.jsonl")).read_text().splitlines()]
    fig = plt.figure(figsize=(10.5,4.9),facecolor="#ffffff")
    fig.text(.036,.89,"When should the model guess?",fontsize=21,weight="bold",color="#102c41")
    fig.text(.036,.815,f"The same word must lead twice in a row, scoring at least {policy['threshold']:.3f} at both checks.",
             fontsize=12,color="#415366")
    for i,word in enumerate(("bicycle","giraffe","motorbike")):
        row = originals(word)[0]
        game = next(g for g in rounds if g["id"] == row["key_id"])
        duration = game["duration_ms"]
        ms = game["guesses"][0]["ms"] if game["guesses"] else (duration+1000)//TICK_MS*TICK_MS
        frames = [normalize(render(row["drawing"], min(1,(t+.001)/duration))) for t in (ms-TICK_MS,ms)]
        scores, ids = model(tensor(frames)).softmax(1).max(1)
        names = [KNOWN[idx] for idx in ids]
        print(word, names, scores.tolist(),game["guesses"])
        if game["guesses"]:
            assert names[0] == names[1] == game["guesses"][0]["word"]
            assert min(scores) >= policy["threshold"]
        center=.18+.318*i
        ax = fig.add_axes([center-.115,.411,.23,.302])
        ax.imshow(frames[-1], cmap="gray_r", vmin=0,vmax=255,interpolation="bicubic")
        ax.axis("off")
        info = f"{word.capitalize()}  ·  {'known' if word in KNOWN else 'unseen'}"
        fig.text(center,.341,info,ha="center",size=13,weight="bold",color="#142c41")
        fig.text(center,.265,f"{names[0]} {scores[0]:.2f}   →   {names[1]} {scores[1]:.2f}",
                 ha="center",size=11,color="#46596b")
        decision = "Waited" if not game["guesses"] else "Guessed "+game["guesses"][0]["word"]
        good = game["solved"] or (not game["guesses"] and word not in KNOWN)
        fig.text(center,.173,decision,ha="center",size=14,weight="bold",color="#04745c" if good else "#b0431e")
    fig.text(.035,.045,"First test sketch in each category, shown at the first guess or final check.  Source  Google Quick, Draw!  /  CC BY 4.0",
             fontsize=9,color="#4f6474")
    fig.savefig(OUT/"examples.png",dpi=135)


if __name__ == "__main__":
    main()
