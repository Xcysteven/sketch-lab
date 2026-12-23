"""Run the timed policy on your own drawings. One click marks a correct guess."""
import argparse
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import ttk

import torch
from PIL import Image

from draw import Lab
import neighbors
from decision import KNOWN, network, rank
from words250 import WORDS, OUT as RESULTS
from train250 import load_model
from guess import DEFAULT_SCORE, Guesser, TICK_MS
from sketch import classifier, normalize, tensor


def load_expanded():
    folder = Path(__file__).parent / "fifty"
    config = json.loads((folder/"policy.json").read_text())
    checkpoint = torch.load(folder/(config["model"]+".pt"), map_location="cpu", weights_only=True)
    words = checkpoint["words"]
    net = classifier(len(words))
    net.load_state_dict(checkpoint["weights"])
    return (words, {"partial":net.eval()}), config["threshold"]


class Play(Lab):
    def __init__(self, root, pilot=False, original=False, use_neighbors=False):
        self.use_neighbors = use_neighbors
        self.rules = {}
        self.length = None
        self.temperature = 1.
        if pilot or original:
            loaded, self.threshold = (None, DEFAULT_SCORE) if pilot else load_expanded()
        elif use_neighbors:
            self.rules = json.loads((neighbors.OUT/"policy.json").read_text())
            for rule in self.rules.values():
                rule["threshold"] = rule["thresholds"]["combined"]
            loaded = (KNOWN, {mode:network(rule["model"]) for mode,rule in self.rules.items()})
            self.banks = neighbors.load_banks(loaded[1])
            self.threshold = self.rules["visual"]["threshold"]
            self.temperature = self.rules["visual"]["temperature"]
        else:
            cfg = json.loads((RESULTS/"policy.json").read_text())
            self.rules = {mode:cfg["rules"][key] for mode,key in cfg["selected"].items()}
            self.strict_threshold = self.rules['visual']['threshold']
            net = load_model()
            loaded = (WORDS, {mode:net for mode in self.rules})
            self.threshold = self.rules["visual"]["threshold"]
            self.temperature = self.rules["visual"]["temperature"]
        super().__init__(root, loaded)

    def change_hint(self, event=None):
        value = self.hint.get()
        self.length = None if value=="Any" else int(value)
        rule = self.rules["length" if self.length else "visual"]
        if not self.use_neighbors:
            self.caution.configure(state="normal" if self.length else "disabled")
        self.temperature = rule["temperature"]
        cautious = not self.use_neighbors and self.length and self.strict.get()
        self.threshold = self.policy.threshold = self.strict_threshold if cautious else rule["threshold"]
        self.policy.reset_evidence()
        self.evidence.set("")
        self.update_guesses()
        if self.length and all(len(w)!=self.length for w in self.words):
            self.status.set("No matching words")
        elif self.started is not None and not self.policy.stopped:
            self.status.set("Watching the drawing")

    def setup_side(self, side):
        self.policy = Guesser(self.threshold)
        self.timer = None
        self.started = None
        self.status = tk.StringVar(value="Start drawing to begin")
        self.log = tk.StringVar()
        self.evidence = tk.StringVar()
        ttk.Label(side, text="Guesses", font=("Helvetica", 18, "bold")).pack(anchor="w")
        if self.rules:
            options = ttk.Frame(side)
            options.pack(anchor="w", pady=(7,0))
            ttk.Label(options,text="Word length").pack(side="left")
            self.hint = ttk.Combobox(options, width=5, state="readonly",
                                      values=["Any"]+list(range(1,16)))
            self.hint.current(0)
            self.hint.pack(side="left",padx=8)
            self.hint.bind("<<ComboboxSelected>>",self.change_hint)
            self.strict = tk.BooleanVar(value=False)
            self.caution = ttk.Checkbutton(side,text="Cautious with hints", variable=self.strict,
                                            command=self.change_hint, state="disabled")
            if self.use_neighbors:
                ttk.Label(side,text="Confidence + 5 neighbors").pack(anchor="w",pady=(4,0))
            else:
                self.caution.pack(anchor="w",pady=(4,0))
        ttk.Label(side, textvariable=self.status, width=26).pack(anchor="w", pady=(6,14))
        ttk.Label(side, textvariable=self.evidence).pack(anchor="w")
        self.cutoff = tk.StringVar()
        ttk.Label(side, textvariable=self.cutoff).pack(anchor="w")
        area = ttk.Frame(side, width=225, height=142)
        area.pack(anchor="w")
        area.pack_propagate(False)
        ttk.Label(area, textvariable=self.log, font=("Menlo", 15),
                  justify="left", anchor="nw").pack(anchor="w")
        self.correct = ttk.Button(side, text="Got it", command=self.finish, state="disabled")
        self.correct.pack(fill="x")
        ttk.Button(side, text="New round", command=self.new_round).pack(fill="x", pady=6)
        ttk.Label(side, text="Clear keeps past guesses.\nNew round resets them.").pack(anchor="w", pady=6)

    def update_guesses(self):
        # Called on canvas changes. Only tick() may submit an answer.
        self.cutoff.set(f"{len(self.words)} words  ·  cutoff {self.policy.floor:.3f}")
        if self.policy.stopped:
            return
        if not self.ink.getbbox():
            self.policy.reset_evidence()
            self.evidence.set("")
            self.status.set("Start drawing to begin" if self.started is None else "Waiting for more ink")
        elif self.started is None:
            self.started = time.monotonic()
            self.status.set("Watching the drawing")
            self.timer = self.canvas.after(TICK_MS, self.tick)

    @torch.inference_mode()
    def tick(self):
        self.timer = None
        if self.policy.stopped:
            return
        box = self.ink.getbbox()
        if box and max(box[2]-box[0], box[3]-box[1]) >= 25:
            # Timestamp the canvas before computing any uncached neighbor vectors.
            ms = round((time.monotonic() - self.started)*1000)
            frame = normalize(self.ink)
            mode = ("length" if self.length else "visual") if self.rules else "partial"
            lengths = torch.tensor([self.length]) if self.length else None
            if self.use_neighbors:
                rule = self.rules[mode]
                indices,p,similarity,_ = neighbors.features(
                    self.models[mode],self.banks[mode],tensor([frame]),lengths,rule)
                scores = neighbors.score(p,similarity,rule)
            else:
                logits = self.models[mode](tensor([frame]))
                scores, indices = rank(logits,self.temperature,lengths,self.words)
            idx = indices.item()
            if idx < 0:
                self.policy.reset_evidence()
                self.evidence.set("")
                self.status.set("No matching words")
                self.timer = self.canvas.after(TICK_MS, self.tick)
                return
            if self.use_neighbors:
                self.evidence.set(f"{self.words[idx]}  ·  confidence {p.item():.3f}\n"
                                  f"Similarity {similarity.item():.3f}  ·  gate {scores.item():.3f}")
            else:
                self.evidence.set(f"Top score {scores.item():.3f}")
            guess = self.policy.observe(ms, frame.tobytes(), self.words[idx], scores.item())
            if guess:
                self.cutoff.set(f"{len(self.words)} words  ·  cutoff {self.policy.floor:.3f}")
                self.log.set("\n".join(f"{g['ms']/1000:5.1f}s   {g['word']}" for g in self.policy.guesses[-6:]))
                self.correct.configure(state="normal")
            if len(self.policy.guesses) >= self.policy.limit:
                self.status.set("Guess limit reached")
                return
            self.status.set("Considering a guess" if self.policy.pending else "Waiting for more clues")
        else:
            self.policy.reset_evidence()
            self.evidence.set("")
            self.status.set("Waiting for more ink")
        self.timer = self.canvas.after(TICK_MS, self.tick)

    def move(self, event):
        if self.tool.get() == "Eraser":
            self.policy.reset_evidence()
        super().move(event)

    def undo(self):
        self.policy.reset_evidence()
        super().undo()

    def finish(self):
        self.policy.stopped = True
        if self.rules:
            self.hint.configure(state="disabled")
        if self.timer is not None:
            self.canvas.after_cancel(self.timer)
            self.timer = None
        self.status.set("Solved")
        self.correct.configure(state="disabled")

    def new_round(self):
        self.finish()
        self.policy = Guesser(self.threshold)
        self.started = None
        self.history.clear()
        self.log.set("")
        self.ink = Image.new("L", self.ink.size)
        if self.rules:
            self.hint.configure(state="readonly")
            self.hint.current(0)
            self.change_hint()
        self.refresh()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true", help="Use the original eight-word model")
    mode.add_argument("--original", action="store_true", help="Use the previous 50-word model")
    mode.add_argument("--neighbors", action="store_true", help="Use the learned embedding gate")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = tk.Tk()
    Play(root, pilot=args.pilot, original=args.original, use_neighbors=args.neighbors)
    root.title("Sketch Lab · Timed guesses")
    root.mainloop()
