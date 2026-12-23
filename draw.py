"""Try all three trained classifiers on the same editable canvas."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageDraw, ImageOps, ImageTk
import torch

from sketch import classifier, normalize, tensor


def load_models():
    models = {}
    for name in ("complete", "partial", "edited"):
        checkpoint = torch.load(Path(__file__).parent / "pilot" / (name+".pt"),
                                map_location="cpu", weights_only=True)
        words = checkpoint["words"]
        model = classifier(len(words))
        model.load_state_dict(checkpoint["weights"])
        models[name] = model.eval()
    return words, models


@torch.inference_mode()
def predictions(ink, words, models):
    box = ink.getbbox()
    if not box or max(box[2]-box[0], box[3]-box[1]) < 25:
        return ["Draw a little more"] * len(models)
    image = tensor([normalize(ink)])
    answers = []
    for model in models.values():
        scores, indices = model(image)[0].softmax(0).topk(3)
        answers.append("\n".join(f"{words[i]:<10} {score:5.1%}" for i, score in zip(indices, scores)))
    return answers


class Lab:
    def __init__(self, root, loaded=None):
        self.words, self.models = loaded if loaded is not None else load_models()
        self.ink = Image.new("L", (440, 440))
        self.history = []
        root.title("Sketch Lab")
        panel = ttk.Frame(root, padding=20)
        panel.pack()
        title = "Draw any of the eight words" if len(self.words)==8 else "Draw a word or try an unfamiliar object"
        ttk.Label(panel, text=title, font=("Helvetica", 21, "bold")).grid(
            row=0, column=0, columnspan=2, sticky="w")
        ttk.Label(panel, text="  ·  ".join(sorted(self.words)), wraplength=690,
                  justify="left").grid(row=1, column=0, columnspan=2,
                                                               sticky="w", pady=(6, 16))
        self.canvas = tk.Canvas(panel, width=440, height=440, highlightthickness=0, cursor="crosshair")
        self.canvas.grid(row=2, column=0)
        self.board = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<Button-1>", self.start)
        self.canvas.bind("<B1-Motion>", self.move)
        controls = ttk.Frame(panel)
        controls.grid(row=3, column=0, sticky="w", pady=(14, 0))
        self.tool = tk.StringVar(value="Pen")
        for tool in ("Pen", "Eraser"):
            ttk.Radiobutton(controls, text=tool, value=tool, variable=self.tool).pack(side="left", padx=5)
        ttk.Button(controls, text="Undo", command=self.undo).pack(side="left")
        ttk.Button(controls, text="Clear", command=self.clear).pack(side="left")
        side = ttk.Frame(panel, padding=(24, 0, 0, 0))
        side.grid(row=2, column=1, sticky="nw")
        self.setup_side(side)
        self.refresh()

    def setup_side(self, side):
        self.answers = []
        for title in ("Finished only", "Mixed progress", "Mixed + erasures"):
            ttk.Label(side, text=title, font=("Helvetica", 16, "bold")).pack(anchor="w")
            label = ttk.Label(side, font=("Menlo", 15), width=21, padding=(0, 10, 0, 26))
            label.pack(anchor="w")
            self.answers.append(label)
        ttk.Label(side, text="Scores are relative to these\neight words only.").pack(anchor="w")

    def remember(self):
        self.history = self.history[-29:] + [self.ink.copy()]

    def start(self, event):
        self.remember()
        self.previous = (event.x, event.y)
        self.move(event)

    def move(self, event):
        pos = (event.x, event.y)
        radius, color = (8, 255) if self.tool.get() == "Pen" else (24, 0)
        draw = ImageDraw.Draw(self.ink)
        draw.line([self.previous, pos], fill=color, width=radius*2)
        draw.ellipse((event.x-radius, event.y-radius, event.x+radius, event.y+radius), fill=color)
        self.previous = pos
        self.refresh()

    def undo(self):
        if self.history:
            self.ink = self.history.pop()
            self.refresh()

    def clear(self):
        self.remember()
        self.ink = Image.new("L", self.ink.size)
        self.refresh()

    def refresh(self):
        self.photo = ImageTk.PhotoImage(ImageOps.invert(self.ink))
        self.canvas.itemconfigure(self.board, image=self.photo)
        self.update_guesses()

    def update_guesses(self):
        for label, answer in zip(self.answers, predictions(self.ink, self.words, self.models)):
            label.configure(text=answer)


if __name__ == "__main__":
    torch.set_num_threads(1)
    root = tk.Tk()
    Lab(root)
    root.mainloop()
