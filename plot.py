"""Plot the saved measurements without running training again."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent
pilot = json.loads((root/"pilot/results.json").read_text())["models"]
rates = json.loads((root/"rates/validation.json").read_text())
colors = ["#47628A", "#008269", "#C65D2A"]
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9))
fig.subplots_adjust(left=.07, right=.97, bottom=.25, top=.72, wspace=.27)
fig.text(.04, .895, "How early can the model guess?", fontsize=21, weight="bold", color="#152E43")
fig.text(.04, .825, "Eight Quick, Draw! categories    /    800 validation drawings    /    Top guess accuracy at 50% of drawing time",
         fontsize=11, color="#415368")
for ax, title in zip(axes, ["Change the training examples", "Change the learning rate"]):
    ax.set_title(title, loc="left", pad=12, weight="bold", fontsize=12, color="#152E43")
    ax.set_ylim(48, 86)
    ax.set_yticks([50,60,70,80])
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_xticks(range(1,9))
    ax.grid(axis="y", color="#DCE4E9")
    ax.tick_params(length=0, pad=7, colors="#415368")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Epoch", color="#415368", labelpad=7)
for i, (mode, label) in enumerate(zip(["complete","partial","edited"], ["Finished only","Mixed progress","+ Erasures"])):
    ys = [row["validation"]["50%"]["top1"]*100 for row in pilot[mode]["history"]]
    axes[0].plot(range(1,9), ys, label=label, lw=2.3, color=colors[i], marker="o", ms=4)
for i, (rate, rows) in enumerate(rates.items()):
    ys = [row["validation"]["50%"]["top1"]*100 for row in rows]
    axes[1].plot(range(1,9), ys, label=rate, lw=2.3, color=colors[i], marker="o", ms=4)
for ax in axes:
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.23), frameon=False, ncol=3, fontsize=9.5,
              handlelength=1.5, columnspacing=1.3)
fig.text(.04,.025,"Left uses Adam at 0.002. Right uses mixed progress without erasures. All runs start from the same weights.", fontsize=9, color="#415368")
fig.savefig(root/"learning.png", dpi=140)
