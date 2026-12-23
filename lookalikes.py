"""Render two selected fresh test rounds at the time of the first guess."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from challenge_data import FRESH, RESULTS
from sketch import render, normalize

games = {g["id"]:g for g in map(json.loads,(RESULTS/"random_cal_length.jsonl").read_text().splitlines())}
fig = plt.figure(figsize=(9,4.6),facecolor="white")
fig.text(.04,.89,"Two five-letter drawings, one guess",fontsize=19,weight="bold",color="#142d44")
fig.text(.04,.807,"Both sketches passed the 0.513 cutoff twice. The higher 0.812 cutoff would have waited here.",
         fontsize=10,color="#45586a")
for i,uid in enumerate(["6586655584550912","5246546469715968"]):
    game=games[uid]
    item=next(row for row in map(json.loads,(FRESH/(game["answer"]+".ndjson")).read_text().splitlines())
              if row["key_id"]==uid)
    g=game["guesses"][0]
    y=.49-.326*i
    for left,f in ((.055,(g["ms"]+.001)/game["duration_ms"]),(.423,1)):
        ax=fig.add_axes([left,y,.20,.225])
        ax.imshow(normalize(render(item["drawing"],f)),cmap="gray_r",vmin=0,vmax=255,interpolation="bicubic")
        ax.axis("off")
    color="#007461" if game["solved"] else "#ae4021"
    fig.text(.27,y+.124,"cloud",fontsize=14,weight="bold",color=color)
    fig.text(.27,y+.052,f"{g['score']:.3f} score",fontsize=10,color="#415568")
    fig.text(.155,y-.032,f"At {g['ms']/1000:.1f} s",ha="center",size=10,color="#415568")
    fig.text(.523,y-.032,"Finished",ha="center",size=10,color="#415568")
    fig.text(.68,y+.121,game["answer"].capitalize(),fontsize=15,weight="bold",color="#142d44")
    fig.text(.68,y+.053,"Correct guess" if game["solved"] else "Outside the vocabulary",fontsize=11,color=color)
fig.text(.04,.028,"Selected test rounds   /   Google Quick, Draw!   /   CC BY 4.0   /   Cropped to visible ink",fontsize=9,color="#54687c")
fig.savefig(RESULTS/"lookalikes.png",dpi=140)
