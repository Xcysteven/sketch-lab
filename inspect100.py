"""Plot the actual timed strokes and decisions for a prior book-to-fish mistake."""
import json
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from decision import network, rank
from train100 import load_model
from words100 import ROOT, OUT, KNOWN, WORDS
from sketch import normalize, render, tensor
from replay import play_trace

@torch.inference_mode()
def inspect():
    torch.set_num_threads(2)
    row=next(r for r in map(json.loads,(ROOT/'challenge/data/book.ndjson').open()) if r['key_id']=='6498465611776000')
    strokes=row['drawing']
    duration=strokes[-1][2][-1]
    times=list(range(500,duration+1001,500))
    tiles=[normalize(render(strokes,min(1,(ms+.001)/duration))) for ms in times]
    frames=tensor(tiles)
    fig,axes=plt.subplots(1,3,figsize=(11,4.35))
    fig.subplots_adjust(left=.03,right=.97,top=.75,bottom=.30,wspace=.12)
    fig.text(.04,.90,'When did the sketch look like a book?',fontsize=19,weight='bold',color='#202541')
    fig.text(.04,.825,'One held-out sketch  /  Four-letter hint  /  Checks every half second',fontsize=11,color='#545a76')
    stops=[2500,4500,9000]
    for ax,stop in zip(axes,stops):
        for xs,ys,ts in strokes:
            n=sum(t<=stop for t in ts)
            ax.plot(xs[:n],ys[:n],color='#354fce',linewidth=3.6,solid_capstyle='round')
        ax.set(xlim=(480,1210),ylim=(550,0),aspect='equal')
        ax.axis('off')
        ax.set_title(f'{stop/1000:.1f} seconds',fontsize=12,color='#202541',weight='bold')
    for i,(words,net,folder) in enumerate([(KNOWN,network('random'),ROOT/'challenge'),(WORDS,load_model(),OUT)]):
        cfg=json.loads((folder/'policy.json').read_text())
        rule=cfg['rules'][cfg['selected']['length']]
        z=net(frames)
        scores,indices=rank(z,rule['temperature'],torch.full((len(tiles),),4),words)
        trace=[(ms,t.tobytes(),words[int(j)],float(s)) for ms,t,s,j in zip(times,tiles,scores,indices)]
        game=play_trace(row['key_id'],'book',duration,trace,rule['threshold'],20)
        print(len(words),game)
        for ax,stop in zip(axes,stops):
            guesses=[p for p in game['guesses'] if p['ms']<=stop]
            phrase=', '.join(g['word'] for g in guesses) or 'waiting'
            color='#127355' if phrase.endswith('book') else '#aa3f32' if guesses else '#555c77'
            ax.text(.5,-.13-i*.17,f'{len(words)} words   {phrase}',ha='center',transform=ax.transAxes,color=color,fontsize=11,weight='bold')
    fig.text(.04,.035,'Cumulative guesses on this replay. Timed strokes adapted from Google Quick, Draw! (CC BY 4.0).',fontsize=9,color='#545a76')
    fig.savefig(OUT/'book-replay.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    inspect()
