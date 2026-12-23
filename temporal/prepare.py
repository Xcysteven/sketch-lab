"""Extract fresh, separate sequences. Reuse predictions for static canvas ticks."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'specialist'),str(ROOT/'open5000'),str(ROOT)]
from frames import WORDS,RAW,BANK,BUNDLE,make_input,torch,np,ort,pixels
from evaluate import trained
OUT=ROOT.parents[1]/'work/gru'
OUT.mkdir(exist_ok=True,parents=True)
opt=ort.SessionOptions()
opt.intra_op_num_threads=5
opt.inter_op_num_threads=1
sess=ort.InferenceSession(str(BUNDLE/'vision.onnx'),opt,providers=['CPUExecutionProvider'])
torch.set_num_threads(3)
net=trained(ROOT/'specialist/shape331.pt')
mean=np.array([.48145466,.4578275,.40821073],np.float32)[:,None,None]
std=np.array([.26862954,.26130258,.27577711],np.float32)[:,None,None]
seen=set()
for j in (list(map(int,sys.argv[1:])) or [15,16,17,18]):
    rounds=[];vectors=[];tiles=[]
    for i,w in enumerate(WORDS):
        d=ROOT/'challenge/data' if i<50 else ROOT/'expanded/data' if i<100 else ROOT/'vocabulary250/data' if i<250 else RAW
        row=json.loads((d/(w+'.ndjson')).read_text().splitlines()[j])
        assert row['word']==w and row['key_id'] not in seen
        seen.add(row['key_id'])
        strokes=row['drawing']
        trace=[];prev=None
        for ms in range(500,strokes[-1][2][-1]+2001,500):
            paths=[]
            for stroke in strokes:
                n=sum(t<=ms for t in stroke[2])
                if n:paths.append([a[:n] for a in stroke])
            if not paths or max(max(max(s[k]) for s in paths)-min(min(s[k]) for s in paths) for k in (0,1))<8:continue
            mask,tile=make_input(paths)
            key=mask.tobytes()+tile.tobytes()
            if key!=prev:
                a=(1-mask.astype(np.float32)/255-mean)/std
                v=sess.run(None,{'pixel_values':a[None]})[0][0]
                vectors.append(v/np.linalg.norm(v))
                tiles.append(tile)
                prev=key
            trace.append([ms,len(tiles)-1,hashlib.sha256(tile.tobytes()).hexdigest()[:16]])
        if trace:rounds.append(dict(word=w,id=row['key_id'],trace=trace))
        if i%50==0:print(j,i,len(tiles),flush=True)
    with torch.inference_mode():
        cnn=torch.cat([net(pixels(b)) for b in torch.from_numpy(np.stack(tiles)).split(192)]).numpy()
    np.stack(vectors).astype('<f4').tofile(OUT/f'{j}.vec')
    cnn.astype('<f4').tofile(OUT/f'{j}.cnn')
    (OUT/f'{j}.json').write_text(json.dumps(rounds))
    print('Ready',j,len(rounds),len(tiles),flush=True)
