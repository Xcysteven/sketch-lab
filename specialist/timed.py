"""Render staggered Quick, Draw! replays at 500 ms and compare both models on identical ink."""
from frames import *
from evaluate import trained
from samples import NEW

def replay_rows():
    # The row at zero-based index 14 was excluded from the fit and fixed-frame evaluation.
    for i,w in enumerate(WORDS):
        if i<250 and i%3!=0:continue
        d=ROOT/'challenge/data' if i<50 else ROOT/'expanded/data' if i<100 else ROOT/'vocabulary250/data' if i<250 else RAW
        row=json.loads((d/(w+'.ndjson')).read_text().splitlines()[14])
        assert row['word']==w
        strokes=row['drawing']
        ticks=[]
        for ms in range(500,strokes[-1][2][-1]+2001,500):
            paths=[]
            for stroke in strokes:
                n=sum(t<=ms for t in stroke[2])
                if n:paths.append([a[:n] for a in stroke])
            if not paths or max(max(max(s[k]) for s in paths)-min(min(s[k]) for s in paths) for k in (0,1))<8:continue
            ticks.append((ms,*make_input(paths)))
        if ticks:yield w,ticks
if __name__=='__main__':
    import hashlib
    keys={};masks=[];tiles=[];rounds=[]
    for w,ticks in replay_rows():
        trace=[]
        for ms,mask,tile in ticks:
            key=hashlib.sha256(mask.tobytes()+tile.tobytes()).digest()
            if key not in keys:
                keys[key]=len(tiles);tiles.append(tile);masks.append(mask)
            trace.append([ms,keys[key],hashlib.sha256(tile.tobytes()).hexdigest()[:16]])
        rounds.append(dict(word=w,added=w in NEW,trace=trace))
    print('Replays',len(rounds),'unique frames',len(tiles),flush=True)
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=5
    opt.inter_op_num_threads=1
    sess=ort.InferenceSession(str(BUNDLE/'vision.onnx'),opt,providers=['CPUExecutionProvider'])
    torch.set_num_threads(3)
    mean=np.array([.48145466,.4578275,.40821073],np.float32)[:,None,None]
    std=np.array([.26862954,.26130258,.27577711],np.float32)[:,None,None]
    z=[]
    for i,im in enumerate(masks):
        a=(1-im.astype(np.float32)/255-mean)/std
        v=sess.run(None,{'pixel_values':a[None]})[0][0]
        z.append(v/np.linalg.norm(v))
        if i%500==0:print(i,flush=True)
    vectors=np.stack(z)
    text=np.fromfile(BUNDLE/'labels.bin','<f4').reshape(len(BANK),512)
    offset=np.fromfile(BUNDLE/'offsets.bin','<f4')
    clip=100*np.einsum('ij,kj->ik',vectors,text,optimize=False)-offset
    assert np.isfinite(clip).all()
    clip.astype('<f4').tofile(WORK/'clip.bin')
    np.stack(tiles).astype('u1').tofile(WORK/'tiles.bin')
    with torch.inference_mode():
        for name,net in [('prior',load_model()),('current',trained(HERE/'shape331.pt'))]:
            out=torch.cat([net(pixels(b)) for b in torch.from_numpy(np.stack(tiles)).split(192)]).numpy()
            out.astype('<f4').tofile(WORK/(name+'.bin'))
    (WORK/'rounds.json').write_text(json.dumps(rounds))
    print('Ready',flush=True)
