"""Build common frozen scores for each policy. Capture precise halfway times."""
from train import *
sys.path.insert(0,str(ROOT/'specialist'))
from samples import RAW
ckpt=torch.load(WORK/'visual.pt',map_location='cpu',weights_only=True)
model=VisualGRU();model.load_state_dict(ckpt['state']);model.eval()
seen=set()
for j in [15,16,20,21,22,17,18,19]:
    rows=json.loads((CACHE/f'{j}.json').read_text())
    for row in rows:
        assert row['id'] not in seen
        seen.add(row['id'])
    if j not in (18,19):continue
    rows,vec,_,prior=data(j)
    z=100*(vec@texts.T)-offsets
    z[:,indices]+=settings['strength']*torch.log1p(20*prior)
    z/=.85
    assert torch.isfinite(z).all()
    z.numpy().astype('<f4').tofile(WORK/f'{j}.base')
    prior.numpy().astype('<f4').tofile(WORK/f'{j}.prior')
    lengths=[]
    for i,row in enumerate(rows):
        d=ROOT/'challenge/data' if i<50 else ROOT/'expanded/data' if i<100 else ROOT/'vocabulary250/data' if i<250 else RAW
        source=json.loads((d/(row['word']+'.ndjson')).read_text().splitlines()[j])
        assert source['key_id']==row['id']
        lengths.append(source['drawing'][-1][2][-1])
    (WORK/f'{j}.duration').write_text(json.dumps(lengths))
    with torch.inference_mode():
        sample=[]
        for row in rows[:12]:
            ix=list(dict.fromkeys(f[1] for f in row['trace']))
            distinct,inverse=torch.unique_consecutive(vec[ix],dim=0,return_inverse=True)
            x=(distinct-ckpt['mean'])/ckpt['std']
            out=(ckpt['scale']*model(x[None,:],centered)[0]).clamp(-2.,2.)
            sample.append(out[inverse])
        torch.cat(sample).numpy().astype('<f4').tofile(WORK/f'{j}.reference')
    print(j,len(rows),len(vec))
