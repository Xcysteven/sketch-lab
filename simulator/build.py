"""Bundle the trained CNN and timestamped Quick Draw examples into an offline page."""
from pathlib import Path
import sys, json, base64, hashlib
import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from words100 import OUT as PREVIOUS, EXTRA
from words250 import OUT as RESULTS, WORDS as KNOWN, MORE
from train250 import load_model

def packed(weights):
    return base64.b64encode(np.concatenate([v.detach().cpu().numpy().ravel()
                for v in weights]).astype('<f4').tobytes()).decode('ascii')

def bundle():
    cfg=json.loads((RESULTS/'policy.json').read_text())
    data={'words':KNOWN,'rules':{},'examples':[]}
    torch.set_num_threads(2)
    with np.load(RESULTS/'anchors.npz') as archive:
        assert tuple(archive['words'])==KNOWN
        anchors=torch.from_numpy(archive['images'][:,:20].copy()).flatten(0,1).unsqueeze(1).float()/255
    for mode,key in cfg['selected'].items():
        rule=cfg['rules'][key].copy()
        net=load_model()
        with torch.no_grad():
            rule['center']=torch.cat([net[:-1](x) for x in anchors.split(128)]).mean(0).tolist()
        arrays=[]
        for i in (0,4,8):
            layer=fuse_conv_bn_eval(net[i],net[i+1])
            arrays.extend([layer.weight,layer.bias])
        rule['weights']=packed(arrays+[net[-1].weight,net[-1].bias])
        data['rules'][mode]=rule
    # Recompute personal features only when the model or its calibration changes.
    payload=json.dumps(data['rules'],sort_keys=True,separators=(',',':')).encode()
    data['version']=hashlib.sha256(payload).hexdigest()[:16]
    # Pick reproducible demonstration sketches, including difficult and out-of-vocabulary cases.
    # Use only the 30 test originals for each known word.
    for word in ['sun','bicycle','cat','tree','umbrella','sheep','zebra','car']+sorted(set(KNOWN)-{'sun','bicycle','cat','tree','umbrella','car'}):
        folder=RESULTS if word in MORE else PREVIOUS if word in EXTRA else HERE.parent/'challenge'
        rows=[json.loads(line) for line in (folder/'data'/(word+'.ndjson')).read_text().splitlines()[:30]]
        valid=[r for r in rows if 2500<=r['drawing'][-1][2][-1]<=14500]
        if not valid: valid=rows
        row=next((r for r in valid if r['key_id']=='6472783389261824'),valid[0])
        data['examples'].append(dict(word=word,strokes=row['drawing']))
    return data

if __name__=='__main__':
    html=(HERE/'page.html').read_text()
    html=html.replace('/*STYLE*/',(HERE/'style.css').read_text())
    html=html.replace('/*LEARNING*/',(HERE/'learn.js').read_text()).replace('/*LIBRARY*/',(HERE/'library.js').read_text())
    html=html.replace('/*INFERENCE*/',(HERE/'model.js').read_text()).replace('/*CONTROLS*/',(HERE/'app.js').read_text())
    html=html.replace('/*DATA*/',json.dumps(bundle(),separators=(',',':')))
    (HERE/'dist').mkdir(exist_ok=True)
    tmp=HERE/'dist/classic.tmp'
    tmp.write_text(html)
    tmp.replace(HERE/'dist/classic.html')
    print('Wrote standalone simulator',len(html),'characters')
