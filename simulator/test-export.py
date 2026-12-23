"""Numerical back-to-back check of Python/JS across old and recently acquired words."""
import json,subprocess,sys
from pathlib import Path
import numpy as np
import torch
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from train250 import load_model
from words250 import WORDS,OUT
from train50 import pixels
torch.set_num_threads(2)
data=json.loads((root/'simulator/dist/classic.html').read_text().split('const DATA=')[1].split(';\n')[0])
assert tuple(data['words'])==WORDS
net=load_model()
x=torch.from_numpy(np.load(OUT/'anchors.npz')['images'][:,0].copy())
with torch.inference_mode():
 z=net(pixels(x))
actual=json.loads(subprocess.check_output(['node','-e',"""
const fs=require('node:fs'),vm=require('node:vm');
const DATA=JSON.parse(fs.readFileSync('simulator/dist/classic.html','utf8').split('const DATA=')[1].split(';\\n')[0]);
const ctx={atob,DATA};vm.createContext(ctx);
for(const s of ['learn','model'])vm.runInContext(fs.readFileSync('simulator/'+s+'.js','utf8'),ctx);
const samples=JSON.parse(fs.readFileSync(0,'utf8'));
const out={};
for(const k of ['length','visual']){
 const net=ctx.loadModel(DATA.rules[k]);
 out[k]=samples.map(x=>net(Float32Array.from(x,a=>a/255)));
}
console.log(JSON.stringify(out));
"""],cwd=root,input=json.dumps(x.flatten(1).tolist()).encode()))
for k,p in actual.items():
 expected=(z/data['rules'][k]['temperature']).softmax(1).numpy()
 err=np.max(np.abs(expected-np.array(p)))
 print(k,'worst score difference:',err)
 assert err<.0001 and np.array_equal(expected.argmax(1),np.argmax(p,axis=1))
