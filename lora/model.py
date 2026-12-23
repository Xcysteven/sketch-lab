"""Rank-eight adapters inside the final two CLIP vision transformer blocks."""
from pathlib import Path
import sys,math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import onnx
from onnx import numpy_helper

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
WORK=ROOT.parents[1]/'work/lora'
sys.path.insert(0,str(ROOT/'transfer'))
import experiment as exp

class Adapter(nn.Module):
    def __init__(self,n,r=8,alpha=16):
        super().__init__()
        self.a=nn.Parameter(torch.empty(n,r).uniform_(-1/math.sqrt(n),1/math.sqrt(n)))
        self.b=nn.Parameter(torch.zeros(r,768))
        self.scale=alpha/r
    def forward(self,x):
        return ((x@self.a)@self.b)*self.scale

def weights():
    g=onnx.load(ROOT/'simulator/dist/open/vision.onnx').graph
    arrays={v.name:v for v in g.initializer}
    read=lambda name:torch.tensor(numpy_helper.to_array(arrays[name]).astype(np.float32))
    out={}
    for name in ['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.out_proj','mlp.fc1','mlp.fc2']:
        node=next(n for n in g.node if n.name=='/vision_model/encoder/layers.11/'+name.replace('.','/')+'/MatMul_quant')
        assert node.op_type=='MatMulInteger'
        key=name.split('.')[-1]
        out[key]=(read(node.input[1])-read(node.input[3]))*read(node.input[1].replace('_quantized','_scale'))
        out[key+'_bias']=read('vision_model.encoder.layers.11.'+name+'.bias')
    for i,tag in enumerate(['encoder.layers.11.layer_norm1','encoder.layers.11.layer_norm2','post_layernorm']):
        for side in ('weight','bias'):out[f'ln{i}_{side}']=read('vision_model.'+tag+'.'+side)
    out['projection']=torch.from_numpy(np.load(exp.WORK/'projection.npy'))
    return out

class Tail(nn.Module):
    def __init__(self,base):
        super().__init__()
        for k,v in base.items():self.register_buffer(k,v,persistent=False)
        self.penultimate_fc2=Adapter(3072)
        self.query=Adapter(768)
        self.value=Adapter(768)
    def norm(self,x,i):
        return F.layer_norm(x,(768,),getattr(self,f'ln{i}_weight'),getattr(self,f'ln{i}_bias'),1e-5)
    def hidden(self,features):
        # The existing residual includes the frozen fc2 contribution.
        x=features[:,:,3072:].float()+self.penultimate_fc2(features[:,:,:3072].float())
        a=self.norm(x,0)
        # CLIP reads only the final class token. Its query attends to all 50 keys/values.
        c=a[:,:1]
        q=c@self.q_proj+self.q_proj_bias+self.query(c)
        k=a@self.k_proj+self.k_proj_bias
        v=a@self.v_proj+self.v_proj_bias+self.value(a)
        heads=lambda t:t.view(len(a),-1,12,64).transpose(1,2)
        probs=((heads(q)@heads(k).transpose(-1,-2))*.125).softmax(-1)
        attended=(probs@heads(v)).reshape(len(a),768)
        h=x[:,0]+attended@self.out_proj+self.out_proj_bias
        mlp=self.norm(h,1)@self.fc1+self.fc1_bias
        h=h+(mlp*torch.sigmoid(1.702*mlp))@self.fc2+self.fc2_bias
        return self.norm(h,2)
    def forward(self,features):
        return self.hidden(features)@self.projection

def batch(array,idx):
    return torch.from_numpy(array[np.asarray(idx)])

if __name__=='__main__':
    import time
    torch.manual_seed(817)
    base=weights()
    m=Tail(base)
    features=torch.from_numpy(np.concatenate([np.load(WORK/f'{i:03}.npy')[:28] for i in range(4)]))
    ref=torch.tensor(np.concatenate([np.load(exp.WORK/f'hidden-{i:03}.npz')['x'] for i in range(4)]))@m.projection
    print('Trainable',sum(p.numel() for p in m.parameters()))
    print('Cosine',F.cosine_similarity(ref,m(features)).mean().item())
    for th in [4,6]:
        torch.set_num_threads(th)
        t=time.monotonic()
        for j in range(8):
            raw=m(features)
            loss=raw.square().mean()
            m.zero_grad();loss.backward()
        print(th,'threads, seconds per 4800',round((time.monotonic()-t)*4800/8/len(features),2),flush=True)
