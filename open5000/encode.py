"""Build normalized CLIP text prototypes for the playable English word bank."""
from pathlib import Path
import sys,time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
BUNDLE=HERE.parent/'simulator/dist/open'
WORDS=(HERE/'words.txt').read_text().splitlines()
assert len(WORDS)==len(set(WORDS))==5000


def encode(folder):
    tokenizer=Tokenizer.from_file(str(folder/'tokenizer.json'))
    so=ort.SessionOptions()
    so.intra_op_num_threads=5
    so.inter_op_num_threads=1
    net=ort.InferenceSession(str(folder/'text_model.onnx'),so,providers=['CPUExecutionProvider'])
    result=np.zeros((len(WORDS),512),np.float32)
    for prefix in ('a simple black and white drawing of ','a doodle of '):
        start=time.monotonic()
        phrases=[prefix+('an ' if w[0] in 'aeiou' else 'a ')+w for w in WORDS]
        tokens=tokenizer.encode_batch(phrases)
        ids=sorted(range(len(tokens)),key=lambda i:len(tokens[i].ids))
        for i in range(0,len(ids),64):
            idx=ids[i:i+64]
            batch=np.full((len(idx),len(tokens[idx[-1]].ids)),49407,dtype=np.int64)
            for j,k in enumerate(idx):
                batch[j,:len(tokens[k].ids)]=tokens[k].ids
            y=net.run(None,{'input_ids':batch})[0]
            result[idx]+=y/np.linalg.norm(y,axis=1,keepdims=True)
            if i%1024==0:print(prefix,i,round(time.monotonic()-start,1),flush=True)
        z=result/np.linalg.norm(result,axis=1,keepdims=True)
        assert np.isfinite(z).all()
        np.asarray(z,dtype='<f4').tofile(BUNDLE/'labels.bin')
    print('Ready',z.shape,flush=True)


if __name__=='__main__':
    encode(Path(sys.argv[1]))
