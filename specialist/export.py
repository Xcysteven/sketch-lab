"""Compile the 331 trained rows into a browser payload indexed by the unchanged word bank."""
from evaluate import *
from torch.nn.utils.fusion import fuse_conv_bn_eval
import base64
if __name__=='__main__':
    net=trained(HERE/'shape331.pt')
    cfg=json.loads((HERE/'settings.json').read_text())
    arrays=[]
    for i in (0,4,8):
        layer=fuse_conv_bn_eval(net[i],net[i+1])
        arrays.extend([layer.weight,layer.bias])
    arrays.extend([net[-1].weight,net[-1].bias])
    payload=np.concatenate([v.detach().cpu().numpy().ravel() for v in arrays]).astype('<f4')
    rule={'model':'shape331','classes':len(WORDS),'indices':ids.tolist(),
          'weights':base64.b64encode(payload.tobytes()).decode(),
          'center':np.load(WORK/'center.npy').tolist(),'temperature':cfg['temperature']}
    # Only the old 250-word page uses the former checkpoint.
    (HERE/'browser.json').write_text(json.dumps(rule,separators=(',',':')))
    (HERE/'words.txt').write_text('\n'.join(WORDS)+'\n')
    print('Exported',len(WORDS),'classifier rows',flush=True)
