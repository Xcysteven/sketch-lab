"""Sanity check on 14 categories whose exact answers are absent from the bank."""
from experiment import *
def run():
    weight=torch.from_numpy(np.load(WORK/'projection.npy'))
    records=[]
    for i in range(331,345):
        d=np.load(WORK/f'hidden-{i:03}.npz')
        word=str(d['word'])
        assert word not in BANK
        model=np.load(HERE/f'fold-{(i-331)%5}.npz')
        x=torch.from_numpy(d['x'][~d['partial']])
        row=dict(word=word,n=len(x))
        for name,w,c in [('frozen',weight,model['original_center']),('tuned',torch.from_numpy(model['projection']),model['center'])]:
            p=output(w,torch.from_numpy(c),x).softmax(1)
            top=p.topk(2,dim=1).values
            sub=(top[:,0]>=.12)&(top[:,0]>=2*top[:,1])
            row[name]=int(sub.sum())
        records.append(row)
    sums={k:sum(r[k] for r in records) for k in ['n','frozen','tuned']}
    print(sums)
    save('outside.json',dict(submissions=sums,categories=records))
if __name__=='__main__':run()
