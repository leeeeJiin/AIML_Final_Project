"""Rebuild 30/60-clip arrays, compare on matched folds, and evaluate all 10 sources."""
from pathlib import Path
import csv
import numpy as np
import torch
from p2_koryo import sequence
import p3_compare as exp

ROOT = Path(__file__).resolve().parents[1]
def read(name):
    with (ROOT/"data"/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def main():
    torch.set_num_threads(1)
    old=read("original.csv")
    rows=sorted(old,key=lambda r:r["source_group"]=="S05")+read("new.csv")
    assert len(rows)==60 and len({r['path'] for r in rows})==60
    groups=np.array([r['source_group'] for r in rows])
    clips=np.array([Path(r['path']).stem for r in rows])
    labels=np.array([exp.NAMES.index(r['label']) for r in rows])
    assert len(set(clips))==60 and len(set(r['source_file'] for r in rows))==10
    for i in range(1,11):
        g=f'S{i:02}'
        assert np.bincount(labels[groups==g]).tolist()==[2,2,2]
        assert len({r['source_file'] for r in rows if r['source_group']==g})==1
    x=torch.tensor(np.stack([sequence(ROOT/'data'/'raw_keypoints'/r['label']/(c+'.npz')) for r,c in zip(rows,clips)]))
    y=torch.tensor(labels,dtype=torch.long)
    assert x.shape==(60,30,99) and torch.isfinite(x).all()
    parent=ROOT/'results'/'expansion'
    parent.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(parent/'all60.npz',X=x.numpy(),y=labels,clips=clips,groups=groups)
    print('PyTorch',torch.__version__)
    # S01..05 have identical validation clips in both runs. S06..10 are separate new folds.
    for size in (30,60):
        exp.OUT=parent/str(size)
        exp.OUT.mkdir(exist_ok=True)
        history,preds,summary=[],[],[]
        for group in sorted(set(groups[:size])):
            va=np.flatnonzero(groups[:size]==group)
            tr=np.flatnonzero(groups[:size]!=group)
            assert len(va)==6 and not set(groups[va])&set(groups[tr])
            for name in exp.MODELS:
                summary.append(exp.fit(name,group,(x[tr],y[tr]),(x[va],y[va],clips[va]),history,preds))
        exp.write('history.csv',history)
        exp.write('predictions.csv',preds)
        exp.write('summary.csv',summary)
        scores=[]
        for subset in (['original'] if size==30 else ['original','new','all']):
            for name in exp.MODELS:
                cm=np.zeros((3,3),int)
                for r in preds:
                    old=r['source']<='S05'
                    if r['model']==name and (subset=='all' or old==(subset=='original')):
                        cm[exp.NAMES.index(r['actual']),exp.NAMES.index(r['epoch30'])]+=1
                scores.append(dict(train=size-6,validation=subset,model=name,correct=cm.trace(),total=cm.sum(),
                                   accuracy=cm.trace()/cm.sum(),block_as_punch=cm[0,2],punch_as_block=cm[2,0]))
                print(size,subset,name,cm.tolist(),cm.trace())
                exp.write(f'{subset}_{name}.csv',[dict(actual=c,**dict(zip(exp.NAMES,row))) for c,row in zip(exp.NAMES,cm)])
        exp.write('scores.csv',scores)
if __name__=='__main__':
    main()
