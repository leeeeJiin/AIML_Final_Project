from pathlib import Path
import csv,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]/'results'/'expansion'
fig,axes=plt.subplots(1,3,figsize=(13,5))
fig.subplots_adjust(left=.073,right=.984,top=.705,bottom=.22,wspace=.38)
fig.text(.04,.89,'Koryo    /    MLP classification by training set size',fontsize=20,weight='bold',color='#142845')
fig.text(.04,.804,'Same 30 validation clips in A and B.  C includes all 60 clips.  One source held out per fold.',fontsize=12,color='#355570')
labels=['Block','Kick','Punch']
for ax,(fn,title) in zip(axes,[('30/original','A    24 training clips'),('60/original','B    54 training clips'),('60/all','C    54 training clips')]):
    with open(root/(fn+'_MLP.csv'),encoding='utf-8-sig') as f:
        cm=np.array([[int(r[c]) for c in labels] for r in csv.DictReader(f)])
    ax.imshow(cm/cm.sum(axis=1,keepdims=True),cmap='Blues',vmin=0,vmax=1)
    for (i,j),n in np.ndenumerate(cm):
        ax.text(j,i,n,ha='center',va='center',fontsize=16,weight='bold',color='white' if i==j else ('#bd4218' if n else '#526980'))
    ax.set_xticks(range(3),labels)
    ax.set_yticks(range(3),labels)
    ax.set_title(title,fontsize=13,weight='bold',pad=12)
    ax.set_xlabel(f'{cm.trace()} / {cm.sum()} correct    ({cm.trace()/cm.sum():.1%})',fontsize=12,labelpad=9)
    ax.tick_params(length=0,pad=5)
    for s in ax.spines.values():s.set_visible(False)
fig.text(.04,.045,'Rows = actual action     /     Columns = prediction     /     Epoch 30     /     Seed 42     /     Cell labels show counts',fontsize=10,color='#426185')
fig.savefig(root/'Koryo_MLP.png',dpi=165)
