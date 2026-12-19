import csv,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader(open(root/'results'/'predictions.csv',encoding='utf-8-sig')))
assert len(rows)==24
labels=['Block','Kick','Punch']
views=['Front','Back','Right','Left']
matrix=np.zeros((3,3),int); counts=np.zeros((4,3),int)
for r in rows:
    a=labels.index(r['actual'])
    matrix[a,labels.index(r['prediction'])]+=1
    counts[views.index(r['view']),a]+=int(r['correct'])
assert counts.sum()==matrix.trace()
print(matrix,counts)
fig=plt.figure(figsize=(12,5.65))
dark='#102640'; gray='#44627b'
fig.text(.04,.90,'Koryo   /   Independent test',fontsize=21,weight='bold',color=dark)
fig.text(.04,.81,'One new performer     •     4 recordings     •     24 manually segmented clips     •     MLP',fontsize=12,color=gray)
fig.text(.82,.89,f'{matrix.trace()} / 24',fontsize=22,weight='bold',color='#00695b')
ax=fig.add_axes([.088,.21,.305,.47])
ax.imshow(matrix,vmin=0,vmax=8,cmap='Blues')
ax.set_xticks(range(3),labels);ax.set_yticks(range(3),labels)
ax.set_title('Confusion matrix',loc='left',pad=13,weight='bold',fontsize=14,color=dark)
for (i,j),v in np.ndenumerate(matrix):
    ax.text(j,i,v,ha='center',va='center',weight='bold',fontsize=16,color='white' if v>=5 else ('#B14326' if v else gray))
ax.tick_params(length=0,pad=8)
for s in ax.spines.values():s.set_visible(False)
ax=fig.add_axes([.563,.21,.36,.47])
ax.set_title('Correct by starting direction',loc='left',pad=13,weight='bold',fontsize=14,color=dark)
ax.set_xlim(0,6.8);ax.set_ylim(-.5,3.5);ax.invert_yaxis()
ax.barh(range(4),[6]*4,height=.55,color='#e3edf4')
ax.barh(range(4),counts.sum(1),height=.55,color=['#106a83','#106a83','#23887a','#23887a'])
for i,v in enumerate(counts.sum(1)):ax.text(6.13,i,f'{v}/6',va='center',color=dark,weight='bold',fontsize=13)
ax.set_yticks(range(4),['Front','Back','Screen right','Screen left'],fontsize=11)
ax.set_xticks([]);ax.tick_params(length=0,pad=8)
for s in ax.spines.values():s.set_visible(False)
fig.text(.04,.05,'Matrix rows = actual, columns = predicted.   Direction refers to the starting stance, not a fixed view throughout each action.',fontsize=10,color=gray)
fig.savefig(root/'results'/'Koryo_Test.png',dpi=180)
