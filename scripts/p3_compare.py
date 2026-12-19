"""Train three models with identical source splits. Run from final_project."""
import csv, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parents[1]
D = ROOT/'data'/'dataset'
OUT = ROOT/'results'/'koryo_compare'
NAMES = ['Block','Kick','Punch']
MODELS = ['MLP','LSTM','LSTM_flip']
EPOCHS = 30

class ActionLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(99, 64, batch_first=True)
        self.fc = nn.Linear(64,3)

    def forward(self,x):
        _,(h,_) = self.lstm(x)
        return self.fc(h[-1])

def mirror(x):
    # MediaPipe Pose 33. Nose is unpaired; eye landmarks use 1:4 and 4:7.
    order = [0,4,5,6,1,2,3] + [j for i in range(7,33,2) for j in (i+1,i)]
    pts = x.reshape(-1,30,33,3)[:,:,order,:].clone()
    pts[...,0].neg_()
    return pts.reshape_as(x)

def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def fit(name,group,train,val,history,predictions):
    torch.manual_seed(42)
    aug_rng = torch.Generator().manual_seed(142)
    tr = DataLoader(TensorDataset(*train),batch_size=16,shuffle=True)
    va = DataLoader(TensorDataset(*val[:2]),batch_size=16)
    model = ActionMLP(num_classes=3) if name=='MLP' else ActionLSTM()
    opt = torch.optim.Adam(model.parameters(),lr=.001)
    lossfn = nn.CrossEntropyLoss()
    best = -1
    for ep in range(1,EPOCHS+1):
        model.train()
        total = correct = 0
        for x,y in tr:
            if name=='LSTM_flip':
                flip = torch.rand(len(x),generator=aug_rng)<.5
                if flip.any():
                    x[flip] = mirror(x[flip])
            opt.zero_grad()
            logits = model(x)
            loss = lossfn(logits,y)
            loss.backward()
            opt.step()
            total += loss.item()*len(y)
            correct += (logits.argmax(1)==y).sum().item()
        model.eval()
        with torch.no_grad():
            x,y = next(iter(va))  # one batch of six clips
            scores = model(x)
            pred = scores.argmax(1)
            acc = (pred==y).sum().item()/len(y)
            vl = lossfn(scores,y).item()
        history.append(dict(source=group,model=name,epoch=ep,train_loss=total/len(tr.dataset),
                            train_acc=correct/len(tr.dataset),val_loss=vl,val_acc=acc))
        if acc>best:
            best,best_ep = acc,ep
            best_pred = pred.tolist()
            if group=='S05':
                torch.save(model.state_dict(),OUT/(name+'_best.pth'))
    if group=='S05':
        torch.save(model.state_dict(),OUT/(name+'_last.pth'))
    for clip,t,p,b in zip(val[2],y.tolist(),pred.tolist(),best_pred):
        predictions.append(dict(source=group,model=name,clip=clip,actual=NAMES[t],
                                epoch30=NAMES[p],first_best=NAMES[b]))
    print(group,name,'best',best_ep,round(best,4),'last',round(acc,4))
    return dict(source=group,model=name,best_epoch=best_ep,best_acc=best,epoch30_acc=acc,epoch30_loss=vl)

