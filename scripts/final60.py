"""Fit one deployment model after choosing MLP by source-level validation."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from p3_train_mlp import ActionMLP
root=Path(__file__).resolve().parents[1]/'results'/'expansion'
torch.set_num_threads(1)
torch.manual_seed(42)
with np.load(root/'all60.npz') as f:
    ds=TensorDataset(torch.from_numpy(f['X']).float(),torch.from_numpy(f['y']).long())
assert len(ds)==60
loader=DataLoader(ds,batch_size=16,shuffle=True)
model=ActionMLP(num_classes=3)
opt=torch.optim.Adam(model.parameters(),lr=0.001)
loss=torch.nn.CrossEntropyLoss()
for epoch in range(30):
    for x,y in loader:
        opt.zero_grad()
        loss(model(x),y).backward()
        opt.step()
(root.parents[1]/'checkpoints').mkdir(exist_ok=True)
torch.save(model.state_dict(),root.parents[1]/'checkpoints'/'mlp_all60.pth')
check=ActionMLP(num_classes=3)
check.load_state_dict(torch.load(root.parents[1]/'checkpoints'/'mlp_all60.pth',map_location='cpu',weights_only=True))
assert torch.equal(check(x), model(x))
print('Saved mlp_all60.pth for independent testing. Classes: Block, Kick, Punch')
