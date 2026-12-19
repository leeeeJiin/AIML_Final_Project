"""Evaluate pre-segmented personal test clips with a frozen MLP."""
from pathlib import Path
import csv, cv2, numpy as np, torch
from p3_train_mlp import ActionMLP
from p2_koryo import sequence
root=Path(__file__).resolve().parents[1]
names=['Block','Kick','Punch']
def scan(path,crop=False):
    import mediapipe as mp
    cap=cv2.VideoCapture(str(path))
    rows=[]; xy=[]; n=0
    with mp.solutions.pose.Pose(model_complexity=1,static_image_mode=False,smooth_landmarks=True,
            enable_segmentation=False,min_detection_confidence=.5,min_tracking_confidence=.5) as pose:
        while True:
            ok,f=cap.read()
            if not ok:break
            h,w=f.shape[:2]
            x,y,dx,dy=(3*w//16,h//4,5*w//8,5*h//8) if crop else (0,0,w,h)
            r=pose.process(cv2.cvtColor(f[y:y+dy,x:x+dx],cv2.COLOR_BGR2RGB))
            coords=np.full((33,3),np.nan,np.float32)
            if r.pose_world_landmarks and len(r.pose_world_landmarks.landmark)==33:
                rows.extend((n,j,p.x,-p.y,p.z,p.visibility) for j,p in enumerate(r.pose_world_landmarks.landmark))
                coords[:]=[[(x+p.x*dx)/w,(y+p.y*dy)/h,p.visibility] for p in r.pose_landmarks.landmark]
            xy.append(coords);n+=1
    cap.release()
    if not n: raise IOError(path)
    return np.asarray(rows,dtype=np.float32),np.asarray(xy)
def process(path,dest):
    a,b=scan(path)
    first=len(a)//33
    crop=False
    if first<.9*len(b):
        c,d=scan(path,True)
        if len(c)>len(a):a,b,crop=c,d,True
    if len(a)<66:raise ValueError(path)
    np.savez_compressed(dest,data=a,xy=b,total_frames=len(b),first=first,crop=crop)
def main():
    torch.set_num_threads(1)
    model=ActionMLP(num_classes=3)
    model.load_state_dict(torch.load(root/'checkpoints'/'mlp_all60.pth',map_location='cpu',weights_only=True))
    model.eval()
    stats=[]
    (root/'data'/'test_keypoints').mkdir(exist_ok=True)
    for row in csv.DictReader(open(root/'data'/'segments.csv',encoding='utf-8-sig')):
        key=row['clip']
        dest=root/'data'/'test_keypoints'/(key+'.npz')
        if not dest.exists():process(root/'clips'/(key+'.mp4'),dest)
        with np.load(dest) as z:
            n=int(z['total_frames']);det=len(z['data'])//33
            assert n==int(row['frames'])
            row.update(detected=det,crop=int(z['crop']))
        with torch.inference_mode():
            p=model(torch.from_numpy(sequence(dest))[None]).softmax(1)[0].numpy()
        pred=names[p.argmax()]
        row.update(prediction=pred,correct=int(pred==row['actual']))
        row.update({k:round(float(v),6) for k,v in zip(names,p)})
        print(key,row['actual'],pred,det,n,flush=True)
        stats.append(row)
    with open(root/'results'/'predictions.csv','w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=stats[0].keys());w.writeheader();w.writerows(stats)
    print('Correct',sum(r['correct'] for r in stats),'/',len(stats))
if __name__=='__main__': main()
