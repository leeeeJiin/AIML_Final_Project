"""Render a private 720p demo. Requires FFmpeg on PATH."""
from pathlib import Path
import subprocess as sp,csv,os,argparse,shutil
from PIL import Image,ImageDraw,ImageFont
import cv2,numpy as np
from functools import lru_cache
root=Path(__file__).resolve().parents[1]
classes={'Block':'손날 옆막기','Kick':'거듭 옆차기','Punch':'표적지르기'}
views={'Front':'정면','Back':'후면','Right':'화면 오른쪽','Left':'화면 왼쪽'}
navy='#101B2F'; light='#F3F7FD'; teal='#59E5C1'; muted='#B5C5E1'
@lru_cache(None)
def font(s,b):
    family='malgunbd.ttf' if b else 'malgun.ttf'
    candidates=[root/'fonts'/family, family,
                'NotoSansCJK-'+('Bold' if b else 'Regular')+'.ttc',
                'AppleSDGothicNeo.ttc']
    if shutil.which('fc-match'):
        found=sp.check_output(['fc-match','-f','%{file}','Noto Sans CJK KR:style='+('Bold' if b else 'Regular')],text=True)
        if 'CJK' in found:candidates.insert(0,found)
    for f in candidates:
        try:return ImageFont.truetype(str(f),s,index=int('NotoSansCJK' in str(f)))
        except OSError:pass
    raise RuntimeError('Install Noto Sans CJK KR or Malgun Gothic before rendering.')
def panel(row,i):
    im=Image.new('RGB',(1280,720),navy)
    d=ImageDraw.Draw(im)
    def txt(x,y,t,size,color=light,b=True):
        d.text((x,y),t,font=font(size,b),anchor='lm',fill=color)
    good=int(row['correct'])
    col=teal if good else '#FF967E'
    txt(30,43,'KORYO',33,teal)
    txt(187,45,'고려 품새  /  동작 분류',24)
    txt(785,45,'TEST',19,muted)
    txt(852,44,f'{i:02} / 24',23)
    d.rectangle((960,0,1279,719),fill='#192A43')
    txt(990,48,'MLP    /    CLIP '+row['clip'],19,muted)
    txt(990,123,'예측 동작',20,muted)
    txt(990,179,classes[row['prediction']],39,col)
    txt(990,232,row['prediction'].upper(),23,col)
    d.line((990,277,1248,277),fill='#49607D')
    txt(990,319,'실제 동작',20,muted)
    txt(990,366,classes[row['actual']],30)
    d.rounded_rectangle((1157,301,1247,339),radius=8,fill=col)
    txt(1171,319,'정답' if good else '오분류',19,navy)
    for j,(lab,kr) in enumerate(classes.items()):
        p=float(row[lab]); y=450+77*j
        c=col if lab==row['prediction'] else muted
        txt(990,y,lab,21,c);txt(1141,y,f'{p*100:5.1f}%',20,c)
        d.rounded_rectangle((990,y+24,1245,y+32),4,fill='#324762')
        if p>.005:d.rounded_rectangle((990,y+24,990+int(p*255),y+32),4,fill=c)
    txt(30,674,'시작 방향',19,muted)
    txt(130,674,views[row['view']],24)
    txt(709,674,'0.5×   /   SLOW MOTION',18,muted)
    for j in range(24):d.rectangle((30+j*38,706,62+j*38,710),fill=teal if j<i else '#344862')
    return cv2.cvtColor(np.array(im),cv2.COLOR_RGB2BGR)
lines=[(11,12),(11,23),(12,24),(23,24),(11,13),(13,15),(12,14),(14,16),(23,25),(25,27),(24,26),(26,28),(27,31),(28,32)]
def draw(view,xy):
    pts={i:(round(x*960),round(y*540)) for i,(x,y,v) in enumerate(xy) if v>=.5 and np.isfinite([x,y]).all()}
    for a,b in lines:
        if a in pts and b in pts:
            cv2.line(view,pts[a],pts[b],(35,36,30),4,cv2.LINE_AA)
            cv2.line(view,pts[a],pts[b],(190,235,75),2,cv2.LINE_AA)
    for j in [11,12,13,14,15,16,23,24,25,26,27,28,31,32]:
        if j in pts:cv2.circle(view,pts[j],4,(80,180,255),-1,cv2.LINE_AA)
def head_track(xy):
    # Use the face landmarks for display only. Interpolate through missed detections.
    valid=np.isfinite(xy[:,:11,:2]).all(axis=(1,2))
    if not valid.any():raise ValueError("Missing face track")
    pts=np.median(xy[valid,:11,:2],axis=1)*[960,540]
    return np.stack([np.interp(np.arange(len(xy)),np.flatnonzero(valid),v)
                     for v in pts.T],axis=1).round().astype(int)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--masked',action='store_true',help='Requires local T01.mp4 ... T24.mp4 clips')
    masked=parser.parse_args().masked
    out='Koryo_Demo_Masked.mp4' if masked else 'Koryo_Skeleton.mp4'
    if not (root/'results'/'predictions.csv').exists():raise SystemExit('Run python scripts/evaluate.py first')
    if masked and not all((root/'clips'/f'T{i:02d}.mp4').exists() for i in range(1,25)):
        raise SystemExit("Need all 24 private clips")
    font(19,False)
    font(19,True)

    (root/'local_only').mkdir(exist_ok=True)
    proc=sp.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1280x720','-r','30','-i','-','-an','-c:v','libx264','-threads','4','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'local_only'/out)],stdin=sp.PIPE)
    for i,r in enumerate(csv.DictReader(open(root/'results'/'predictions.csv',encoding='utf-8-sig')),1):
        im=panel(r,i);k=r['clip']
        cap=cv2.VideoCapture(str(root/'clips'/(k+'.mp4'))) if masked else None
        xy=np.load(root/'data'/'test_keypoints'/(k+'.npz'))['xy']
        track=head_track(xy)
        for j,coords in enumerate(xy):
            view=np.full((540,960,3),(52,37,23),dtype=np.uint8)
            if masked:
                ok,fr=cap.read()
                if not ok:raise IOError(k)
                view=cv2.resize(fr,(960,540),interpolation=cv2.INTER_AREA)
                x,y=map(int,track[j])
                radius=62 if i<13 else 80
                if i in (14,19):radius=100
                if not np.isfinite(coords[0,0]):radius+=35
                cv2.ellipse(view,(x,y-5),(radius,radius+6),0,0,360,(65,47,30),-1,cv2.LINE_AA)
            else:
                cv2.circle(view,tuple(map(int,track[j])),24,(180,165,135),2,cv2.LINE_AA)
            draw(view,coords)
            im[90:630,:960]=view
            for _ in range(2):proc.stdin.write(im.tobytes())
        for _ in range(12):proc.stdin.write(im.tobytes())
        if cap is not None:cap.release()
    proc.stdin.close()
    assert proc.wait()==0
if __name__=='__main__': main()
