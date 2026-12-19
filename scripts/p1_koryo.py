"""Run from final_project with python scripts/p1_koryo.py. Offline after setup."""
from pathlib import Path
import csv
import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "output" / "pose_review"
POSE = mp.solutions.pose
DRAW = mp.solutions.drawing_utils

def extract(row, path, crop=False, retry_ok=True):
    name, label = path.stem, row["label"]
    dest = DATA / "raw_keypoints" / label
    dest.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or not fps > 0:
        cap.release()
        raise IOError(path)
    writer = cv2.VideoWriter(str(OUT / (name + ".mp4")),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (960,540))
    points, missing = [], []
    n = 0
    try:
        if not writer.isOpened():
            raise IOError("Could not create MP4 preview")
        # A fresh tracker prevents information from carrying over between clips.
        with POSE.Pose(static_image_mode=False, model_complexity=1,
                       smooth_landmarks=True, enable_segmentation=False,
                       min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if crop:
                    # Central 62.5% of width and height, just below the image center.
                    h,w = frame.shape[:2]
                    frame = frame[h//4:h//4+5*h//8, 3*w//16:3*w//16+5*w//8]
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                view = cv2.resize(frame, (960,540))
                world = result.pose_world_landmarks
                valid = world is not None and len(world.landmark) == 33
                if valid:
                    # Preserve the course loader schema and its upward Y axis.
                    points.extend((n,j,p.x,-p.y,p.z,p.visibility)
                                  for j,p in enumerate(world.landmark))
                    DRAW.draw_landmarks(view, result.pose_landmarks, POSE.POSE_CONNECTIONS,
                                        DRAW.DrawingSpec((50,170,255),2,3),
                                        DRAW.DrawingSpec((210,255,30),2,2))
                else:
                    missing.append(n)
                msg = f"{name}   frame {n+1}" + ("" if valid else "   NO POSE")
                cv2.rectangle(view,(0,0),(430,32),(30,25,20),-1)
                cv2.putText(view,msg,(10,23),cv2.FONT_HERSHEY_SIMPLEX,0.56,
                            (255,255,255) if valid else (50,80,255),1,cv2.LINE_AA)
                writer.write(view)
                n += 1
    finally:
        cap.release()
        writer.release()
    if n == int(row["frames"]) and len(missing) > 0.10*n and not crop and retry_ok:
        retry = extract(row,path,True)
        if retry["detected"] > n-len(missing):
            retry["first_pass"] = n-len(missing)
            return retry
        # Restore the full-view preview when the retry missed more frames.
        return extract(row,path,retry_ok=False)
    if crop and not points:
        return {"detected":0}
    if n != int(row["frames"]) or not points:
        raise ValueError(f"{name}: decoded {n}/{row['frames']}, detected {len(points)//33}")
    values = np.asarray(points, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite values in {name}")
    np.savez_compressed(dest / (name + ".npz"), data=values, total_frames=n,
                        fps=fps, missing_frames=np.array(missing,dtype=int))
    return dict(clip=name,label=label,source_group=row["source_group"],frames=n,
                first_pass=n-len(missing),center_crop=int(crop),detected=n-len(missing),missing=len(missing),
                detection_pct=round(100*(n-len(missing))/n,2),
                mean_visibility=round(float(values[:,5].mean()),4),
                missing_indices=" ".join(map(str,missing)))

def main():
    with (DATA / "manifest60.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    jobs = []
    for row in rows:
        label = row["label"]
        path = DATA / "raw_videos" / label / Path(row["path"]).name
        if label not in ("Block","Kick","Punch") or not path.is_file():
            raise FileNotFoundError(path)
        jobs.append((row,path))
    if len(jobs)!=60 or len({p.stem for _,p in jobs})!=60:
        raise ValueError("Expected 60 distinct clips in manifest60.csv")
    OUT.mkdir(parents=True, exist_ok=True)
    stats = []
    for i,(row,path) in enumerate(jobs,1):
        r = extract(row,path)
        stats.append(r)
        print(f"[{i:02}/60] {path.stem}: {r['detected']}/{r['frames']}",flush=True)
    with (OUT / "pose_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w = csv.DictWriter(f,fieldnames=stats[0].keys())
        w.writeheader()
        w.writerows(stats)
    print("Detected:",sum(r["detected"] for r in stats),"/",sum(r["frames"] for r in stats))
    print("Review:",OUT)

if __name__ == "__main__":
    main()
