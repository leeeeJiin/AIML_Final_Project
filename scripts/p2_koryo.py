"""One 30-frame sequence per clip. Hold out an entire source across all classes."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LABELS = {"Block": 0, "Kick": 1, "Punch": 2}

def sequence(path):
    with np.load(path) as z:
        data = z["data"].reshape(-1,33,6)
        n = int(z["total_frames"])
    t = data[:,0,0]
    if (len(t)<2 or not np.all(np.diff(t)>0) or not np.isfinite(data).all()
        or not np.all(data[:,:,1] == np.arange(33)) or not np.all(data[:,:,0] == t[:,None])):
        raise ValueError(f"Invalid frames: {path}")
    # Interpolate along the original time axis. Missing endpoints use nearest detection.
    target = np.linspace(0,n-1,30)
    xyz = data[:,:,2:5].reshape(len(t),99)
    return np.stack([np.interp(target,t,c) for c in xyz.T],axis=1).astype(np.float32)

