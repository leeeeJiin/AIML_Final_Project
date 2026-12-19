"""Classify a new single-action clip without changing the evaluation set."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from evaluate import root, process, sequence, names, ActionMLP

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clip', type=Path, help='one short video or one saved pose NPZ')
    src = parser.parse_args().clip
    if not src.is_file():
        parser.error(f'No local file at {src}')
    model = ActionMLP(num_classes=3)
    model.load_state_dict(torch.load(root/'checkpoints'/'mlp_all60.pth',
                                     map_location='cpu', weights_only=True))
    model.eval()
    with TemporaryDirectory() as tmp, torch.inference_mode():
        data = src
        if src.suffix.lower() != '.npz':
            data = Path(tmp)/'pose.npz'
            process(src, data)
        scores = model(torch.from_numpy(sequence(data))[None]).softmax(1)[0]
        print('Prediction:', names[int(scores.argmax())])
        for label, score in zip(names, scores):
            print(f'{label:>6} {float(score):.2%}')

if __name__ == '__main__':
    main()
