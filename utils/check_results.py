"""Run after training and evaluation with python utils/check_results.py."""
from pathlib import Path
import csv
from collections import Counter
root = Path(__file__).resolve().parents[1]
def read(name):
    with (root/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))
manifest = read('data/manifest60.csv')
assert len(manifest)==60 and len(set(r['source_file'] for r in manifest))==10
assert Counter(r['label'] for r in manifest)=={'Kick':20,'Punch':20,'Block':20}
assert len({r['url'] for r in read('data/sources.csv')})==10
for n, expected in [(30,[24,19,19]), (60,[59,55,56])]:
    rows=read(f'results/expansion/{n}/predictions.csv')
    for model, correct in zip(['MLP','LSTM','LSTM_flip'],expected):
        subset=[r for r in rows if r['model']==model]
        assert len(set(r['clip'] for r in subset))==len(subset)==n
        assert sum(r['actual']==r['epoch30'] for r in subset)==correct
test=read('results/predictions.csv')
assert len(test)==24 and sum(int(r['correct']) for r in test)==16
assert not {r['source_file'] for r in manifest} & {r['original'] for r in test}
print('Reference results verified.')
