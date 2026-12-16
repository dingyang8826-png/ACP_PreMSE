"""Check the provided historical benchmark, not arbitrary inputs."""
import csv
import json
import sys
from pathlib import Path
from sklearn.metrics import confusion_matrix, matthews_corrcoef


def read(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('Usage: python Code/check.py prepared/benchmark.csv runs/benchmark.csv')
    truth, scores = map(read, sys.argv[1:])
    if len(truth) != 449 or [r['sample_id'] for r in truth] != [r['id'] for r in scores]:
        sys.exit('Expected 449 matched records in benchmark order')
    labels = [int(r['label']) for r in truth]
    pred = [int(r['prediction']) for r in scores]
    counts = confusion_matrix(labels, pred, labels=[0, 1]).tolist()
    print(json.dumps(dict(confusion_matrix=counts, mcc=matthews_corrcoef(labels, pred))))
    if counts != [[323, 5], [23, 98]]:
        sys.exit('Unexpected classification counts')
