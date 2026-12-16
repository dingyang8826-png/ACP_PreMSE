"""Score a FASTA file with the five ACP-PreMSE classifiers on CPU."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from model import AuxCNN
from preprocessing import AA, c3, read_fasta, require
from train import ROOT, extract


@torch.inference_mode()
def predict(rows, args):
    cfg = json.loads((ROOT/'config.json').read_text())
    features = extract(rows, cfg, args.model_dir, args.offline)
    aux = np.stack([c3(r['sequence']) for r in rows])
    torch.set_num_threads(4)
    outputs = []
    for seed in cfg['epochs_by_seed']:
        ck = torch.load(args.weights/f'seed_{seed}.pt', weights_only=True, map_location='cpu')
        require(str(ck['seed']) == seed, 'Checkpoint seed mismatch')
        model = AuxCNN(60, cfg['training']['dropout'])
        model.load_state_dict(ck['model_state'])
        model.eval()
        x = ((aux - ck['mean'].numpy()) / ck['scale'].numpy()).astype(np.float32)
        batches = []
        for i in range(0, len(rows), 32):
            batch = slice(i, i+32)
            logits = model(torch.from_numpy(features.embeddings[batch]),
                           torch.from_numpy(features.mask[batch]), torch.from_numpy(x[batch]))
            batches.append(logits.sigmoid().numpy())
        outputs.append(np.concatenate(batches))
    scores = np.mean(outputs, axis=0, dtype=np.float64)
    require(np.isfinite(scores).all(), 'Non-finite probability')
    return scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--weights', type=Path, default=ROOT/'weights')
    p.add_argument('--model-dir', type=Path)
    p.add_argument('--offline', action='store_true')
    args = p.parse_args()
    require(not args.out.exists(), 'Choose a new output file')
    rows = read_fasta(args.input)
    for r in rows:
        sequence = r['sequence']
        require(5 <= len(sequence) <= 50 and set(sequence) <= set(AA),
                f"Expected 5-50 canonical residues at header line {r['header_line']}")
        r['length'] = len(sequence)
        r['label'] = 0  # placeholder for shared extraction, never used by predict
    scores = predict(rows, args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['id', 'probability', 'prediction'])
        for row, score in zip(rows, scores):
            writer.writerow([row['original_id'], float(score), int(score >= 0.5)])


if __name__ == '__main__':
    main()
