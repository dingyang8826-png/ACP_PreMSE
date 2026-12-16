"""Train C3 from the two labeled training FASTAs on CPU."""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from model import AuxCNN, AuxDataset, evaluate, loader, set_determinism, train_model
from preprocessing import (AA, alignment_metrics, build_grouped_folds, c3,
                           connected_groups, global_hit, make_aligner, process_file,
                           require, validate_combined)

ROOT = Path(__file__).resolve().parents[1]


def training_rows(directory):
    rows = []
    for name, label in [('Train_P.fasta', 1), ('Train_N.fasta', 0)]:
        retained, _, raw = process_file(directory / name, 'development', label, set(AA), 5, 50)
        require(bool(retained), f'No retained sequences in {name}')
        rows.extend(retained)
        print(f'{name}: kept {len(retained)} of {len(raw)}', flush=True)
    validate_combined(rows, 'development')
    return rows


def extract(rows, config, local_model, offline):
    torch.set_num_threads(16)
    source = local_model or config['encoder']
    options = dict(local_files_only=bool(local_model) or offline)
    if not local_model:
        options['revision'] = config['revision']
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    encoder, info = AutoModel.from_pretrained(source, **options, dtype=torch.float32,
        use_safetensors=True, add_pooling_layer=False, output_loading_info=True)
    require(not any(info.get(k) for k in ('missing_keys', 'mismatched_keys', 'error_msgs')),
            'Incomplete ESM2 weights')
    require(encoder.config.hidden_size == 480 and encoder.config.num_hidden_layers == 12,
            'Expected the 35M ESM2 encoder')
    encoder.to('cpu').eval().requires_grad_(False)
    emb = np.zeros((len(rows), 50, 480), dtype=np.float32)
    mask = np.arange(50)[None, :] < np.array([r['length'] for r in rows])[:, None]
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = [r['sequence'] for r in rows[start:start + 32]]
            inputs = tokenizer(batch, padding=True, return_tensors='pt')
            require(inputs.attention_mask.sum(1).tolist() == [len(s) + 2 for s in batch],
                    'Expected one token per residue plus two special tokens')
            hidden = encoder(**inputs).last_hidden_state
            for i, seq in enumerate(batch):
                emb[start+i, :len(seq)] = hidden[i, 1:1+len(seq)].numpy()
    return SimpleNamespace(embeddings=emb, mask=mask,
                           labels=np.array([r['label'] for r in rows], dtype=np.float32))


def grouped_split(rows, config):
    cfg = config['similarity']
    aligner = make_aligner('global', cfg)
    edges = []
    for i, a in enumerate(rows):
        for b in rows[i+1:]:
            # Identity (matches / alignment columns) cannot exceed this length ratio.
            if min(a['length'], b['length']) / max(a['length'], b['length']) < cfg['global_identity_threshold']:
                continue
            if global_hit(alignment_metrics(a['sequence'], b['sequence'], aligner), cfg):
                edges.append({'a_id': a['sample_id'], 'b_id': b['sample_id']})
    groups = connected_groups(rows, edges, 'devgroup')
    folds, _ = build_grouped_folds(rows, groups, edges, config['split'])
    return folds


def fit(store, aux, train, valid, seed, config, destination):
    settings = config['training']
    set_determinism(seed, 4)
    model = AuxCNN(60, settings['dropout'])
    mean = aux[train].mean(axis=0, dtype=np.float64)
    scale = aux[train].std(axis=0, dtype=np.float64)
    scale[scale == 0] = 1
    data = AuxDataset(store, train, aux, mean, scale)
    labels = store.labels[train]
    batch = settings['batch_size']
    if valid is None:
        epochs = config['epochs_by_seed'][str(seed)]
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(labels)-int(labels.sum()))/int(labels.sum())))
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'],
                                      weight_decay=settings['weight_decay'])
        for epoch in range(epochs):
            model.train()
            # The original full-data protocol resets the shuffle generator each epoch.
            for emb, mask, aac, y, _ in loader(data, batch, True, seed):
                optimizer.zero_grad(set_to_none=True)
                loss_fn(model(emb, mask, aac), y).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip_norm'])
                optimizer.step()
    else:
        validation = loader(AuxDataset(store, valid, aux, mean, scale), batch, False, seed)
        epochs, _, _, _, loss_fn = train_model(model, loader(data, batch, True, seed),
                                               validation, labels, settings)
        _, indices, scores = evaluate(model, validation, loss_fn)
        with destination.with_suffix('.csv').open('x', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['training_row', 'label', 'probability'])
            writer.writerows(zip(indices, store.labels[indices].astype(int), scores))
    temporary = destination.with_suffix('.tmp')
    torch.save(dict(seed=seed, epochs=epochs, mean=torch.tensor(mean), scale=torch.tensor(scale),
                    model_state=model.state_dict(), config=config), temporary)
    temporary.replace(destination)
    print(f'{destination.name}: saved epoch {epochs}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data')
    parser.add_argument('--config', type=Path, default=ROOT/'config.json')
    parser.add_argument('--mode', choices=['full', 'cv'], default='full')
    parser.add_argument('--seed', type=int, help='Train one configured seed (default: all five)')
    parser.add_argument('--model-dir', type=Path, help='Local snapshot of the pinned ESM2 model')
    parser.add_argument('--offline', action='store_true', help='Only use locally cached weights')
    parser.add_argument('--out', type=Path, required=True, help='New directory for this run')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    seeds = [int(k) for k in cfg['epochs_by_seed']]
    if args.seed is not None:
        require(args.seed in seeds, 'Seed missing from epochs_by_seed')
        seeds = [args.seed]
    require(not args.out.exists(), 'Choose a new output directory')
    rows = training_rows(args.data)
    folds = grouped_split(rows, cfg) if args.mode == 'cv' else None
    store = extract(rows, cfg, args.model_dir, args.offline)
    aux = np.stack([c3(r['sequence']) for r in rows])
    args.out.mkdir(parents=True, exist_ok=False)
    if folds is not None:
        with (args.out/'folds.csv').open('x', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['training_row', 'sample_id', 'fold'])
            writer.writerows((i, r['sample_id'], folds[i]) for i, r in enumerate(rows))
    for seed in seeds:
        if folds is None:
            fit(store, aux, np.arange(len(rows)), None, seed, cfg, args.out/f'seed_{seed}.pt')
        else:
            for fold in np.unique(folds):
                fit(store, aux, np.flatnonzero(folds != fold), np.flatnonzero(folds == fold),
                    seed, cfg, args.out/f'fold_{fold}_seed_{seed}.pt')


if __name__ == '__main__':
    main()
