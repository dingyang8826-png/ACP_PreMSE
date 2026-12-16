"""Build the labelled tables, grouped validation folds and optional benchmark."""
import argparse
import csv
import json
from pathlib import Path
from preprocessing import AA, process_file, validate_combined, require
from train import ROOT, grouped_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT/'data')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--benchmark', action='store_true')
    args = p.parse_args()
    excluded = []
    tables = {}
    for prefix, role in [('Train', 'development'), ('Test', 'benchmark')]:
        if prefix == 'Test' and not args.benchmark:
            continue
        rows = []
        for suffix, label in [('P', 1), ('N', 0)]:
            path = args.data / f'{prefix}_{suffix}.fasta'
            kept, rejected, raw = process_file(path, role, label, set(AA), 5, 50)
            require(kept, f'Empty class after filtering {path}')
            print(path.name, len(kept), 'of', len(raw), flush=True)
            rows.extend(kept)
            excluded.extend(rejected)
        validate_combined(rows, role)
        tables[role] = rows
    dev = tables['development']
    if args.benchmark:
        seen = {r['sequence'] for r in dev}
        require(not any(r['sequence'] in seen for r in tables['benchmark']),
                'Exact sequence overlap between training and benchmark')
    folds = grouped_split(dev, json.loads((ROOT/'config.json').read_text()))
    for row, fold in zip(dev, folds):
        row['validation_fold'] = int(fold)
    args.out.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (args.out/f'{name}.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (args.out/f'{name}.fasta').open('w', encoding='utf-8') as f:
            for row in rows:
                f.write('>' + row['sample_id'] + '\n' + row['sequence'] + '\n')
    with (args.out/'excluded.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['source_file', 'source_index', 'exclusion_reason'],
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(excluded)


if __name__ == '__main__':
    main()
