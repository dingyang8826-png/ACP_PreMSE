import hashlib
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices
from sklearn.model_selection import StratifiedGroupKFold

AA = "ACDEFGHIKLMNPQRSTVWY"

def require(condition, message):
    if not condition:
        raise ValueError(message)


def sequence_sha256(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def read_fasta(path):
    records = []
    header = None
    sequence = []
    header_line = None
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, raw in enumerate(stream, start=1):
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append({"original_id": header, "sequence": "".join(sequence).upper(),
                                    "header_line": header_line})
                header = line[1:].strip()
                require(bool(header), f"Empty FASTA header at {path}:{line_number}")
                header_line = line_number
                sequence = []
            else:
                require(header is not None, f"Sequence before FASTA header at {path}:{line_number}")
                sequence.append("".join(line.split()))
    if header is not None:
        records.append({"original_id": header, "sequence": "".join(sequence).upper(),
                        "header_line": header_line})
    require(bool(records), f"No FASTA records in {path}")
    return records


def process_file(path, role, label, accepted, minimum, maximum):
    records = read_fasta(path)
    headers = [record["original_id"] for record in records]
    require(len(headers) == len(set(headers)), f"Duplicate FASTA header in {path}")
    output, excluded = [], []
    seen_sequences = {}
    file_tag = Path(path).stem.lower()
    role_prefix = "dev" if role == "development" else "bench"
    for source_index, record in enumerate(records, start=1):
        sequence = record["sequence"]
        invalid = "".join(sorted(set(sequence) - accepted))
        digest = sequence_sha256(sequence) if sequence else hashlib.sha256(b"").hexdigest()
        base = {"original_id": record["original_id"], "sequence": sequence, "label": int(label),
                "source_role": role, "source_file": f"data/{Path(path).name}",
                "source_index": source_index, "header_line": record["header_line"],
                "length": len(sequence), "sequence_sha256": digest}
        reasons = []
        if not sequence:
            reasons.append("empty_sequence")
        if invalid:
            reasons.append("noncanonical_residue:" + invalid)
        if len(sequence) < minimum:
            reasons.append("length_below_minimum")
        if len(sequence) > maximum:
            reasons.append("length_above_maximum")
        if sequence in seen_sequences:
            reasons.append("duplicate_sequence_within_file")
        else:
            seen_sequences[sequence] = source_index
        if reasons:
            excluded.append({**base, "exclusion_reason": ";".join(reasons)})
        else:
            sample_id = f"{role_prefix}_{digest[:20]}"
            output.append({"sample_id": sample_id, **base})
    return output, excluded, records


def validate_combined(rows, role):
    require(bool(rows), f"Empty {role} table")
    ids = [row["sample_id"] for row in rows]
    sequences = [row["sequence"] for row in rows]
    require(len(ids) == len(set(ids)), f"Sample ID collision in {role}")
    require(len(sequences) == len(set(sequences)), f"Duplicate retained sequence in {role}")
    require(all(row["source_role"] == role for row in rows), f"Role mismatch in {role}")
    require(all(5 <= int(row["length"]) <= 50 for row in rows), f"Length violation in {role}")
    require(all(int(row["label"]) in (0, 1) for row in rows), f"Label violation in {role}")

def make_aligner(mode, config):
    aligner = PairwiseAligner(mode=mode)
    aligner.substitution_matrix = substitution_matrices.load(config["matrix"])
    aligner.open_gap_score = float(config["open_gap_score"])
    aligner.extend_gap_score = float(config["extend_gap_score"])
    aligner.epsilon = float(config["epsilon"])
    return aligner


def alignment_metrics(sequence_a, sequence_b, aligner):
    canonical_a, canonical_b = sorted((sequence_a, sequence_b))
    alignments = aligner.align(canonical_a, canonical_b)
    try:
        alignment = alignments[0]
    except IndexError:
        return {"identity": 0.0, "coverage_a": 0.0, "coverage_b": 0.0, "matches": 0,
                "mismatches": 0, "gaps": 0, "alignment_score": 0.0}
    coordinates_a, coordinates_b = alignment.coordinates.tolist()
    matches = paired = gaps = 0
    for index in range(len(coordinates_a) - 1):
        delta_a = coordinates_a[index + 1] - coordinates_a[index]
        delta_b = coordinates_b[index + 1] - coordinates_b[index]
        if delta_a and delta_b:
            require(delta_a == delta_b, "Unexpected pairwise alignment block")
            paired += delta_a
            left = canonical_a[coordinates_a[index]:coordinates_a[index + 1]]
            right = canonical_b[coordinates_b[index]:coordinates_b[index + 1]]
            matches += sum(a == b for a, b in zip(left, right))
        else:
            gaps += delta_a + delta_b
    columns = paired + gaps
    return {"identity": matches / columns if columns else 0.0,
            "coverage_a": paired / len(sequence_a), "coverage_b": paired / len(sequence_b),
            "matches": matches, "mismatches": paired - matches, "gaps": gaps,
            "alignment_score": float(alignment.score)}


def global_hit(metrics, config):
    return metrics["identity"] >= config["global_identity_threshold"] and min(
        metrics["coverage_a"], metrics["coverage_b"]) >= config["global_coverage_threshold"]


def connected_groups(rows, edges, prefix):
    parent = {row["sample_id"]: row["sample_id"] for row in rows}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for edge in edges:
        left, right = find(edge["a_id"]), find(edge["b_id"])
        if left != right:
            parent[max(left, right)] = min(left, right)
    members = defaultdict(list)
    for sample_id in parent:
        members[find(sample_id)].append(sample_id)
    result = {}
    for ids in members.values():
        digest = hashlib.sha256("\n".join(sorted(ids)).encode("ascii")).hexdigest()[:20]
        result.update({sample_id: f"{prefix}_{digest}" for sample_id in ids})
    return result


def build_grouped_folds(rows, groups, edges, config):
    labels = np.asarray([row["label"] for row in rows], dtype=np.int64)
    group_ids = np.asarray([groups[row["sample_id"]] for row in rows], dtype=object)
    attempts = []
    for folds in dict.fromkeys((config["n_splits"], config["fallback_n_splits"])):
        splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True,
                                        random_state=config["random_state"])
        assignments = np.zeros(len(rows), dtype=np.int64)
        summaries = []
        for fold, (train_indices, validation_indices) in enumerate(
                splitter.split(np.zeros(len(rows)), labels, group_ids), start=1):
            assignments[validation_indices] = fold
            train_labels, validation_labels = labels[train_indices], labels[validation_indices]
            summaries.append({"fold": fold, "train_count": len(train_indices),
                              "train_positive": int(train_labels.sum()),
                              "train_negative": int(len(train_labels) - train_labels.sum()),
                              "validation_count": len(validation_indices),
                              "validation_positive": int(validation_labels.sum()),
                              "validation_negative": int(len(validation_labels) - validation_labels.sum()),
                              "train_groups": len(set(group_ids[train_indices])),
                              "validation_groups": len(set(group_ids[validation_indices]))})
        passed = bool((assignments > 0).all()) and all(
            min(row["validation_positive"], row["validation_negative"]) >=
            config["minimum_class_per_validation_fold"] for row in summaries)
        attempts.append({"n_splits": folds, "passed": passed, "folds": summaries})
        if passed:
            lookup = {row["sample_id"]: int(assignments[index]) for index, row in enumerate(rows)}
            require(not any(lookup[edge["a_id"]] != lookup[edge["b_id"]] for edge in edges),
                    "Global similarity edge crosses folds")
            return assignments, {"n_splits": folds, "random_state": config["random_state"],
                                 "folds": summaries, "attempts": attempts,
                                 "cross_fold_global_edges": 0, "benchmark_included": False}
    raise ValueError(f"No grouped split passed: {attempts}")

def c3(sequence):
    values = []
    for segment in np.array_split(np.asarray(list(sequence)), 3):
        counts = Counter(segment.tolist())
        values.extend(counts[aa] / len(segment) for aa in AA)
    return np.asarray(values, dtype=np.float32)
