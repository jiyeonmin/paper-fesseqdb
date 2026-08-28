#!/usr/bin/env python3

import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

TRAINING_COLUMNS = [
    'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q',
    'R', 'S', 'T', 'V', 'W', 'Y', 'min_dist', 'avg_dist', 'Length'
]


def read_sequences(path):
    ids, seqs, name, chunks = [], [], None, []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if name is not None:
                    ids.append(name)
                    seqs.append(''.join(chunks))
                name, chunks = line[1:], []
            elif name is None:
                ids.append(f"Sequence_{len(ids) + 1}")
                seqs.append(line)
            else:
                chunks.append(line)
    if name is not None:
        ids.append(name)
        seqs.append(''.join(chunks))
    return ids, seqs


def bad_characters(seq):
    return sorted({c for c in seq if not 'A' <= c.upper() <= 'Z'})


def warn_if_wrapped(ids, seqs):
    if len(seqs) < 2 or not all(i.startswith('Sequence_') for i in ids):
        return
    widths = {len(s) for s in seqs[:-1]}
    if len(widths) == 1 and len(seqs[-1]) <= widths.pop():
        print(f"Warning: all {len(seqs)} lines are the same width - this looks "
              f"like ONE sequence wrapped across lines,\n"
              f"         not {len(seqs)} sequences. Add a '>' header line, or "
              f"join the lines into one.", file=sys.stderr)


def extract_features(seq):
    seq = seq.strip().upper()
    if not seq:
        return None

    features = {aa: seq.count(aa) for aa in "ACDEFGHIKLMNPQRSTVWY"}

    cys_idx = [i for i, aa in enumerate(seq) if aa == 'C']
    dists = []
    for i in range(len(cys_idx)):
        for j in range(i + 1, len(cys_idx)):
            dists.append(cys_idx[j] - cys_idx[i])

    features['min_dist'] = np.min(dists) if dists else 0.0
    features['avg_dist'] = np.mean(dists) if dists else 0.0
    features['Length'] = len(seq)

    return features


def main():
    p = argparse.ArgumentParser(
        description='Predict FeS clusters for protein sequences in a FASTA file.'
    )
    p.add_argument('input', help='FASTA file')
    p.add_argument('-o', '--out', help='write CSV here instead of the screen')
    args = p.parse_args()

    ids, seqs = read_sequences(args.input)
    warn_if_wrapped(ids, seqs)

    records = []
    for name, seq in zip(ids, seqs):
        bad = bad_characters(seq)
        if bad:
            records.append((name, seq, None, bad))
        elif extract_features(seq) is not None:
            records.append((name, seq, extract_features(seq), []))
    if not records:
        sys.exit(f"No sequences found in {args.input}")

    prediction = ["Invalid " + ' '.join(repr(c) for c in r[3][:3])
                  for r in records]
    probability = [''] * len(records)

    scored = [n for n, r in enumerate(records) if r[2] is not None]
    n_pos = 0
    if scored:
        model = joblib.load(os.path.join(HERE, 'rf_model.pkl'))
        scaler = joblib.load(os.path.join(HERE, 'robust_scaler.pkl'))
        feats = pd.DataFrame([records[n][2] for n in scored])[TRAINING_COLUMNS]
        X = scaler.transform(feats)
        prob = model.predict_proba(X)[:, 1]
        pred = model.predict(X)
        n_pos = int((pred == 1).sum())
        for k, n in enumerate(scored):
            prediction[n] = 'Positive' if pred[k] == 1 else 'Negative'
            probability[n] = f"{prob[k]:.4f}"

    out = pd.DataFrame({
        'Header': [r[0] for r in records],
        'Length': [len(r[1]) for r in records],
        'Prediction': prediction,
        'Probability': probability,
    })

    n_bad = len(records) - len(scored)
    note = f", {n_bad} invalid" if n_bad else ""
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"{n_pos} positive / {len(scored)} sequences{note} -> {args.out}")
    else:
        print(out.to_string(index=False))
        if n_bad:
            print(f"{n_bad} line(s) were not sequences: every line must be a "
                  f"'>' header or letters only.", file=sys.stderr)


if __name__ == '__main__':
    main()
