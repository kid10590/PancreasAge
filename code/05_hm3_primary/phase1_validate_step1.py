#!/usr/bin/env python
import argparse
import gzip
import hashlib
import os
import sys
import numpy as np


def read_loco(path):
    with gzip.open(path, "rt") as f:
        header = f.readline().rstrip("\n").split()
        rows = []
        for line in f:
            parts = line.rstrip("\n").split()
            if len(parts) < 2:
                continue
            rows.append((parts[0], np.asarray(parts[1:], dtype=float)))
    return header, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-list", required=True)
    ap.add_argument("--keep", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    n_keep = sum(1 for _ in open(args.keep))
    lines = [l.strip() for l in open(args.pred_list) if l.strip()]
    report = []
    ok = True
    report.append(f"pred.list lines: {len(lines)}")
    report.append(f"keep samples: {n_keep}")

    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            report.append(f"BAD PRED LINE: {line}")
            ok = False
            continue
        pheno, path = parts[0], parts[1]
        if not os.path.exists(path):
            report.append(f"MISSING LOCO: {path}")
            ok = False
            continue
        header, rows = read_loco(path)
        n_samples = len(header) - 1
        report.append(f"phenotype: {pheno}")
        report.append(f"loco file: {path}")
        report.append(f"loco rows: {len(rows)} (expected 23: autosomes 1-22 + 23)")
        report.append(f"loco samples: {n_samples} (header={len(header)})")
        if len(rows) != 23:
            ok = False
        if n_samples != n_keep:
            ok = False
        if len(rows) != 23:
            continue

        hashes = []
        for chrom, vals in rows:
            if len(vals) != n_samples:
                report.append(f"row {chrom}: BAD LENGTH {len(vals)}")
                ok = False
            h = hashlib.md5(vals.tobytes()).hexdigest()
            hashes.append(h)
            report.append(
                f"row {chrom}: mean={vals.mean():.6g} sd={vals.std():.6g} "
                f"min={vals.min():.6g} max={vals.max():.6g} nonzero={int(np.count_nonzero(vals))}"
            )

        row1 = rows[0][1]
        if np.allclose(row1, 0.0):
            report.append("FAIL: chromosome 1 LOCO row is all zero")
            ok = False
        if len(set(hashes)) != len(hashes):
            report.append(f"FAIL: duplicate LOCO rows; unique={len(set(hashes))}/{len(hashes)}")
            ok = False
        else:
            report.append(f"PASS: all {len(hashes)} LOCO rows are unique")

    report.append("RESULT: " + ("PASS" if ok else "FAIL"))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(report) + "\n")
    print("\n".join(report))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
