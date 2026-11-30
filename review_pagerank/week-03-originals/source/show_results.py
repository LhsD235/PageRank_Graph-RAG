"""Reprint an existing norm summary without rerunning the experiment."""
import argparse
import csv
from pathlib import Path
from pagerank_study import print_norm_summary

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, help='Run directory or norm_summary.csv')
    args = parser.parse_args()
    path = args.path / 'norm_summary.csv' if args.path.is_dir() else args.path
    with path.open(encoding='utf-8-sig', newline='') as handle:
        print_norm_summary(list(csv.DictReader(handle)))
