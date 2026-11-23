"""Score document rankings against a prepared HotpotQA gold split."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from prepare_datasets import read_jsonl


def score_ranking(ranked_document_ids, gold_doc_ids, k):
    """Score a prefix; absent/failed rankings are supplied as an empty list."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError('k must be a positive integer')
    gold = set(gold_doc_ids)
    if not gold:
        raise ValueError('gold evidence must not be empty')
    top = list(dict.fromkeys(ranked_document_ids))[:k]
    hits = len(gold.intersection(top))
    return dict(recall=hits / len(gold), precision=hits / k,
                all_evidence_rate=float(hits == len(gold)))


def read_by_id(path):
    rows = {}
    for row in read_jsonl(path):
        row_id = row["id"]
        if row_id in rows:
            raise ValueError(f"{path.name}: duplicate ID {row_id}")
        rows[row_id] = row
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("rankings", type=Path, help='JSONL rows with id and ranked_document_ids')
    parser.add_argument("--split", choices=("handoff", "dev", "final"), default="dev")
    args = parser.parse_args()
    try:
        documents = read_by_id(args.dataset / "documents.jsonl")
        queries = read_by_id(args.dataset / f"{args.split}_queries.jsonl")
        gold_rows = read_by_id(args.dataset / f"{args.split}_gold.jsonl")
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    if not queries:
        parser.error("The question split is empty")
    if queries.keys() != gold_rows.keys():
        missing = sorted(queries.keys() - gold_rows.keys())
        extra = sorted(gold_rows.keys() - queries.keys())
        parser.error(f"Question and gold IDs differ. Missing gold: {missing}. Extra gold: {extra}")

    types = {qid: row["type"] for qid, row in queries.items()}
    gold = {}
    for qid, row in gold_rows.items():
        if not row.get("evidence"):
            parser.error(f"Empty gold evidence: {qid}")
        gold[qid] = {item["document_id"] for item in row["evidence"]}
        unknown = gold[qid] - documents.keys()
        if unknown:
            parser.error(f"Unknown gold document IDs for {qid}: {sorted(unknown)}")
    rankings = {}
    for row in read_jsonl(args.rankings):
        qid, ids = row["id"], row["ranked_document_ids"]
        if qid not in gold or qid in rankings or not isinstance(ids, list):
            parser.error(f"Unexpected or duplicate ranking: {qid}")
        if len(ids) != len(set(ids)) or any(doc not in documents for doc in ids):
            parser.error(f"Unknown or duplicate document ID: {qid}")
        rankings[qid] = ids

    result = {}
    for category in ("all", *sorted(set(types.values()))):
        selected = [qid for qid in queries if category == "all" or types[qid] == category]
        scores = {}
        for k in (1, 2, 5, 10):
            per_query = [score_ranking(rankings.get(qid, []), gold[qid], k) for qid in selected]
            scores[k] = {name: fmean(row[name] for row in per_query)
                         for name in ('recall', 'precision', 'all_evidence_rate')}
        result[category] = {"questions": len(selected),
                            "missing_rankings": sum(qid not in rankings for qid in selected),
                            "metrics_at_k": scores}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
