"""Score document rankings against a prepared HotpotQA gold split."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from prepare_datasets import read_jsonl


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
            hits = [len(gold[qid].intersection(rankings.get(qid, [])[:k])) for qid in selected]
            scores[k] = {
                "recall": fmean(hit / len(gold[qid]) for qid, hit in zip(selected, hits)),
                "precision": fmean(hit / k for hit in hits),
                "all_evidence_rate": fmean(hit == len(gold[qid]) for qid, hit in zip(selected, hits)),
            }
        result[category] = {"questions": len(selected),
                            "missing_rankings": sum(qid not in rankings for qid in selected),
                            "metrics_at_k": scores}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
