"""Score document rankings against a prepared HotpotQA gold split."""

import argparse
import json
from pathlib import Path
from statistics import fmean

from prepare_datasets import read_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("rankings", type=Path, help='JSONL rows with id and ranked_document_ids')
    parser.add_argument("--split", choices=("handoff", "dev", "final"), default="dev")
    args = parser.parse_args()
    documents = {row["id"] for row in read_jsonl(args.dataset / "documents.jsonl")}
    types = {row["id"]: row["type"] for row in read_jsonl(args.dataset / f"{args.split}_queries.jsonl")}
    gold = {row["id"]: {e["document_id"] for e in row["evidence"]}
            for row in read_jsonl(args.dataset / f"{args.split}_gold.jsonl")}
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
        selected = [qid for qid in gold if category == "all" or types[qid] == category]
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
