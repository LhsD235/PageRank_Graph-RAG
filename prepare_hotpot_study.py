"""Prepare the team's deterministic HotpotQA dev-distractor study sample."""

import argparse
import hashlib
import json
from pathlib import Path

from prepare_datasets import read_jsonl, write_jsonl


def question_order(row):
    return hashlib.sha256(f"42:{row['id']}".encode()).hexdigest(), row["id"]


def document_id(title, sentences):
    key = json.dumps([title, sentences], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="HotpotQA Distractor validation JSONL")
    parser.add_argument("--output", type=Path, default=Path("data/hotpotqa_study"))
    args = parser.parse_args()
    rows = list(read_jsonl(args.source))
    if len(rows) < 300 or len({row["id"] for row in rows}) != len(rows):
        parser.error("Expected at least 300 rows with unique question IDs")
    selected = sorted(rows, key=question_order)[:300]
    documents, queries, gold, issues = {}, [], [], []
    for row in selected:
        context = {}
        for title, sentences in zip(row["context"]["title"], row["context"]["sentences"], strict=True):
            if title in context or not sentences:
                raise ValueError(f"Invalid context: {row['id']} / {title}")
            key = document_id(title, sentences)
            context[title] = key
            documents[key] = {"id": key, "title": title, "sentences": sentences,
                              "text": " ".join(sentence.strip() for sentence in sentences)}
        facts = row["supporting_facts"]
        evidence = {}
        for title, index in zip(facts["title"], facts["sent_id"], strict=True):
            key = context[title]
            indices = evidence.setdefault(key, set())
            if 0 <= index < len(documents[key]["sentences"]):
                indices.add(index)
            else:
                issues.append({"question_id": row["id"], "title": title, "sentence_index": index})
        if not evidence:
            raise ValueError(f"No supporting documents: {row['id']}")
        queries.append({"id": row["id"], "question": row["question"], "type": row["type"]})
        gold.append({"id": row["id"], "answer": row["answer"],
                     "evidence": [{"document_id": key, "sentence_indices": sorted(indices)}
                                  for key, indices in sorted(evidence.items())]})

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "documents.jsonl", (documents[key] for key in sorted(documents)))
    for split, subset in (("handoff", slice(0, 20)), ("dev", slice(0, 60)), ("final", slice(60, None))):
        write_jsonl(out / f"{split}_queries.jsonl", queries[subset])
        write_jsonl(out / f"{split}_gold.jsonl", gold[subset])
    audit = {
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "documents": len(documents), "dev": 60, "final": 240, "handoff_subset_of_dev": 20,
        "invalid_sentence_references": issues,
    }
    (out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    main()
