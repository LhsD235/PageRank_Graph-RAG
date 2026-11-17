"""Compare sparse vector retrieval and personalized PageRank on linked documents."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from graph_ppr import build_graph, personalized_pagerank


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def terms(text):
    normalized = " ".join(re.findall(r"[\w]+", text.casefold()))
    return Counter(
        normalized[start:start + size]
        for size in (2, 3)
        for start in range(len(normalized) - size + 1)
    )


def tfidf_matrix(rows, vocabulary, idf):
    indices, values, offsets = [], [], [0]
    for row in rows:
        weighted = [(vocabulary[t], (1 + np.log(count)) * idf[vocabulary[t]])
                    for t, count in row.items() if t in vocabulary]
        norm = np.linalg.norm([value for _, value in weighted])
        for index, value in weighted:
            indices.append(index)
            values.append(value / norm)
        offsets.append(len(indices))
    return csr_matrix((values, indices, offsets), shape=(len(rows), len(vocabulary)))


def build_index(documents):
    rows, owners = [], []
    for index, doc in enumerate(documents):
        for paragraph in doc["paragraphs"]:
            rows.append(terms(f'{doc["id"]} {paragraph["text"]}'))
            owners.append(index)
    frequency = Counter(term for row in rows for term in row)
    vocabulary = {term: index for index, term in enumerate(frequency)}
    idf = np.log((1 + len(rows)) / (1 + np.array(list(frequency.values())))) + 1
    return tfidf_matrix(rows, vocabulary, idf), np.array(owners), vocabulary, idf


def vector_scores(question, index, document_count):
    matrix, owners, vocabulary, idf = index
    query = tfidf_matrix([terms(question)], vocabulary, idf)
    paragraph_scores = (matrix @ query.T).toarray().ravel()
    scores = np.zeros(document_count)
    np.maximum.at(scores, owners, paragraph_scores)
    return scores




def evaluate(scores, document_ids, gold, k):
    ordered = np.argsort(-scores, kind="stable")
    ranked = [document_ids[i] for i in ordered if scores[i] > 0]
    top = ranked[:k]
    return {
        "top_documents": top,
        "gold_ranks": {title: ranked.index(title) + 1 if title in ranked else None
                       for title in sorted(gold)},
        "recall": len(gold.intersection(top)) / len(gold),
        "all_evidence": gold.issubset(top),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared/ko_tectonics"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 1 or args.seeds < 1:
        parser.error("--top-k and --seeds must be positive")

    documents = read_jsonl(args.data / "documents.jsonl")
    edges = read_jsonl(args.data / "edges.jsonl")
    questions = read_jsonl(args.data / "eval_questions.jsonl")
    titles = [doc["id"] for doc in documents]
    title_index = {title: index for index, title in enumerate(titles)}
    index = build_index(documents)
    graph = build_graph(title_index, edges)
    results = []
    for question in questions:
        base = vector_scores(question["question"], index, len(titles))
        reranked = personalized_pagerank(graph, base, args.seeds)
        gold = {item["document_id"] for item in question["evidence"]}
        results.append({
            "id": question["id"],
            "vector": evaluate(base, titles, gold, args.top_k),
            "ppr": evaluate(reranked, titles, gold, args.top_k),
        })
    summary = {
        method: {
            "mean_recall": sum(row[method]["recall"] for row in results) / len(results),
            "all_evidence_count": sum(row[method]["all_evidence"] for row in results),
        }
        for method in ("vector", "ppr")
    }
    print(json.dumps({"top_k": args.top_k, "seeds": args.seeds, "summary": summary,
                      "questions": results}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
