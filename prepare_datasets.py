"""Validate benchmark inputs and export the document retrieval schema."""

import argparse
import bz2
import csv
import io
import json
import tarfile
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote


ROOT = Path(__file__).resolve().parent / "data"


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a" and (href := dict(attrs).get("href")):
            self.targets.add(title_key(unquote(href.split("#", 1)[0])))


def title_key(title):
    return " ".join(title.replace("_", " ").split()).casefold()


def hotpot_edges(archive, titles):
    lookup = defaultdict(list)
    for title in titles:
        lookup[title_key(title)].append(title)
    matched, pairs = set(), set()
    with tarfile.open(archive, "r|bz2") as tar:
        for entry in tar:
            if not entry.isfile() or not entry.name.endswith(".bz2"):
                continue
            with tar.extractfile(entry) as raw:
                stream = io.BytesIO(bz2.decompress(raw.read()))
                for line in stream:
                    row = json.loads(line)
                    candidates = lookup.get(title_key(row["title"]), [])
                    source = row["title"] if row["title"] in titles else (
                        candidates[0] if len(candidates) == 1 else None
                    )
                    if source is None:
                        continue
                    matched.add(source)
                    parser = Links()
                    parser.feed("".join(row["text_with_links"]))
                    for key in parser.targets:
                        targets = lookup.get(key, [])
                        if len(targets) == 1 and targets[0] != source:
                            pairs.add((source, targets[0]))
    return matched, pairs


def prepare_hotpot(archive):
    passages, questions, issues = {}, [], []
    for row in read_jsonl(ROOT / "benchmarks/hotpotqa/validation.jsonl"):
        context = dict(zip(row["context"]["title"], row["context"]["sentences"], strict=True))
        positions = {}
        for title, sentences in context.items():
            variants = passages.setdefault(title, {})
            positions[title] = variants.setdefault(tuple(sentences), len(variants))
        gold = defaultdict(list)
        facts = row["supporting_facts"]
        for title, index in zip(facts["title"], facts["sent_id"], strict=True):
            if title not in context:
                raise ValueError(f"Missing gold document: {row['id']}, {title}")
            if not 0 <= index < len(context[title]):
                issues.append({"id": row["id"], "document_id": title, "sentence_index": index})
                gold.setdefault(title, [])
            else:
                gold[title].append(index)
        questions.append({
            "id": row["id"], "question": row["question"], "answer": row["answer"],
            "type": row["type"], "candidate_document_ids": list(context),
            "evidence": [{"document_id": title, "paragraph_indices": [positions[title]], "sentence_indices": sorted(set(indices))}
                         for title, indices in sorted(gold.items())],
        })
    titles = set(passages)
    matched, pairs = hotpot_edges(archive, titles) if archive else (set(), set())
    documents = [
        {"id": title, "url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
         "paragraphs": [{"text": " ".join(sentence.strip() for sentence in variant), "sentences": list(variant)}
                        for variant in passages[title]]}
        for title in sorted(titles)
    ]
    return documents, questions, pairs, {
        "link_source": str(archive.name) if archive else None,
        "link_titles_matched": len(matched),
        "title_key_collisions": len(titles) - len({title_key(title) for title in titles}),
        "invalid_sentence_references": issues,
        "titles_with_multiple_passages": sum(len(variants) > 1 for variants in passages.values()),
    }


def prepare_strategy():
    base = ROOT / "benchmarks/ko_strategyqa"
    passages = defaultdict(list)
    for row in read_jsonl(base / "corpus.jsonl"):
        passages[row["title"]].append(row)
    documents, locations = [], {}
    for title, rows in sorted(passages.items()):
        paragraphs = []
        for row in sorted(rows, key=lambda item: item["_id"]):
            if row["_id"] in locations:
                raise ValueError(f"Duplicate passage ID: {row['_id']}")
            locations[row["_id"]] = (title, len(paragraphs))
            paragraphs.append({"id": row["_id"], "text": row["text"]})
        documents.append({"id": title, "paragraphs": paragraphs})
    queries = {row["_id"]: row["text"] for row in read_jsonl(base / "queries.jsonl")}
    gold = defaultdict(lambda: defaultdict(set))
    issues = []
    for split in ("dev", "train"):
        with (base / "qrels" / f"{split}.tsv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                query, passage = row["query-id"], row["corpus-id"]
                if query not in queries or passage not in locations:
                    issues.append({"split": split, "query_id": query, "passage_id": passage})
                elif split == "dev" and float(row["score"]) > 0:
                    title, index = locations[passage]
                    gold[query][title].add(index)
    questions = [
        {"id": query, "question": queries[query],
         "evidence": [{"document_id": title, "paragraph_indices": sorted(indices)}
                      for title, indices in sorted(evidence.items())]}
        for query, evidence in sorted(gold.items())
    ]
    return documents, questions, set(), {"link_source": None, "invalid_qrels": issues}


def prepare_tectonics():
    base = ROOT / "ko_tectonics"
    documents = list(read_jsonl(base / "documents.jsonl"))
    questions = list(read_jsonl(base / "eval_questions.jsonl"))
    pairs = {(row["source"], row["target"]) for row in read_jsonl(base / "edges.jsonl")}
    for row in questions:
        if not all(pair in pairs for pair in zip(row["path"], row["path"][1:])):
            raise ValueError(f"Broken path: {row['id']}")
    return documents, questions, pairs, {"link_source": "Korean Wikipedia article hyperlinks"}


def export(name, data):
    documents, questions, pairs, audit = data
    lengths = {doc["id"]: len(doc["paragraphs"]) for doc in documents}
    if len(lengths) != len(documents) or len({q["id"] for q in questions}) != len(questions):
        raise ValueError(f"{name}: duplicate document or question ID")
    if any(not p["text"].strip() for doc in documents for p in doc["paragraphs"]):
        raise ValueError(f"{name}: empty paragraph")
    if any(a not in lengths or b not in lengths or a == b for a, b in pairs):
        raise ValueError(f"{name}: invalid edge")
    for question in questions:
        for evidence in question["evidence"]:
            count = lengths[evidence["document_id"]]
            if any(not 0 <= index < count for index in evidence["paragraph_indices"]):
                raise ValueError(f"{name}: invalid evidence in {question['id']}")
    output = ROOT / "prepared" / name
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output / "documents.jsonl", documents)
    write_jsonl(output / "eval_questions.jsonl", questions)
    edge_file = output / "edges.jsonl"
    if audit["link_source"]:
        write_jsonl(edge_file, ({"source": a, "target": b} for a, b in sorted(pairs)))
    else:
        edge_file.unlink(missing_ok=True)
    audit.update(documents=len(documents), paragraphs=sum(lengths.values()), questions=len(questions),
                 edges=len(pairs) if audit["link_source"] else None)
    if name == "hotpotqa":
        audit["bridge_questions"] = sum(q["type"] == "bridge" for q in questions)
        audit["bridge_with_direct_gold_link"] = (
            sum(any((a["document_id"], b["document_id"]) in pairs
                    for a in q["evidence"] for b in q["evidence"])
                for q in questions if q["type"] == "bridge") if audit["link_source"] else None
        )
    (output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(name, json.dumps(audit, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hotpot-archive", type=Path)
    parser.add_argument("--hotpot-only", action="store_true")
    args = parser.parse_args()
    if not args.hotpot_only:
        export("ko_tectonics", prepare_tectonics())
        export("ko_strategyqa", prepare_strategy())
    export("hotpotqa", prepare_hotpot(args.hotpot_archive))


if __name__ == "__main__":
    main()
