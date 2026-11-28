"""Compare the handoff ONNX search with the frozen HotpotQA study encoder."""

import argparse
import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np

from minilm_retrieval import MODEL_ID, MODEL_REVISION, MiniLMEncoder
from prepare_datasets import read_jsonl


FIXTURES = {
    "short": "Which city is the capital of Iceland?",
    "two_windows": "plate " * 254 + "An earthquake occurred off the coast.",
    "three_windows": "ocean " * 508 + "The last sentence mentions the Nazca Plate.",
}
MAX_VECTOR_L2 = 1e-4
MAX_SCORE_DELTA = 1e-5


def study_encoder(root):
    sys.path.insert(0, str(root.resolve()))
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoTokenizer
    from study_backend import StudyBackend

    lock = json.loads((root / "study-models.json").read_text(encoding="utf-8"))
    if lock["embedding_model"] != MODEL_ID:
        raise ValueError("The study must use the same MiniLM model family")
    revision = lock["embedding_revision"]
    model_path = Path(snapshot_download(
        MODEL_ID, revision=revision,
        allow_patterns=["config.json", "model.safetensors", "tokenizer.json",
                        "tokenizer_config.json", "special_tokens_map.json", "vocab.txt"],
    ))
    # Prepare only the model dependencies of encode_texts. The full constructor
    # would also build a spaCy graph and write study caches.
    encoder = StudyBackend.__new__(StudyBackend)
    encoder.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    encoder.model = AutoModel.from_pretrained(
        model_path, local_files_only=True, use_safetensors=True,
    ).to("cpu").eval()
    encoder.torch = torch
    torch.set_num_threads(2)
    return encoder, revision


def compare(left, right, questions, document_ids):
    left_docs, left_queries, left_probes = left
    right_docs, right_queries, right_probes = right
    left_scores = np.stack([left_docs @ query for query in left_queries])
    right_scores = np.stack([right_docs @ query for query in right_queries])
    left_top = np.argsort(-left_scores, axis=1, kind="stable")[:, :10]
    right_top = np.argsort(-right_scores, axis=1, kind="stable")[:, :10]
    changed = {
        question["id"]: {
            "reference_top10": [document_ids[index] for index in a],
            "compared_top10": [document_ids[index] for index in b],
        }
        for question, a, b in zip(questions, left_top, right_top, strict=True)
        if not np.array_equal(a, b)
    }
    document_max = float(np.max(np.linalg.norm(left_docs - right_docs, axis=1)))
    query_max = float(np.max(np.linalg.norm(left_queries - right_queries, axis=1)))
    fixture_errors = np.linalg.norm(left_probes - right_probes, axis=1)
    score_max = float(np.max(np.abs(left_scores - right_scores)))
    return {
        "fixtures_vector_l2": dict(zip(FIXTURES, fixture_errors.tolist(), strict=True)),
        "max_document_vector_l2": document_max,
        "max_query_vector_l2": query_max,
        "max_absolute_score_delta": score_max,
        "within_numeric_tolerance": max(document_max, query_max, float(fixture_errors.max())) <= MAX_VECTOR_L2
        and score_max <= MAX_SCORE_DELTA,
        "exact_top_k_order_matches": {
            str(k): int(np.all(left_top[:, :k] == right_top[:, :k], axis=1).sum()) for k in (1, 2, 5, 10)
        },
        "changed_top10": changed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_root", type=Path, help="Checkout of the frozen main study")
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = sorted(read_jsonl(args.dataset / "documents.jsonl"), key=lambda row: row["id"])
    questions = list(read_jsonl(args.dataset / "handoff_queries.jsonl"))
    document_ids = [row["id"] for row in rows]
    document_texts = [row["text"] for row in rows]
    query_texts = [row["question"] for row in questions]
    probes = list(FIXTURES.values())

    reference, revision = study_encoder(args.study_root)
    original_onnx = MiniLMEncoder()
    matched_onnx = MiniLMEncoder(revision)
    fixture_counts = [len(reference.tokenizer(text, add_special_tokens=False)["input_ids"]) for text in probes]
    if not (0 < fixture_counts[0] <= 254 < fixture_counts[1] <= 508 < fixture_counts[2]):
        raise ValueError("The fixtures must exercise one, two and at least three windows")

    embeddings = []
    for name, encode in (("Study PyTorch", reference.encode_texts),
                         ("Handoff ONNX", original_onnx.encode),
                         ("Study-revision ONNX", matched_onnx.encode)):
        print(f"Encoding {len(rows)} documents with {name}", flush=True)
        embeddings.append((encode(document_texts), encode(query_texts), encode(probes)))
    study, handoff, matched = embeddings
    result = {
        "model": MODEL_ID,
        "study_revision": revision,
        "handoff_revision": MODEL_REVISION,
        "artifact_sha256": {
            name: {kind: sha256(getattr(encoder, f"{kind}_path")) for kind in ("model", "tokenizer")}
            for name, encoder in (("handoff_onnx", original_onnx), ("study_revision_onnx", matched_onnx))
        },
        "study_source_sha256": {name: sha256(args.study_root / name)
                                for name in ("study_backend.py", "study-models.json")},
        "input_sha256": {name: sha256(args.dataset / name)
                         for name in ("documents.jsonl", "handoff_queries.jsonl")},
        "versions": {name: importlib.metadata.version(name)
                     for name in ("numpy", "torch", "transformers", "onnxruntime", "tokenizers", "huggingface-hub")},
        "documents": len(rows),
        "questions": len(questions),
        "fixture_content_tokens": dict(zip(FIXTURES, fixture_counts, strict=True)),
        "tolerances": {"vector_l2": MAX_VECTOR_L2, "absolute_score_delta": MAX_SCORE_DELTA},
        "study_vs_handoff": compare(study, handoff, questions, document_ids),
        "same_revision_pytorch_vs_onnx": compare(study, matched, questions, document_ids),
        "onnx_revision_comparison": compare(matched, handoff, questions, document_ids),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


if __name__ == "__main__":
    main()
