"""CPU MiniLM retrieval for the HotpotQA study and integration backend."""

import argparse
import json
from pathlib import Path

import numpy as np

from prepare_datasets import read_jsonl, write_jsonl


MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "9a53d751e60e6dd34f2443711d44d5b09389f89a"
WINDOW_SIZE = 254
BATCH_SIZE = 16


class MiniLMEncoder:
    def __init__(self, revision=MODEL_REVISION):
        from huggingface_hub import hf_hub_download
        from onnxruntime import InferenceSession, SessionOptions
        from tokenizers import Tokenizer

        def download(filename):
            return hf_hub_download(MODEL_ID, filename, revision=revision)

        self.tokenizer_path = Path(download("tokenizer.json"))
        self.model_path = Path(download("onnx/model.onnx"))
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.cls_id, self.sep_id, self.pad_id = (
            self.tokenizer.token_to_id(token) for token in ("[CLS]", "[SEP]", "[PAD]")
        )
        options = SessionOptions()
        options.intra_op_num_threads = 4
        self.session = InferenceSession(
            str(self.model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts):
        tokens = self.tokenizer.encode_batch(texts, add_special_tokens=False)
        chunks = [
            (index, encoding.ids[start : start + WINDOW_SIZE])
            for index, encoding in enumerate(tokens)
            for start in range(0, max(1, len(encoding.ids)), WINDOW_SIZE)
        ]
        embeddings = np.zeros((len(texts), 384), dtype=np.float32)
        for offset in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[offset : offset + BATCH_SIZE]
            width = max(len(ids) for _, ids in batch) + 2
            input_ids = np.full((len(batch), width), self.pad_id, dtype=np.int64)
            mask = np.zeros_like(input_ids)
            for row, (_, ids) in enumerate(batch):
                sequence = [self.cls_id, *ids, self.sep_id]
                input_ids[row, : len(sequence)] = sequence
                mask[row, : len(sequence)] = 1
            (hidden,) = self.session.run(["last_hidden_state"], {
                "input_ids": input_ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(input_ids),
            })
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            for (index, ids), vector in zip(batch, pooled, strict=True):
                embeddings[index] += max(1, len(ids)) * vector
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / norms


class MiniLMSearch:
    def __init__(self, documents):
        ordered = sorted(documents, key=lambda row: row["doc_id"])
        self.document_ids = [row["doc_id"] for row in ordered]
        if not self.document_ids or len(set(self.document_ids)) != len(self.document_ids):
            raise ValueError("Expected a nonempty corpus with unique document IDs")
        self.encoder = MiniLMEncoder()
        self.embeddings = self.encoder.encode([row["text"] for row in ordered])

    def vector_search(self, question, candidate_count):
        if candidate_count < 1:
            raise ValueError("candidate_count must be positive")
        query = self.encoder.encode([question])[0]
        scores = self.embeddings @ query
        indices = np.argsort(-scores, kind="stable")[:candidate_count]
        return [{"doc_id": self.document_ids[index], "score": float(scores[index])}
                for index in indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", choices=("handoff", "dev", "final"), default="handoff")
    args = parser.parse_args()
    documents = [{"doc_id": row["id"], "text": row["text"]}
                 for row in read_jsonl(args.dataset / "documents.jsonl")]
    search = MiniLMSearch(documents)

    def rankings():
        for row in read_jsonl(args.dataset / f"{args.split}_queries.jsonl"):
            results = search.vector_search(row["question"], 10)
            yield {
                "id": row["id"],
                "ranked_document_ids": [result["doc_id"] for result in results],
                "scores": [result["score"] for result in results],
            }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, rankings())


if __name__ == "__main__":
    main()
