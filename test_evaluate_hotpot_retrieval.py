import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from prepare_datasets import write_jsonl


class RetrievalEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dataset = Path(directory.name)
        self.queries = [{"id": qid, "type": "bridge"} for qid in ("q1", "q2")]
        self.gold = [
            {"id": query["id"], "evidence": [{"document_id": "d1"}]}
            for query in self.queries
        ]
        write_jsonl(self.dataset / "documents.jsonl", [{"id": "d1"}])
        write_jsonl(self.dataset / "rankings.jsonl", [{"id": "q1", "ranked_document_ids": ["d1"]}])

    def run_evaluator(self):
        write_jsonl(self.dataset / "dev_queries.jsonl", self.queries)
        write_jsonl(self.dataset / "dev_gold.jsonl", self.gold)
        script = Path(__file__).with_name("evaluate_hotpot_retrieval.py")
        return subprocess.run(
            [sys.executable, str(script), str(self.dataset), str(self.dataset / "rankings.jsonl")],
            capture_output=True, text=True,
        )

    def test_missing_gold_is_rejected(self):
        self.gold.pop()
        result = self.run_evaluator()
        self.assertEqual(result.returncode, 2)
        self.assertIn("Missing gold: ['q2']", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_missing_ranking_still_lowers_score(self):
        result = self.run_evaluator()
        self.assertEqual(result.returncode, 0, result.stderr)
        overall = json.loads(result.stdout)["all"]
        self.assertEqual(overall["questions"], 2)
        self.assertEqual(overall["missing_rankings"], 1)
        self.assertEqual(overall["metrics_at_k"]["1"]["recall"], 0.5)

    def test_duplicate_query_and_gold_ids_are_rejected(self):
        for rows in (self.queries, self.gold):
            with self.subTest(rows=rows):
                rows.append(rows[0])
                result = self.run_evaluator()
                rows.pop()
                self.assertEqual(result.returncode, 2)
                self.assertIn("duplicate ID q1", result.stderr)

    def test_invalid_gold_evidence_is_rejected(self):
        for evidence, message in (
            ([], "Empty gold evidence"),
            ([{"document_id": "unknown"}], "Unknown gold document IDs"),
        ):
            with self.subTest(evidence=evidence):
                self.gold[0]["evidence"] = evidence
                result = self.run_evaluator()
                self.assertEqual(result.returncode, 2)
                self.assertIn(message, result.stderr)


if __name__ == "__main__":
    unittest.main()
