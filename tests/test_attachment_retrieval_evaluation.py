import unittest
from importlib.util import find_spec
from unittest.mock import patch

from tests.evaluate_attachment_retrieval import run, score_ranking


class AttachmentRetrievalEvaluationTests(unittest.TestCase):
    def test_repeated_anchor_is_one_evidence_item(self):
        hits = [
            {"filename": "old.txt", "content": "旧规则", "chunk_index": 0},
            {"filename": "current.txt", "content": "现行规则", "chunk_index": 0},
            {"filename": "current.txt", "content": "现行规则", "chunk_index": 1},
            {"filename": "finance.txt", "content": "审批条件", "chunk_index": 0},
        ]
        case = {
            "evidence": [
                {"filename": "current.txt", "anchor": "现行规则"},
                {"filename": "finance.txt", "anchor": "审批条件"},
            ],
            "distractors": [{"filename": "old.txt", "anchor": "旧规则"}],
        }

        result = score_ranking(hits, case)
        self.assertEqual(result["recall"]["3"], 0.5)
        self.assertEqual(result["recall"]["5"], 1.0)
        self.assertEqual(result["reciprocal_rank"], 0.5)
        self.assertTrue(result["distractor_first"])

    def test_no_answer_case_has_no_recall_or_reciprocal_rank(self):
        hits = [{"filename": "similar.txt", "content": "相关主题", "chunk_index": 0}]
        result = score_ranking(hits, {"evidence": [], "distractors": []})
        self.assertEqual(len(result["ranking"]), 1)
        self.assertIsNone(result["recall"])
        self.assertIsNone(result["reciprocal_rank"])

    @unittest.skipUnless(find_spec("langchain_qdrant") and find_spec("langchain_huggingface"), "install the rag extra")
    def test_evaluation_builds_an_isolated_corpus(self):
        from langchain_core.embeddings import Embeddings

        class TestEmbeddings(Embeddings):
            def embed_query(self, text):
                return [1.0, *([0.0] * 1023)]

            def embed_documents(self, texts):
                return [self.embed_query(text) for text in texts]

        with patch("langchain_huggingface.HuggingFaceEmbeddings", return_value=TestEmbeddings()):
            report = run(None, None)

        self.assertEqual((report["documents"], report["chunks"], len(report["cases"])), (8, 17, 14))
        for result in report["summary"].values():
            self.assertEqual(result["answerable_cases"], 12)


if __name__ == "__main__":
    unittest.main()
