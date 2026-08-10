import unittest
import sys
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, MagicMock

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from hierarchical_rag import HierarchyBuilder, MultiQueryGenerator, _QUERY_EXPANSION_CACHE

class TestMultiQueryGenerator(unittest.TestCase):
    def setUp(self):
        self.config = {
            "MULTI_QUERY_COUNT": 3,
            "MULTI_QUERY_MAX_CHARS": 100,
            "MULTI_QUERY_TEMPERATURE": 0.2,
            "GEMINI_GENERATION_MODEL": "test-model"
        }
        _QUERY_EXPANSION_CACHE.clear()

    def test_q0_preservation(self):
        def fake_gen(prompt):
            return [{"text": "Variant 1", "focus": "paraphrase"}]
        
        gen = MultiQueryGenerator(self.config, query_generator_fn=fake_gen)
        res = gen.generate("Câu hỏi gốc?")
        self.assertEqual(res["queries"][0]["query_id"], "Q0")
        self.assertEqual(res["queries"][0]["text"], "Câu hỏi gốc?")
        self.assertEqual(res["queries"][0]["origin"], "original")

    def test_strict_schema_validation(self):
        def fake_gen(prompt):
            return [{"invalid": "yes"}]
            
        gen = MultiQueryGenerator(self.config, query_generator_fn=fake_gen)
        res = gen.generate("Câu hỏi gốc?")
        self.assertEqual(len(res["queries"]), 1)
        self.assertEqual(res["queries"][0]["query_id"], "Q0")

    def test_nfc_trim_max_length(self):
        def fake_gen(prompt):
            return [
                {"text": "   Variant   with   spaces  ", "focus": "paraphrase"},
                {"text": "A" * 150, "focus": "paraphrase"} # Oversized
            ]
        gen = MultiQueryGenerator(self.config, query_generator_fn=fake_gen)
        res = gen.generate("Câu hỏi gốc?")
        self.assertEqual(len(res["queries"]), 2)
        self.assertEqual(res["queries"][1]["text"], "Variant with spaces")

    def test_duplicate_removal(self):
        def fake_gen(prompt):
            return [
                {"text": "Duplicate variant", "focus": "paraphrase"},
                {"text": "Duplicate variant", "focus": "paraphrase"}
            ]
        gen = MultiQueryGenerator(self.config, query_generator_fn=fake_gen)
        res = gen.generate("Câu hỏi gốc?")
        self.assertEqual(len(res["queries"]), 2) # Q0 + 1 valid variant
        self.assertEqual(res["dropped_duplicate_count"], 1)

    def test_legal_reference_check(self):
        def fake_gen(prompt):
            return [
                {"text": "Đây là câu hỏi không có Điều", "focus": "paraphrase"},
                {"text": "Câu hỏi về Điều 10", "focus": "paraphrase"}
            ]
        gen = MultiQueryGenerator(self.config, query_generator_fn=fake_gen)
        res = gen.generate("Tại Điều 10 quy định gì?")
        self.assertEqual(len(res["queries"]), 3)

    def test_no_hallucinated_article(self):
        def fake_gen(prompt):
            return [
                {"text": "Câu hỏi về Điều 10", "focus": "paraphrase"}
            ]
        gen = MultiQueryGenerator(self.config, query_generator_fn=fake_gen)
        res = gen.generate("Quy định là gì?") # No article in original
        self.assertEqual(len(res["queries"]), 1) # Variant dropped

    def test_deterministic_ids(self):
        def fake_gen(prompt):
            return [
                {"text": "Var 1", "focus": "paraphrase"},
                {"text": "Var 2", "focus": "paraphrase"}
            ]
        gen = MultiQueryGenerator(self.config, query_generator_fn=fake_gen)
        res = gen.generate("Câu hỏi gốc?")
        self.assertEqual([q["query_id"] for q in res["queries"]], ["Q0", "Q1", "Q2"])

    def test_single_generator_call(self):
        mock_fn = MagicMock(return_value=[])
        gen = MultiQueryGenerator(self.config, query_generator_fn=mock_fn)
        gen.generate("Câu hỏi gốc?")
        mock_fn.assert_called_once()

    def test_cache_hit_no_recall(self):
        mock_fn = MagicMock(return_value=[{"text": "Var 1", "focus": "p"}])
        gen = MultiQueryGenerator(self.config, query_generator_fn=mock_fn)
        res1 = gen.generate("Câu hỏi gốc?")
        res2 = gen.generate("Câu hỏi gốc?")
        mock_fn.assert_called_once()
        self.assertTrue(res2.get("cache_hit"))
        self.assertEqual(res1["queries"], res2["queries"])

    def test_api_error_explicit_status(self):
        def fake_gen(prompt):
            raise ValueError("API Offline")
            
        gen = MultiQueryGenerator(self.config, query_generator_fn=fake_gen)
        res = gen.generate("Câu hỏi gốc?")
        self.assertEqual(res["status"], "query_generation_unavailable")
        self.assertEqual(res["error"], "API Offline")

    def test_no_network_call_in_tests(self):
        gen = MultiQueryGenerator(self.config) # Missing API key or invalid
        res = gen.generate("Câu hỏi gốc?")
        self.assertEqual(res["status"], "query_generation_unavailable")
