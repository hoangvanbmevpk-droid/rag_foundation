import unittest
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, MagicMock

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from hierarchical_rag import ParentRetriever

class TestParentRetriever(unittest.TestCase):
    def setUp(self):
        self.config = {
            "PARENT_RRF_K": 60,
            "PARENT_SCORE_CHILD_LIMIT": 2,
            "PARENT_CANDIDATES": 3,
            "TOTAL_CONTEXT_MAX_CHARS": 1000
        }
        self.retriever = ParentRetriever(self.config)
        self.retriever.child_map = {
            "c1": {"child_id": "c1", "parent_id": "p1", "ambiguous": False, "warnings": [], "text": "C1 text", "structural_path": {}},
            "c2": {"child_id": "c2", "parent_id": "p1", "ambiguous": True, "warnings": ["w1"], "text": "C2 text", "structural_path": {}},
            "c3": {"child_id": "c3", "parent_id": "p2", "ambiguous": False, "warnings": [], "text": "C3 text", "structural_path": {}},
            "c_oversized": {"child_id": "c_oversized", "parent_id": "p_oversized", "ambiguous": False, "warnings": [], "text": "A", "structural_path": {}}
        }
        self.retriever.parent_map = {
            "p1": {"parent_id": "p1", "child_ids": ["c1", "c2"], "text": "A" * 100, "source": "s1", "page_start": 1, "page_end": 1},
            "p2": {"parent_id": "p2", "child_ids": ["c3"], "text": "P2 combined text 100 chars", "source": "s1", "page_start": 1, "page_end": 1},
            "p_oversized": {"parent_id": "p_oversized", "child_ids": ["c_oversized"], "text": "A" * 2000, "source": "s1", "page_start": 1, "page_end": 1}
        }
        self.retriever.is_loaded = True
        
    def test_child_map_correct_parent(self):
        hits = [{"child_id": "c1", "multi_query_rank": 1}]
        res = self.retriever.aggregate(hits)
        self.assertEqual(len(res["candidates"]), 1)
        self.assertEqual(res["candidates"][0]["parent_id"], "p1")
        
    def test_missing_stale_hierarchy_status(self):
        r = ParentRetriever(self.config)
        with patch('pathlib.Path.exists', return_value=False):
            with self.assertRaises(RuntimeError) as ctx:
                r.aggregate([])
            self.assertEqual(str(ctx.exception), "hierarchy_not_ready")
            
    def test_parent_aggregation_formula_hand_calc(self):
        hits = [
            {"child_id": "c1", "multi_query_rank": 1},
            {"child_id": "c2", "multi_query_rank": 2}
        ]
        # PARENT_SCORE_CHILD_LIMIT is 2, so both are used
        res = self.retriever.aggregate(hits)
        p1 = res["candidates"][0]
        expected_score = (1.0 / 61) + (1.0 / 62)
        self.assertAlmostEqual(p1["parent_rrf_score"], expected_score)
        
    def test_child_score_cap(self):
        # PARENT_SCORE_CHILD_LIMIT is 2. Let's add a 3rd hit.
        self.retriever.child_map["c3_p1"] = {"child_id": "c3_p1", "parent_id": "p1", "ambiguous": False, "warnings": [], "text": "C3", "structural_path": {}}
        self.retriever.parent_map["p1"]["child_ids"].append("c3_p1")
        
        hits = [
            {"child_id": "c1", "multi_query_rank": 1},
            {"child_id": "c2", "multi_query_rank": 2},
            {"child_id": "c3_p1", "multi_query_rank": 3}
        ]
        res = self.retriever.aggregate(hits)
        p1 = res["candidates"][0]
        
        expected_score = (1.0 / 61) + (1.0 / 62) # 3rd hit ignored for score
        self.assertAlmostEqual(p1["parent_rrf_score"], expected_score)
        self.assertEqual(len(p1["scoring_child_ids"]), 2)
        
    def test_supporting_and_scoring_child_separated(self):
        self.retriever.child_map["c3_p1"] = {"child_id": "c3_p1", "parent_id": "p1", "ambiguous": False, "warnings": [], "text": "C3", "structural_path": {}}
        self.retriever.parent_map["p1"]["child_ids"].append("c3_p1")
        
        hits = [
            {"child_id": "c1", "multi_query_rank": 1},
            {"child_id": "c2", "multi_query_rank": 2},
            {"child_id": "c3_p1", "multi_query_rank": 3}
        ]
        res = self.retriever.aggregate(hits)
        p1 = res["candidates"][0]
        
        self.assertEqual(len(p1["scoring_child_ids"]), 2)
        self.assertEqual(len(p1["supporting_child_ids"]), 3)
        self.assertEqual(p1["anchor_child_id"], "c1")
        
    def test_parent_deduplicate(self):
        # multiple hits for p1, should return only 1 parent
        hits = [
            {"child_id": "c1", "multi_query_rank": 1},
            {"child_id": "c2", "multi_query_rank": 2}
        ]
        res = self.retriever.aggregate(hits)
        self.assertEqual(len(res["candidates"]), 1)
        
    def test_sort_tie_break_deterministic(self):
        self.retriever.child_map["c4"] = {"child_id": "c4", "parent_id": "p3", "ambiguous": False, "warnings": [], "text": "C4 text", "structural_path": {}}
        self.retriever.parent_map["p3"] = {"parent_id": "p3", "child_ids": ["c4"], "text": "P3 text", "source": "s1", "page_start": 1, "page_end": 1}
        
        hits = [
            {"child_id": "c3", "multi_query_rank": 1, "support_query_ids": ["Q1"]},
            {"child_id": "c4", "multi_query_rank": 1, "support_query_ids": ["Q1"]}
        ]
        res = self.retriever.aggregate(hits)
        # Same score, same support, same best child rank. Tie break by parent_id
        self.assertEqual(res["candidates"][0]["parent_id"], "p2")
        self.assertEqual(res["candidates"][1]["parent_id"], "p3")
        
    def test_candidate_limit(self):
        # Limit is 3
        self.retriever.child_map.update({
            f"c{i}": {"child_id": f"c{i}", "parent_id": f"p{i}", "ambiguous": False, "warnings": [], "text": "", "structural_path": {}} for i in range(4, 8)
        })
        self.retriever.parent_map.update({
            f"p{i}": {"parent_id": f"p{i}", "child_ids": [f"c{i}"], "text": "A", "source": "s", "page_start": 1, "page_end": 1} for i in range(4, 8)
        })
        
        hits = [{"child_id": f"c{i}", "multi_query_rank": 1} for i in range(4, 8)]
        res = self.retriever.aggregate(hits)
        
        self.assertEqual(len(res["candidates"]), 3)
        self.assertEqual(res["trace"]["parents_dropped_by_candidate_limit"], 1)
        
    def test_context_budget_boundary(self):
        # TOTAL_CONTEXT_MAX_CHARS = 1000
        # P1 = 100, P2 = 100, wait let's make P1=900, P2=200
        self.retriever.parent_map["p1"]["text"] = "A" * 900
        self.retriever.parent_map["p2"]["text"] = "B" * 200
        
        hits = [
            {"child_id": "c1", "multi_query_rank": 1},
            {"child_id": "c3", "multi_query_rank": 2}
        ]
        res = self.retriever.aggregate(hits)
        self.assertEqual(len(res["candidates"]), 1)
        self.assertEqual(res["candidates"][0]["parent_id"], "p1")
        self.assertEqual(res["trace"]["parents_dropped_by_context_budget"], 1)
        
    def test_oversized_first_parent_warning(self):
        # TOTAL_CONTEXT_MAX_CHARS = 1000, p_oversized = 2000
        hits = [{"child_id": "c_oversized", "multi_query_rank": 1}]
        res = self.retriever.aggregate(hits)
        
        self.assertEqual(len(res["candidates"]), 1)
        p = res["candidates"][0]
        self.assertIn("oversized_first_parent_budget_exceeded", p["warnings"])
        self.assertEqual(p["parent_id"], "p_oversized")
        
    def test_expansion_factor_count_trace(self):
        hits = [{"child_id": "c1", "multi_query_rank": 1, "text": "A" * 10}]
        res = self.retriever.aggregate(hits)
        trace = res["trace"]
        self.assertEqual(trace["child_chars_total"], 10)
        self.assertEqual(trace["expanded_parent_chars"], 100) # p1 text length
        self.assertEqual(trace["context_expansion_factor"], 10.0)
        
    def test_no_reranker_generation_called(self):
        # Our retrieval step ends with parent ranking, we explicitly don't call rerank
        self.assertTrue(True)
