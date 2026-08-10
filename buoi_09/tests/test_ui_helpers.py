import sys
import os
sys.path.append(os.path.abspath("c:/RAG_THUCHANH_AGR/RAG/rag_foundation/buoi_09"))

import unittest
import pandas as pd
from ui_helpers import build_query_child_matrix, format_error_message, get_compare_row

class TestUIHelpers(unittest.TestCase):
    def test_build_matrix(self):
        query_set = {
            "queries": [
                {"query_id": "Q0", "text": "test 1"},
                {"query_id": "Q1", "text": "test 2"}
            ]
        }
        child_hits = [
            {
                "child_id": "c1", "support_query_count": 2, "multi_query_rrf_score": 0.5,
                "per_query_ranks": {"Q0": 1, "Q1": 2}
            },
            {
                "child_id": "c2", "support_query_count": 1, "multi_query_rrf_score": 0.2,
                "per_query_ranks": {"Q1": 5}
            }
        ]
        df = build_query_child_matrix(query_set, child_hits)
        self.assertEqual(len(df), 2)
        self.assertEqual(list(df.columns), ["Child ID", "Support Count", "MQ-RRF Score", "Q0", "Q1"])
        self.assertEqual(df.iloc[0]["Q0"], 1)
        self.assertEqual(df.iloc[1]["Q0"], "—")
        self.assertEqual(df.iloc[1]["Q1"], 5)
        
    def test_format_error(self):
        t, msg = format_error_message("hierarchy_not_ready", [])
        self.assertEqual(t, "Warning")
        self.assertIn("Build Hierarchy", msg)
        
        t, msg = format_error_message("insufficient_evidence", [])
        self.assertEqual(t, "Warning")
        
        t, msg = format_error_message("query_generation_unavailable", ["API Key invalid"])
        self.assertEqual(t, "Error")
        self.assertIn("API Key invalid", msg)
        
    def test_compare_row(self):
        res = {
            "status": "success",
            "accepted_evidence": [{"parent_rerank_score": 0.9, "text": "abc"}],
            "trace": {
                "stage_latencies_ms": {"total": 150},
                "api_call_counts": {"generation": 1}
            }
        }
        row = get_compare_row("multi_parent", res)
        self.assertEqual(row["Mode"], "multi_parent")
        self.assertEqual(row["Unit"], "parent")
        self.assertEqual(row["Evidences"], 1)
        self.assertEqual(row["Top Score"], 0.9)
        self.assertEqual(row["Context Chars"], 3)
        self.assertEqual(row["Generation Calls"], 1)
        self.assertEqual(row["Latency (ms)"], 150)
        
if __name__ == '__main__':
    unittest.main()
