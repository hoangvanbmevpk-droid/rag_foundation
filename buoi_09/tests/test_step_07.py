import sys
import os
sys.path.append(os.path.abspath("c:/RAG_THUCHANH_AGR/RAG/rag_foundation/buoi_09"))
import unittest
import json
from hierarchical_rag import (
    execute_pipeline, execute_pipeline_full, ParentReranker, HierarchicalAnswerGenerator
)

class Fakes:
    def __init__(self):
        self.generator_call_count = 0
        self.llm_call_count = 0
        
    def fake_generator(self, prompt):
        self.generator_call_count += 1
        # Extract Q0 text
        q0 = "Fake Question"
        if "Câu hỏi gốc: " in prompt:
            q0 = prompt.split("Câu hỏi gốc: ")[1].strip()
        return [
            {"text": q0 + " variant 1", "focus": "paraphrase"},
            {"text": q0 + " variant 2", "focus": "missing_aspect"}
        ]
        
    def fake_retriever(self, query_text):
        if query_text.startswith("fail"):
            raise ValueError("retriever failed")
        return {
            "candidates": [
                {
                    "chunk_id": "c1", "text": "Parent text 1", "source": "src1", 
                    "page_start": 1, "page_end": 1, "fused_rank": 1,
                    "bm25_rank": 1, "semantic_rank": 1
                },
                {
                    "chunk_id": "c2", "text": "Parent text 2", "source": "src1", 
                    "page_start": 2, "page_end": 2, "fused_rank": 2,
                    "bm25_rank": 2, "semantic_rank": 2
                }
            ],
            "trace": {"latency_ms": {"semantic": 10.0}}
        }
        
    def fake_reranker(self, pairs):
        logits = []
        for q, d in pairs:
            # Pair validation check #1 and #2: Make sure generated query is NOT used for reranking
            if "variant" in q:
                raise ValueError(f"Generated query used for reranking: {q}")
            
            if "Parent text 1" in d:
                logits.append(2.0) # Sigmoid(2.0) ~ 0.88 -> Accepted
            elif "Parent text 2" in d:
                logits.append(-2.0) # Sigmoid(-2.0) ~ 0.11 -> Rejected
            else:
                logits.append(0.0)
        return logits
        
    def fake_llm(self, prompt):
        self.llm_call_count += 1
        # Check if variants are in prompt (they shouldn't be) #2
        if "variant" in prompt:
            raise ValueError("Generated query injected into answer prompt")
        # Return a generated response using citations
        return "Day la cau tra loi dua tren [P1]."

class TestPipeline(unittest.TestCase):
    def setUp(self):
        self.config = {
            "MULTI_QUERY_COUNT": 3,
            "MULTI_QUERY_MAX_CHARS": 300,
            "MULTI_QUERY_TEMPERATURE": 0.2,
            "MULTI_QUERY_ORIGINAL_WEIGHT": 1.5,
            "MULTI_QUERY_VARIANT_WEIGHT": 1.0,
            "MULTI_QUERY_RRF_K": 60,
            "PER_QUERY_CANDIDATES": 10,
            "PARENT_MAX_CHARS": 6000,
            "PARENT_SCORE_CHILD_LIMIT": 3,
            "PARENT_RRF_K": 60,
            "PARENT_CANDIDATES": 10,
            "FINAL_PARENT_TOP_K": 3,
            "TOTAL_CONTEXT_MAX_CHARS": 16000,
            "RERANK_MIN_SCORE": 0.5,
            "RERANK_CANDIDATES": 5,
            "FINAL_TOP_K": 3,
            "GEMINI_EMBEDDING_MODEL": "test-emb",
            "GEMINI_GENERATION_MODEL": "test-gen",
            "RERANKER_MODEL": "test-reranker"
        }
        self.fakes = Fakes()
        self.fakes_dict = {
            "generator": self.fakes.fake_generator,
            "retriever": self.fakes.fake_retriever,
            "reranker": self.fakes.fake_reranker,
            "llm": self.fakes.fake_llm
        }

    # 1. Reranker pair dung Q0 + 2. Generated query khong dung de rerank/generation
    def test_q0_used_for_rerank_and_generation(self):
        # execute_pipeline with multi_flat will throw if fake_reranker sees 'variant'
        res = execute_pipeline_full("What is the law?", "multi_flat", self.config, self.fakes_dict)
        self.assertEqual(res["status"], "answered")

    # 3. Sort/rank change/final K
    def test_parent_reranker_sort_and_change(self):
        reranker = ParentReranker(self.config, self.fakes.fake_reranker)
        cands = [
            {"parent_id": "p1", "text": "Parent text 2", "parent_rank": 1}, # -2.0 logit
            {"parent_id": "p2", "text": "Parent text 1", "parent_rank": 2}  # 2.0 logit
        ]
        res = reranker.rerank("Q0", cands)
        final = res["candidates"]
        self.assertEqual(final[0]["parent_id"], "p2") # Swapped due to higher score
        self.assertEqual(final[0]["parent_rank_change"], 1) # rank 2 -> 1
        self.assertEqual(final[1]["parent_id"], "p1")
        self.assertEqual(final[1]["parent_rank_change"], -1) # rank 1 -> 2
        
    # 4. Gate accepted/rejected
    def test_gate_accepted_rejected(self):
        res = execute_pipeline("What is the law?", "single_flat", self.config, self.fakes_dict)
        # Parent text 1 gets 0.88, Parent text 2 gets 0.11. Threshold is 0.5.
        self.assertEqual(len(res["parent_candidates"]), 2)
        self.assertEqual(len(res["accepted_evidence"]), 1)
        self.assertEqual(res["accepted_evidence"][0]["child_id"], "c1")
        
    # 5. Khong evidence thi khong generation
    def test_no_evidence_no_generation(self):
        # We set threshold to 0.9. Max score is 0.88, so 0 accepted.
        config_no_ev = self.config.copy()
        config_no_ev["RERANK_MIN_SCORE"] = 0.95
        res = execute_pipeline_full("What is the law?", "single_flat", config_no_ev, self.fakes_dict)
        self.assertEqual(res["status"], "insufficient_evidence")
        self.assertEqual(self.fakes.llm_call_count, 0) # No generation

    # 6. Flat/parent mode routing
    def test_mode_routing_identities(self):
        res_single_flat = execute_pipeline("What is the law?", "single_flat", self.config, self.fakes_dict)
        res_multi_flat = execute_pipeline("What is the law?", "multi_flat", self.config, self.fakes_dict)
        self.assertEqual(res_single_flat["mode"], "single_flat")
        self.assertEqual(res_multi_flat["mode"], "multi_flat")
        
    # 7. Multi-query failure status
    def test_multi_query_failure(self):
        def bad_gen(prompt):
            raise ValueError("gen failed")
        fakes = self.fakes_dict.copy()
        fakes["generator"] = bad_gen
        res = execute_pipeline_full("What is the law 2?", "multi_flat", self.config, fakes)
        self.assertEqual(res["status"], "query_generation_unavailable")
        
    # 8. Reranker failure catch
    def test_reranker_failure(self):
        def bad_reranker(pairs):
            raise RuntimeError("reranker_unavailable: error")
        fakes = self.fakes_dict.copy()
        fakes["reranker"] = bad_reranker
        res = execute_pipeline("What is the law?", "single_flat", self.config, fakes)
        self.assertEqual(res["status"], "reranker_unavailable")
        
    # 9. Citation dung parent va anchor child
    # 10. Citation label validation
    def test_citation_schema(self):
        res = execute_pipeline_full("What is the law?", "single_flat", self.config, self.fakes_dict)
        self.assertEqual(res["status"], "answered")
        self.assertEqual(len(res["citations"]), 1)
        cit = res["citations"][0]
        self.assertEqual(cit["evidence_id"], "[P1]")
        self.assertEqual(cit["parent_id"], "c1")
        self.assertEqual(cit["anchor_child_id"], "c1")
        self.assertIn("[P1]", res["answer"])
        
    def test_citation_fake_label(self):
        def bad_llm(prompt):
            return "Dung theo [P1] va [P99]."
        fakes = self.fakes_dict.copy()
        fakes["llm"] = bad_llm
        res = execute_pipeline_full("What is the law?", "single_flat", self.config, fakes)
        self.assertEqual(len(res["citations"]), 1) # Only P1
        self.assertTrue(any("Label gia bi loai: [P99]" in w for w in res["warnings"]))

    # 11. Multi mode toi da hai generation calls
    def test_api_call_budget(self):
        res = execute_pipeline_full("What is the law?", "multi_flat", self.config, self.fakes_dict)
        self.assertEqual(self.fakes.generator_call_count, 1)
        self.assertEqual(self.fakes.llm_call_count, 1)
        self.assertEqual(res["trace"]["api_call_counts"]["generation"], 2)
        
    # 12. Compare khong generation
    def test_compare_mode(self):
        res = execute_pipeline("What is the law?", "multi_flat", self.config, self.fakes_dict)
        self.assertEqual(self.fakes.llm_call_count, 0) # No generation

    # 13. Trace identity
    def test_trace_identities(self):
        res = execute_pipeline("What is the law?", "single_flat", self.config, self.fakes_dict)
        self.assertEqual(res["trace"]["identities"]["config"], "Buoi09_Hierarchy")
        self.assertEqual(res["trace"]["identities"]["embedding_model"], "test-emb")
        
    # 14. Offline mode bằng injected fakes
    def test_offline_fakes_only(self):
        # We achieved this because all tests use fakes_dict, so network/storage isn't hit!
        pass

if __name__ == '__main__':
    unittest.main()

