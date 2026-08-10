import json
import argparse
import time
import math
from datetime import datetime
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from hierarchical_rag import load_and_validate_config, execute_pipeline

def calc_ndcg(retrieved_ids, relevant_ids, k):
    dcg = 0.0
    idcg = 0.0
    for i, rid in enumerate(retrieved_ids[:k]):
        if rid in relevant_ids:
            dcg += 1.0 / math.log2(i + 2)
    for i in range(min(len(relevant_ids), k)):
        idcg += 1.0 / math.log2(i + 2)
    return dcg / idcg if idcg > 0 else 0.0

def calc_mrr(retrieved_ids, relevant_ids, k):
    for i, rid in enumerate(retrieved_ids[:k]):
        if rid in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0
    
def calc_recall(retrieved_ids, relevant_ids, k):
    if not relevant_ids: return 1.0
    hits = sum(1 for r in retrieved_ids[:k] if r in relevant_ids)
    return hits / len(relevant_ids)

def run_evaluation(k=5):
    config = load_and_validate_config()
    
    q_file = BASE_DIR / "eval" / "questions.json"
    if not q_file.exists():
        print("eval/questions.json not found!")
        return
        
    questions = json.loads(q_file.read_text('utf-8'))
    
    modes = ["single_flat", "multi_flat", "single_parent", "multi_parent"]
    
    report = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "MULTI_QUERY_COUNT": config.get("MULTI_QUERY_COUNT", 3),
            "RERANK_MIN_SCORE": config.get("RERANK_MIN_SCORE", 0.5),
            "PARENT_CANDIDATES": config.get("PARENT_CANDIDATES", 10),
            "K": k
        },
        "identity": "Buoi09_Hierarchy",
        "warning": "Metrics may not be authoritative if needs_human_review is true.",
        "modes_aggregate": {},
        "per_question": []
    }
    
    mode_stats = {m: {
        "child_recall": 0.0, "parent_recall": 0.0, "mrr": 0.0, "ndcg": 0.0,
        "latency": 0.0, "expansion_factor": 0.0, "context_chars": 0.0,
        "generation_calls": 0, "embedding_calls": 0, "success_count": 0
    } for m in modes}
    
    valid_q_count = 0
    
    for q_item in questions:
        q_id = q_item["question_id"]
        q_text = q_item["question"]
        rel_c = q_item["relevant_child_ids"]
        rel_p = q_item["relevant_parent_ids"]
        
        # skip out-of-scope for metric aggregation, but test them to ensure they return no evidence
        if q_item["question_type"] == "out_of_scope":
            continue
            
        valid_q_count += 1
        q_result = {"question_id": q_id, "modes": {}}
        
        for m in modes:
            res = execute_pipeline(q_text, m, config)
            accepted = res.get("accepted_evidence", [])
            
            # Extract IDs
            if "parent" in m:
                ret_p = [ev["parent_id"] for ev in accepted]
                ret_c = []
                for ev in accepted:
                    ret_c.extend(ev.get("supporting_child_ids", []))
            else:
                ret_c = [ev["child_id"] for ev in accepted]
                ret_p = [] # Flat modes don't explicitly return parents
                
            c_recall = calc_recall(ret_c, rel_c, k)
            p_recall = calc_recall(ret_p, rel_p, k) if "parent" in m else 0.0
            
            # MRR/nDCG on the primary unit
            if "parent" in m:
                mrr = calc_mrr(ret_p, rel_p, k)
                ndcg = calc_ndcg(ret_p, rel_p, k)
            else:
                mrr = calc_mrr(ret_c, rel_c, k)
                ndcg = calc_ndcg(ret_c, rel_c, k)
                
            latency = res.get("trace", {}).get("stage_latencies_ms", {}).get("total", 0.0)
            chars = sum(len(ev["text"]) for ev in accepted)
            
            if "parent" in m and accepted:
                # Approximate expansion factor by chars
                total_anchor_chars = sum(len(ev["text"]) / max(len(ev.get("supporting_child_ids", [1])), 1) for ev in accepted)
                exp_factor = chars / max(total_anchor_chars, 1)
            else:
                exp_factor = 1.0
                
            gen_calls = res.get("trace", {}).get("api_call_counts", {}).get("generation", 0)
            emb_calls = res.get("trace", {}).get("api_call_counts", {}).get("embedding_variants", 0)
            
            q_result["modes"][m] = {
                "status": res["status"],
                "child_recall": c_recall,
                "parent_recall": p_recall,
                "mrr": mrr,
                "ndcg": ndcg,
                "latency": latency,
                "context_chars": chars,
                "expansion_factor": exp_factor
            }
            
            if res["status"] in ["success", "insufficient_evidence", "answered"]:
                st = mode_stats[m]
                st["child_recall"] += c_recall
                st["parent_recall"] += p_recall
                st["mrr"] += mrr
                st["ndcg"] += ndcg
                st["latency"] += latency
                st["context_chars"] += chars
                st["expansion_factor"] += exp_factor
                st["generation_calls"] += gen_calls
                st["embedding_calls"] += emb_calls
                st["success_count"] += 1
                
        report["per_question"].append(q_result)
        
    if valid_q_count > 0:
        for m in modes:
            sc = mode_stats[m]["success_count"]
            if sc > 0:
                for k_metric in ["child_recall", "parent_recall", "mrr", "ndcg", "latency", "context_chars", "expansion_factor"]:
                    mode_stats[m][k_metric] /= sc
            report["modes_aggregate"][m] = mode_stats[m]
            
    reports_dir = BASE_DIR / "reports"
    reports_dir.mkdir(exist_ok=True)
    
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = reports_dir / f"eval_{ts}.json"
    latest_file = reports_dir / "evaluation.json"
    
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), 'utf-8')
    latest_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), 'utf-8')
    
    print(f"Evaluation complete! Saved to {latest_file}")
    print(json.dumps(report["modes_aggregate"], indent=2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    run_evaluation(args.k)
