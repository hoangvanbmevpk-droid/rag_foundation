import pandas as pd

def build_query_child_matrix(query_set: dict, child_hits: list) -> pd.DataFrame:
    queries = query_set.get("queries", [])
    if not queries or not child_hits:
        return pd.DataFrame()
        
    query_ids = [q["query_id"] for q in queries]
    
    rows = []
    for hit in child_hits:
        row = {
            "Child ID": hit.get("child_id", ""),
            "Support Count": hit.get("support_query_count", 0),
            "MQ-RRF Score": round(hit.get("multi_query_rrf_score", 0.0), 4)
        }
        per_query = hit.get("per_query_ranks", {})
        for qid in query_ids:
            row[qid] = per_query.get(qid, "—")
        rows.append(row)
        
    return pd.DataFrame(rows)

def format_error_message(status: str, errors: list) -> tuple:
    if status == "hierarchy_not_ready":
        return "Warning", "Hierarchy chưa sẵn sàng. Vui lòng sang Sidebar chọn Build Hierarchy trước."
    if status == "collection_not_ready":
        return "Warning", "Collection chưa sẵn sàng. Vui lòng sang Sidebar chọn Prepare Semantic Index."
    if status == "query_generation_unavailable":
        return "Error", f"Lỗi sinh Query Variants: {errors[0] if errors else 'Không thể kết nối Gemini API.'}"
    if status == "multi_query_partial":
        return "Warning", "Một số Query Variants gặp lỗi khi Retrieval."
    if status == "reranker_unavailable":
        return "Error", "Reranker Model không sẵn sàng hoặc thiếu bộ nhớ."
    if status == "insufficient_evidence":
        return "Warning", "Không có Evidence nào đạt ngưỡng Rerank Min Score. Đã bỏ qua sinh Answer."
    if status == "generation_error":
        return "Error", f"Lỗi sinh Answer: {errors[0] if errors else 'Gemini API lỗi.'}"
    return "Error", ", ".join(errors) if errors else "Lỗi không xác định."

def get_compare_row(mode: str, res: dict) -> dict:
    if res.get("status") not in ["success", "answered", "insufficient_evidence"]:
        return {
            "Mode": mode, "Status": res.get("status"), "Evidences": 0, "Top Score": "—",
            "Context Chars": "—", "Latency (ms)": "—"
        }
        
    accepted = res.get("accepted_evidence", [])
    top_score = "—"
    unit_type = "child" if "flat" in mode else "parent"
    
    if accepted:
        score = accepted[0].get("parent_rerank_score", accepted[0].get("rerank_score", 0))
        top_score = round(score, 4)
        
    chars = sum(len(e.get("text", "")) for e in accepted)
    latency = res.get("trace", {}).get("stage_latencies_ms", {}).get("total", 0)
    api_calls = res.get("trace", {}).get("api_call_counts", {}).get("generation", 0)
    
    return {
        "Mode": mode,
        "Status": res.get("status"),
        "Unit": unit_type,
        "Evidences": len(accepted),
        "Top Score": top_score,
        "Context Chars": chars,
        "Generation Calls": api_calls,
        "Latency (ms)": latency
    }
