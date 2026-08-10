import streamlit as st
import json
import time
import os
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR))

from hierarchical_rag import (
    HierarchyBuilder, execute_pipeline_full, execute_pipeline, cmd_status
)
from advanced_rag import prepare_semantic, init_advanced_config
from ui_helpers import build_query_child_matrix, format_error_message, get_compare_row

st.set_page_config(page_title="RAG Foundation - Buổi 09", layout="wide")

st.title("RAG Foundation — Buổi 09: Multi-query & Parent–Child Retrieval")
st.markdown("*Query fan-out → Hybrid per query → Cross-query RRF → Parent expansion → Parent rerank*")

# --- SIDEBAR CONFIG ---
with st.sidebar:
    st.header("Pipeline Configuration")
    
    st.selectbox("Strategy (Cố định)", ["hierarchical"], disabled=True)
    
    mode = st.selectbox("Mode", ["single_flat", "multi_flat", "single_parent", "multi_parent"], index=3)
    
    gemini_key = st.text_input("Gemini API Key", type="password")
    if gemini_key:
        os.environ["GEMINI_API_KEY"] = gemini_key
    elif "GEMINI_API_KEY" in os.environ:
        pass # Key might be in .env
        
    st.markdown("### Config Overrides")
    st.session_state["MULTI_QUERY_COUNT"] = st.number_input("MULTI_QUERY_COUNT", min_value=1, max_value=5, value=3)
    st.session_state["PER_QUERY_CANDIDATES"] = st.number_input("PER_QUERY_CANDIDATES", min_value=1, value=12)
    st.session_state["PARENT_CANDIDATES"] = st.number_input("PARENT_CANDIDATES", min_value=1, value=10)
    st.session_state["FINAL_PARENT_TOP_K"] = st.number_input("FINAL_PARENT_TOP_K", min_value=1, value=3)
    st.session_state["RERANK_MIN_SCORE"] = st.slider("RERANK_MIN_SCORE", 0.0, 1.0, 0.50, step=0.05)
    
    config = init_advanced_config()
    for k in ["MULTI_QUERY_COUNT", "PER_QUERY_CANDIDATES", "PARENT_CANDIDATES", "FINAL_PARENT_TOP_K", "RERANK_MIN_SCORE"]:
        config[k] = st.session_state[k]
        
    st.markdown("### Actions")
    if st.button("Build Hierarchy", type="primary"):
        with st.spinner("Building Hierarchy..."):
            try:
                builder = HierarchyBuilder(config)
                children, parents, amb, ovr = builder.build()
                manifest = builder.save(children, parents, amb, ovr)
                st.success("Hierarchy Built Successfully!")
            except Exception as e:
                st.error(f"Failed: {e}")
                
    if st.button("Prepare Semantic Index", type="secondary"):
        with st.spinner("Indexing..."):
            try:
                prepare_semantic("hierarchical")
                st.success("Indexed Successfully!")
            except Exception as e:
                st.error(f"Failed: {e}")

    # Hierarchy Status
    st.markdown("### Hierarchy Status")
    manifest_path = BASE_DIR / "storage" / "hierarchy" / "manifest.json"
    if manifest_path.exists():
        data = json.loads(manifest_path.read_text('utf-8'))
        st.write(f"Children: {data.get('counts', {}).get('children', 0)}")
        st.write(f"Parents: {data.get('counts', {}).get('parents', 0)}")
        st.write(f"Ambiguous: {data.get('warning_counts', {}).get('ambiguous_children', 0)}")
        st.success("Store Ready")
    else:
        st.error("Store Missing/Stale")


# --- TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Ask Advanced RAG", "Query Fan-out", "Parent-Child Explorer", "Mode Comparison", "Evaluation"
])

def run_query(question):
    with st.spinner(f"Executing {mode}... (This may load the reranker model)"):
        res = execute_pipeline_full(question, mode, config)
        st.session_state["last_result"] = res

with tab1:
    question = st.text_area("Question", placeholder="Điều kiện vay vốn...")
    if st.button("Execute Query"):
        run_query(question)
        
    res = st.session_state.get("last_result", {})
    if res:
        status = res.get("status")
        if status not in ["answered", "success"]:
            t, m = format_error_message(status, res.get("errors", []))
            if t == "Warning": st.warning(m)
            else: st.error(m)
        else:
            if res.get("warnings"):
                for w in res["warnings"]:
                    st.warning(w)
            
            st.markdown("### Answer")
            st.info(res.get("answer", "No answer generated."))
            
            st.markdown("### Citations")
            for c in res.get("citations", []):
                st.markdown(f"**{c['evidence_id']}**: {c['source']} (Parent {c['parent_id'][:8]}...) - Score: {c.get('parent_rerank_score', 0):.4f}")
            
            st.markdown("### Trace Metrics")
            t_ms = res.get("trace", {}).get("stage_latencies_ms", {})
            c_gen = res.get("trace", {}).get("api_call_counts", {}).get("generation", 0)
            c_emb = res.get("trace", {}).get("api_call_counts", {}).get("embedding_variants", 0)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Latency (ms)", t_ms.get("total", 0))
            col2.metric("Generation Calls", c_gen)
            col3.metric("Embedding Calls", c_emb)

with tab2:
    st.markdown("### Query Variants")
    res = st.session_state.get("last_result", {})
    qs = res.get("query_set", {})
    if qs and "queries" in qs:
        cols = st.columns(len(qs["queries"]))
        for i, q in enumerate(qs["queries"]):
            with cols[i]:
                color = "blue" if q["origin"] == "original" else "green"
                st.markdown(f"**<span style='color:{color}'>{q['query_id']}</span>**: {q['text']}", unsafe_allow_html=True)
                st.caption(f"Origin: {q['origin']} | Focus: {q['focus']}")
                
        st.markdown("### Query-Child Retrieval Matrix")
        df = build_query_child_matrix(qs, res.get("child_hits", []))
        if not df.empty:
            st.dataframe(df, use_container_width=True)
    else:
        st.info("No queries generated yet.")

with tab3:
    st.markdown("### Parent-Child Evidence Tree")
    res = st.session_state.get("last_result", {})
    parents = res.get("parent_candidates", [])
    if not parents:
        st.info("No parent evidence available (Run a parent mode).")
    else:
        for p in parents:
            is_accepted = p.get("parent_rerank_score", p.get("rerank_score", 0)) >= config["RERANK_MIN_SCORE"]
            status_ico = "✅" if is_accepted else "❌"
            exp_title = f"{status_ico} Parent: {p['parent_id'][:8]}... | Source: {p['source']} | Score: {p.get('parent_rerank_score', 0):.4f}"
            with st.expander(exp_title):
                st.write(f"**Structural Path**: {p.get('structural_path')}")
                st.write(f"**Pages**: {p['page_start']} - {p['page_end']}")
                rank_change = p.get('parent_rank_change', 0)
                change_str = f" (+{rank_change})" if rank_change > 0 else (f" ({rank_change})" if rank_change < 0 else "")
                st.write(f"**Rank**: {p.get('parent_rank', 'N/A')} → {p.get('parent_rerank_rank', 'N/A')} {change_str}")
                
                if p.get("ambiguous"):
                    st.warning("⚠️ Ambiguous Context Detected")
                if p.get("warnings"):
                    for w in p["warnings"]: st.warning(f"⚠️ {w}")
                    
                st.markdown("#### Child Nodes")
                for c_id in p.get("supporting_child_ids", []):
                    anchor_mark = "📌 (Anchor)" if c_id == p.get("anchor_child_id") else ""
                    score_mark = "⭐ (Scoring)" if c_id in p.get("scoring_child_ids", []) else ""
                    st.write(f"- {c_id} {anchor_mark} {score_mark}")
                    
                st.markdown("#### Parent Text Preview")
                st.text(p.get("text", "")[:500] + "...")

with tab4:
    st.markdown("### Mode Comparison (Retrieval Only)")
    comp_q = st.text_area("Question for Comparison", placeholder="Điều kiện vay vốn...")
    if st.button("Run Comparison"):
        with st.spinner("Running all 4 modes..."):
            modes = ["single_flat", "multi_flat", "single_parent", "multi_parent"]
            rows = []
            for m in modes:
                r = execute_pipeline(comp_q, m, config)
                rows.append(get_compare_row(m, r))
            st.session_state["compare_results"] = rows
            
    c_res = st.session_state.get("compare_results", [])
    if c_res:
        import pandas as pd
        st.dataframe(pd.DataFrame(c_res), use_container_width=True)

with tab5:
    st.markdown("### Evaluation Report")
    report_path = BASE_DIR / "reports" / "evaluation.json"
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text('utf-8'))
            st.json(report)
        except Exception as e:
            st.error(f"Cannot read report: {e}")
    else:
        st.info("No evaluation report found in reports/evaluation.json.")
