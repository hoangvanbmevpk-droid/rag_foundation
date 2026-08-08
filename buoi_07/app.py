import streamlit as st
import rag

# --- CAU HINH TRANG ---
st.set_page_config(page_title="RAG Pipeline Buổi 07", layout="wide")

st.title("RAG Pipeline - Buổi 07")

# --- KHOI TAO STATE ---
if "index_result" not in st.session_state:
    st.session_state.index_result = None
if "query_result" not in st.session_state:
    st.session_state.query_result = None
if "current_strategy" not in st.session_state:
    st.session_state.current_strategy = "hierarchical"

# --- SIDEBAR: CONFIG & STATUS ---
st.sidebar.header("Cấu hình & Trạng thái")

strategy_options = ["hierarchical", "semantic", "fixed-size"]
selected_strategy = st.sidebar.selectbox(
    "Chọn Strategy", 
    strategy_options,
    index=strategy_options.index(st.session_state.current_strategy)
)
st.session_state.current_strategy = selected_strategy

top_k = st.sidebar.number_input("Top K", min_value=1, max_value=10, value=5, step=1)

# Retrieve status from rag.py based on selected strategy
try:
    status = rag.get_status(selected_strategy)
    
    st.sidebar.markdown("### Thông tin Hệ thống")
    st.sidebar.write(f"**API Key:** {status['api_key_status']}")
    st.sidebar.write(f"**Embedding Model:** {status['embedding_model']}")
    st.sidebar.write(f"**Dimension:** {status['dimension']}")
    st.sidebar.write(f"**Generation Model:** {status['generation_model']}")
    st.sidebar.write(f"**RAG Max Distance:** {status['max_distance']}")
    
    st.sidebar.markdown("### Collection")
    st.sidebar.write(f"**Tên:** `{status['collection_name']}`")
    st.sidebar.write(f"**Trạng thái:** {'Tồn tại' if status['collection_exists'] else 'Chưa tạo'}")
    st.sidebar.write(f"**Số lượng chunks:** {status['record_count']}")
    
except Exception as e:
    st.sidebar.error(f"Lỗi đọc cấu hình: {e}")
    status = None


# --- KHU VUC INDEX ---
st.header("1. Quản lý Dữ liệu (Indexing)")
reset_col = st.checkbox("Reset collection trước khi index", value=False)

if st.button("Index dữ liệu"):
    if status and status['api_key_status'] == "Thieu":
        st.error("Thiếu API key. Vui lòng điền GEMINI_API_KEY vào file .env")
    else:
        with st.spinner("Đang xử lý index dữ liệu..."):
            try:
                stats, col_name, total = rag.run_index(
                    strategy=selected_strategy, 
                    input_dir=str(rag.INPUT_DIR), 
                    reset=reset_col
                )
                st.session_state.index_result = {
                    "strategy": selected_strategy,
                    "col_name": col_name,
                    "stats": stats,
                    "total": total
                }
                st.rerun() # Refresh to update sidebar status
            except Exception as e:
                st.error(f"Lỗi Index: {e}")

if st.session_state.index_result:
    idx_res = st.session_state.index_result
    st.success(f"Đã index thành công vào `{idx_res['col_name']}` (Strategy: {idx_res['strategy']})")
    st.info(
        f"- Số chunks đọc được: {idx_res['stats']['total_records']}\n"
        f"- Số chunks bỏ qua do rỗng: {idx_res['stats']['empty_text_skipped']}\n"
        f"- Số chunks thực tế đã index: {idx_res['total']}"
    )

st.divider()

# --- KHU VUC CAU HOI ---
st.header("2. Truy vấn (Question Answering)")

question = st.text_area("Nhập câu hỏi của bạn:", height=100)

can_query = True
if not question.strip():
    can_query = False
if status and status['api_key_status'] == "Thieu":
    can_query = False
if status and not status['collection_exists']:
    can_query = False
if status and status['record_count'] == 0:
    can_query = False

if st.button("Gửi câu hỏi", disabled=not can_query):
    with st.spinner("Đang truy xuất và sinh câu trả lời..."):
        try:
            res = rag.query(question=question, strategy=selected_strategy, top_k=top_k)
            st.session_state.query_result = res
        except Exception as e:
            st.error(f"Lỗi truy vấn: {e}")

if st.session_state.query_result:
    res = st.session_state.query_result
    
    # Hien thi Answer
    st.subheader("Trả lời")
    if res['status'] == 'answered':
        st.success(res['answer'])
    elif res['status'] == 'insufficient_evidence':
        st.warning(res['answer'])
    elif res['status'] == 'retrieval_only':
        st.info(res['answer'])
        
    # Hien thi Citations nếu có
    if res['citations']:
        st.markdown("**Trích dẫn được sử dụng:**")
        for cit in res['citations']:
            st.write(f"- {cit['display']}")
            
    # Hien thi Warnings đã làm sạch
    if res['warnings']:
        for w in res['warnings']:
            st.warning(f"Cảnh báo: {w}")

    # --- KHU VUC EVIDENCE ---
    st.subheader("Nguồn tham khảo")
    
    if not res['evidence']:
        st.write("Chưa có evidence.")
    else:
        for ev in res['evidence']:
            # Tóm tắt
            page_info = f"tr. {ev['page_start']}" if ev['page_start'] == ev['page_end'] else f"tr. {ev['page_start']}-{ev['page_end']}"
            summary = f"{ev['source']} – {page_info} – {ev['chunk_id']}"
            
            # Expander
            with st.expander(summary):
                st.write(f"**Evidence ID:** {ev['evidence_id']}")
                st.write(f"**Source:** {ev['source']}")
                st.write(f"**Page:** {page_info}")
                st.write(f"**Chunk ID:** {ev['chunk_id']}")
                
                # Distance
                is_accepted = ev['accepted']
                color = "green" if is_accepted else "red"
                status_text = "ĐẠT" if is_accepted else "KHÔNG ĐẠT"
                
                st.markdown(f"**Distance:** {ev['distance']:.4f} - <span style='color:{color}; font-weight:bold;'>[{status_text} NGƯỠNG CONFIDENCE]</span>", unsafe_allow_html=True)
                st.caption("*Distance càng thấp (cosine) thì mức độ liên quan về mặt ngữ nghĩa càng cao. Những chunk vượt ngưỡng đã bị loại khỏi quá trình đưa vào LLM sinh câu trả lời.*")
                
                st.write("**Nội dung Chunk:**")
                st.text(ev['text'])
