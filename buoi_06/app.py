import streamlit as st
import os
from rag import index, ask, status

# Cấu hình giao diện Streamlit
st.set_page_config(page_title="RAG - Buổi 06", layout="wide")
st.title("🔎 RAG System - Buổi 06")

# --- 1. SIDEBAR ---
st.sidebar.header("⚙️ Trạng thái Hệ thống")

# Lấy thông tin trạng thái từ rag.py
try:
    stats = status()
    db_type = stats.get('db', 'Lỗi')
    doc_count = stats.get('documents', 0)
    chunk_count = stats.get('chunks', 0)
except Exception as e:
    db_type = "Lỗi kết nối"
    doc_count = 0
    chunk_count = 0

# Trạng thái PostgreSQL
if db_type == "postgres":
    st.sidebar.success("🐘 PostgreSQL: Sẵn sàng")
elif db_type == "sqlite":
    st.sidebar.warning("💾 PostgreSQL: Lỗi (Fallback SQLite)")
else:
    st.sidebar.error("❌ PostgreSQL: Lỗi")

# Trạng thái ChromaDB
st.sidebar.info("🗂️ ChromaDB: Sẵn sàng (Local)")

# Trạng thái Gemini API Key
api_key = os.getenv("GEMINI_API_KEY")
if api_key and api_key != "KEY CỦA BẠN" and "•" not in api_key:
    st.sidebar.success("🔑 Gemini API Key: Đã cấu hình")
else:
    st.sidebar.warning("⚠️ Gemini API Key: Còn thiếu (Chỉ hoạt động Retrieval)")

st.sidebar.divider()
st.sidebar.markdown(f"📄 **Số Documents đã nạp:** {doc_count}")
st.sidebar.markdown(f"🧩 **Số Chunks đã nạp:** {chunk_count}")

# --- 2. MAIN AREA ---

# Vùng điều khiển - Nút Index
col_idx, _ = st.columns([1, 3])
with col_idx:
    if st.button("📥 Index Dữ Liệu (Từ output buổi 5)", use_container_width=True):
        with st.spinner("Đang tiến hành nhúng và lưu dữ liệu..."):
            try:
                index()
                st.success("🎉 Index thành công! Hãy tải lại trang (nhấn phím R) để cập nhật số liệu.")
            except Exception as e:
                st.error(f"❌ Lỗi khi Index: {e}")

st.divider()

# Khu vực Chat / Hỏi đáp
question = st.text_input("💬 Nhập câu hỏi của bạn vào đây:", placeholder="Ví dụ: Rủi ro là gì?")

# Chọn số lượng Top K
k = st.slider("Số lượng Chunk muốn tìm kiếm (Top-k)", min_value=1, max_value=10, value=3)

if st.button("🚀 Truy Vấn"):
    if not question.strip():
        st.warning("Vui lòng nhập câu hỏi.")
    else:
        with st.spinner("Đang tìm kiếm context và gửi LLM xử lý..."):
            try:
                context, answer = ask(question, k=k)
                
                # Hiển thị Câu trả lời (Answer)
                st.subheader("💡 Câu trả lời (Gemini):")
                st.write(answer)
                
                # Hiển thị Context (Top-K)
                with st.expander("🔍 Chi tiết Context (Top-k kết quả tìm được)"):
                    if context.strip():
                        st.text(context)
                    else:
                        st.info("Không tìm thấy chunk nào phù hợp trong Database.")
                        
            except Exception as e:
                st.error(f"❌ Có lỗi xảy ra trong quá trình hỏi đáp: {e}")
