import streamlit as st
import os
import json

def load_data(output_dir):
    data = {}
    if not os.path.exists(output_dir):
        return data
        
    for filename in os.listdir(output_dir):
        if filename.endswith("_chunks.json"):
            file_path = os.path.join(output_dir, filename)
            with open(file_path, 'r', encoding='utf-8') as f:
                data[filename.replace('_chunks.json', '')] = json.load(f)
    return data

def main():
    st.set_page_config(page_title="RAG Chunking Visualizer", layout="wide")
    st.title("📄 Trực quan hóa RAG Chunking (Buổi 5)")
    st.markdown("Công cụ trực quan hóa kết quả cắt văn bản (Chunking) từ PDF sang các đoạn nhỏ phục vụ cho RAG.")

    # Xác định đường dẫn thư mục output
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_chunks_dir = os.path.join(base_dir, "output", "chunks")
    
    # Load data
    all_data = load_data(output_chunks_dir)
    
    if not all_data:
        st.warning(f"Không tìm thấy dữ liệu chunk nào trong thư mục `{output_chunks_dir}`. Vui lòng chạy luồng OCR & Chunking với cờ `--write` trước.")
        return

    # Sidebar chọn file và chiến lược
    st.sidebar.header("Cấu hình hiển thị")
    selected_file = st.sidebar.selectbox("Chọn file PDF:", list(all_data.keys()))
    selected_strategy = st.sidebar.radio("Chọn chiến lược Chunking:", ["Fixed-size (fixed)", "Semantic (semantic)", "Hierarchical (hierarchical)"])
    
    # Map tên chiến lược UI với key trong JSON
    strategy_key = "fixed"
    if "Semantic" in selected_strategy:
        strategy_key = "semantic"
    elif "Hierarchical" in selected_strategy:
        strategy_key = "hierarchical"

    chunks = all_data[selected_file].get(strategy_key, [])

    # Thống kê nhanh
    st.subheader(f"Báo cáo chiến lược: {strategy_key.upper()}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Tổng số chunks", len(chunks))
    if chunks:
        lengths = [len(c.get("text", "")) for c in chunks]
        col2.metric("Độ dài trung bình (ký tự)", int(sum(lengths)/len(lengths)))
        col3.metric("Chunk dài nhất", max(lengths))
    else:
        st.info("Không có chunk nào được tạo ra cho chiến lược này.")

    st.divider()

    # Hiển thị chi tiết từng chunk
    if chunks:
        st.markdown("### Chi tiết các đoạn (Chunks)")
        for i, chunk in enumerate(chunks):
            with st.expander(f"📦 Chunk {i+1} | ID: {chunk.get('chunk_id')} | Ký tự: {len(chunk.get('text', ''))}"):
                st.code(chunk.get("text", ""), language="text")
                st.caption(f"**Metadata:** {chunk.get('metadata', {})}")

if __name__ == "__main__":
    main()
