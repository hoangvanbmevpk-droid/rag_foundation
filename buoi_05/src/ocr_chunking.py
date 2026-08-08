import os
import fitz
import argparse
import unicodedata
import asyncio
import re
import json
from dotenv import load_dotenv
from llama_cloud import AsyncLlamaCloud
import logging

# Load environment variables
load_dotenv()
API_KEY = os.getenv("LLAMA_CLOUD_API_KEY")

# Cấu hình logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def is_bad_text(text):
    """
    Kiểm tra xem text trích xuất từ PyMuPDF có bị lỗi không (rỗng, lỗi font, ký tự lạ).
    """
    if not text or len(text.strip()) < 10:
        return True
    
    # Đếm số ký tự replacement hoặc ký tự lạ ()
    if '\ufffd' in text:
        return True
    
    alnum_count = sum(1 for c in text if c.isalnum() or c.isspace())
    if alnum_count / (len(text) + 1) < 0.5:
        return True
        
    # Nhận diện lỗi font CID mapping (chữ tiếng Việt bị biến thành số/chữ cái không dấu)
    # Ví dụ: "t6", "nh6nh", "ngdn", "Th6ng"
    text_lower = text.lower()
    vietnamese_chars = set("áàảãạăắằẳẵặâấầẩẫậéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵđ")
    vn_char_count = sum(1 for c in text_lower if c in vietnamese_chars)
    
    # Văn bản tiếng Việt thông thường có tỷ lệ dấu rất cao.
    # Nếu dài > 50 ký tự mà tỷ lệ dấu < 2%, hoặc xuất hiện nhiều từ lẫn lộn chữ số (như nh6nh)
    if len(text_lower) > 50:
        weird_mixed = re.findall(r'\b[a-z]+\d[a-z]+\b', text_lower)
        if len(weird_mixed) > 2 or vn_char_count < len(text_lower) * 0.01:
            return True

    return False

def normalize_text(text):
    """Chuẩn hóa Unicode NFC."""
    return unicodedata.normalize('NFC', text)

async def ocr_with_llamaparse(file_path):
    """Fallback OCR dùng LlamaParse khi PyMuPDF thất bại."""
    if not API_KEY or API_KEY == "KEY CỦA BẠN":
        logging.warning(f"Chưa cấu hình LLAMA_CLOUD_API_KEY hợp lệ. Bỏ qua LlamaParse cho {file_path}")
        return "Nội dung bị lỗi font và chưa có API Key để OCR."
        
    client = AsyncLlamaCloud(api_key=API_KEY)
    logging.info(f"Đang gửi {file_path} qua LlamaCloud OCR...")
    try:
        file_obj = await client.files.create(file=file_path, purpose="parse")
        result = await client.parsing.parse(
            file_id=file_obj.id,
            tier="agentic",
            version='latest',
            expand=["markdown_full"],
        )
        return result.markdown_full
    except Exception as e:
        logging.error(f"Lỗi khi gọi LlamaParse: {e}")
        return f"Lỗi OCR: {e}. Vui lòng kiểm tra lại API Key hoặc kết nối mạng để OCR trang này."

async def extract_text_from_pdf(file_path):
    """Trích xuất text từ PDF, fallback sang OCR nếu cần."""
    doc = fitz.open(file_path)
    full_text = ""
    ocr_used = False
    bad_pages = 0
    
    # Trích xuất thử
    for page in doc:
        text = page.get_text("text")
        full_text += text + "\n"
        
        if is_bad_text(text):
            bad_pages += 1
            
    # Nếu hơn 20% số trang bị lỗi hoặc file quá ngắn dù có nhiều trang
    if bad_pages > 0 and bad_pages / (len(doc) + 1) > 0.2:
        logging.warning(f"File {file_path} bị lỗi font/mã hóa. Chuyển sang OCR Llamaparse.")
        ocr_used = True
        full_text = await ocr_with_llamaparse(file_path)
        
    doc.close()
    normalized_text = normalize_text(full_text)
    return normalized_text, ocr_used

# --- CHUNKING STRATEGIES ---

def chunk_fixed_size(text, source, chunk_size=500, overlap=50):
    """Chiến lược cắt theo độ dài cố định."""
    chunks = []
    start = 0
    chunk_id = 1
    text_len = len(text)
    
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk_text = text[start:end]
        chunks.append({
            "chunk_id": f"{source}_fixed_{chunk_id}",
            "strategy": "fixed-size",
            "source": source,
            "page_start": 1, # Demo: Để 1 do chưa map lại vị trí trang chính xác với LlamaParse
            "page_end": 1,
            "text": chunk_text,
            "metadata": {}
        })
        start += (chunk_size - overlap)
        chunk_id += 1
    return chunks

def chunk_semantic(text, source):
    """Chiến lược ngữ nghĩa cơ bản: cắt theo ranh giới đoạn văn (cách dòng \n\n)."""
    paragraphs = re.split(r'\n\s*\n', text)
    chunks = []
    chunk_id = 1
    
    for p in paragraphs:
        p = p.strip()
        if len(p) > 10: # Bỏ qua các đoạn quá ngắn hoặc rỗng
            chunks.append({
                "chunk_id": f"{source}_semantic_{chunk_id}",
                "strategy": "semantic",
                "source": source,
                "page_start": 1,
                "page_end": 1,
                "text": p,
                "metadata": {}
            })
            chunk_id += 1
    return chunks

def chunk_hierarchical(text, source):
    """Chiến lược cấu trúc phân cấp: Chương -> Mục -> Điều."""
    chunks = []
    chunk_id = 1
    
    # Tìm tất cả các tiêu đề bằng regex (Chương, Mục, Điều)
    # Giả sử cấu trúc văn bản pháp luật VN
    pattern = r'^(Chương\s+[IVXLCDM]+|Mục\s+\d+|Điều\s+\d+\.)'
    lines = text.split('\n')
    
    current_chunk_text = []
    current_heading = "Unknown"
    
    for line in lines:
        match = re.match(pattern, line.strip(), re.IGNORECASE)
        if match:
            # Lưu chunk cũ nếu có
            if current_chunk_text:
                full_chunk = "\n".join(current_chunk_text).strip()
                if full_chunk:
                    chunks.append({
                        "chunk_id": f"{source}_hierarchical_{chunk_id}",
                        "strategy": "hierarchical",
                        "source": source,
                        "page_start": 1,
                        "page_end": 1,
                        "text": full_chunk,
                        "metadata": {"heading": current_heading}
                    })
                    chunk_id += 1
            current_chunk_text = [line]
            current_heading = match.group(1)
        else:
            current_chunk_text.append(line)
            
    # Lưu chunk cuối cùng
    if current_chunk_text:
        full_chunk = "\n".join(current_chunk_text).strip()
        if full_chunk:
            chunks.append({
                "chunk_id": f"{source}_hierarchical_{chunk_id}",
                "strategy": "hierarchical",
                "source": source,
                "page_start": 1,
                "page_end": 1,
                "text": full_chunk,
                "metadata": {"heading": current_heading}
            })
            
    if len(chunks) <= 1:
         logging.warning(f"File {source} không tìm thấy cấu trúc Chương/Điều rõ ràng, toàn bộ text thành 1 chunk.")
         
    return chunks

def print_stats(chunks, strategy_name):
    """In thống kê."""
    if not chunks:
        print(f"[{strategy_name}] Không có chunk nào.")
        return
        
    lengths = [len(c['text']) for c in chunks]
    print(f"--- Thống kê {strategy_name.upper()} ---")
    print(f"Số lượng chunks: {len(chunks)}")
    print(f"Độ dài ký tự (Min/Max/Avg): {min(lengths)} / {max(lengths)} / {int(sum(lengths)/len(lengths))}")

async def process_all(write_mode=False):
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    datademo_dir = os.path.join(base_dir, "datademo")
    output_raw_dir = os.path.join(base_dir, "output", "raw")
    output_chunks_dir = os.path.join(base_dir, "output", "chunks")
    
    if write_mode:
        os.makedirs(output_raw_dir, exist_ok=True)
        os.makedirs(output_chunks_dir, exist_ok=True)
        
    if not os.path.exists(datademo_dir):
        logging.error(f"Không tìm thấy thư mục {datademo_dir}")
        return

    pdf_files = [f for f in os.listdir(datademo_dir) if f.lower().endswith('.pdf')]
    
    for filename in pdf_files:
        file_path = os.path.join(datademo_dir, filename)
        logging.info(f"Đang xử lý: {filename}")
        
        try:
            # 1-4: Extract and Normalize
            text, ocr_used = await extract_text_from_pdf(file_path)
            
            # 5. Lưu raw
            if write_mode:
                raw_path = os.path.join(output_raw_dir, f"{filename}.txt")
                with open(raw_path, 'w', encoding='utf-8') as f:
                    f.write(text)
                logging.info(f"Đã lưu raw text vào {raw_path}")
                
            # 6. Chunking
            fixed_chunks = chunk_fixed_size(text, filename)
            semantic_chunks = chunk_semantic(text, filename)
            hierarchical_chunks = chunk_hierarchical(text, filename)
            
            print(f"\nBÁO CÁO CHO: {filename}")
            print_stats(fixed_chunks, "Fixed-size")
            print_stats(semantic_chunks, "Semantic")
            print_stats(hierarchical_chunks, "Hierarchical")
            
            print("\nVí dụ Metadata (Chunk đầu tiên của Semantic):")
            if semantic_chunks:
                demo_chunk = semantic_chunks[0].copy()
                demo_chunk['text'] = demo_chunk['text'][:100] + "..." # Rút gọn text khi in
                demo_chunk['metadata']['ocr_used'] = ocr_used
                demo_chunk['metadata']['language'] = 'vi'
                print(json.dumps(demo_chunk, ensure_ascii=False, indent=2))
            
            if write_mode:
                 all_chunks = {
                     "fixed": fixed_chunks,
                     "semantic": semantic_chunks,
                     "hierarchical": hierarchical_chunks
                 }
                 chunk_path = os.path.join(output_chunks_dir, f"{filename}_chunks.json")
                 with open(chunk_path, 'w', encoding='utf-8') as f:
                     json.dump(all_chunks, f, ensure_ascii=False, indent=2)
                 logging.info(f"Đã lưu chunks vào {chunk_path}")
            print("="*50)
        except Exception as e:
            logging.error(f"Lỗi khi xử lý file {filename}: {e}")

def main():
    parser = argparse.ArgumentParser(description="Chạy luồng OCR và Chunking cho PDF")
    parser.add_argument("--write", action="store_true", help="Lưu output vào thư mục storage")
    args = parser.parse_args()
    
    if not args.write:
        logging.info("Chạy ở chế độ DRY-RUN (không lưu file). Dùng --write để lưu.")
        
    asyncio.run(process_all(args.write))

if __name__ == "__main__":
    main()
