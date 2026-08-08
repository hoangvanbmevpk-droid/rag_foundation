import os
import json
import sqlite3
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

# Chỉ try/except import google-genai để tránh crash nếu máy chưa cài
try:
    from google import genai
    from google.genai import types
except ImportError:
    genai = None
    types = None

load_dotenv()

# Cấu hình biến môi trường và thư mục
JSON_DIR = "../buoi_05/output/chunks"
CHROMA_PATH = "storage/chroma"
LOCAL_DB_PATH = "storage/rag_local.db"

# 1. Khởi tạo ChromaDB (Lazy load để tránh lock file khi chạy đa tiến trình)
chroma_client = None
collection = None

def get_chroma():
    global chroma_client, collection
    if not chroma_client:
        os.makedirs("storage", exist_ok=True)
        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        collection = chroma_client.get_or_create_collection(name="rag_collection")
    return collection

# 2. Khởi tạo Gemini
api_key = os.getenv("GEMINI_API_KEY")
if api_key and api_key != "KEY CỦA BẠN" and "•" not in api_key and genai:
    ai_client = genai.Client(api_key=api_key)
else:
    ai_client = None

# Hàm lấy kết nối Database (Postgres hoặc SQLite)
def get_db():
    try:
        import psycopg
        conn = psycopg.connect(
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=os.getenv("POSTGRES_PORT", "5432"),
            user=os.getenv("POSTGRES_USER", "postgres"),
            password=os.getenv("POSTGRES_PASSWORD", ""),
            dbname=os.getenv("POSTGRES_DB", "rag_db")
        )
        return conn, "postgres"
    except Exception:
        # Fallback lưu ra disk local nếu Postgres lỗi
        conn = sqlite3.connect(LOCAL_DB_PATH)
        return conn, "sqlite"

# Hàm khởi tạo bảng lưu trữ text
def init_table(conn, db_type):
    cur = conn.cursor()
    if db_type == "postgres":
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id VARCHAR PRIMARY KEY,
                source VARCHAR,
                strategy VARCHAR,
                text TEXT
            )
        """)
        conn.commit()
    else:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                source TEXT,
                strategy TEXT,
                text TEXT
            )
        """)
        conn.commit()
    cur.close()

# Hàm tạo embedding bằng Gemini (384 chiều)
def get_embedding(text: str) -> list[float]:
    if not ai_client:
        return [0.0] * 384
    
    import time
    retries = 0
    max_retries = 3
    while retries < max_retries:
        try:
            # Sử dụng model gemini-embedding-2 theo yêu cầu
            print(f"Calling Gemini API for chunk (length {len(text)})...")
            response = ai_client.models.embed_content(
                model='gemini-embedding-2',
                contents=text,
                config=types.EmbedContentConfig(output_dimensionality=384)
            )
            print("API call successful.")
            return response.embeddings[0].values
        except Exception as e:
            err_msg = str(e)
            print(f"Embedding error: {err_msg}")
            if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                retries += 1
                time.sleep(32)  # Free tier cho phép 100 request/phút
            else:
                raise e
    print("Vượt quá giới hạn Retry hoặc hết Quota ngày, dùng Dummy Embedding.")
    return [0.0] * 384

def index():
    """Đọc JSON -> Embedding -> Lưu DB/Chroma."""
    if not os.path.exists(JSON_DIR):
        print("Thư mục JSON không tồn tại.")
        return

    conn, db_type = get_db()
    init_table(conn, db_type)
    cur = conn.cursor()
    
    count = 0
    for filename in os.listdir(JSON_DIR):
        if not filename.endswith("_chunks.json"):
            continue
            
        with open(os.path.join(JSON_DIR, filename), 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        for strategy, chunks in data.items():
            for chunk in chunks:
                chunk_id = chunk['chunk_id']
                source = chunk['source']
                text = chunk.get('text', '')
                
                # Bỏ qua chunk rỗng
                if not text.strip():
                    continue
                    
                # 1. Lưu text vào Relational DB (Postgres/SQLite)
                if db_type == "postgres":
                    cur.execute(
                        "INSERT INTO chunks (chunk_id, source, strategy, text) VALUES (%s, %s, %s, %s) ON CONFLICT (chunk_id) DO UPDATE SET text = EXCLUDED.text",
                        (chunk_id, source, strategy, text)
                    )
                else:
                    cur.execute(
                        "INSERT INTO chunks (chunk_id, source, strategy, text) VALUES (?, ?, ?, ?) ON CONFLICT (chunk_id) DO UPDATE SET text = excluded.text",
                        (chunk_id, source, strategy, text)
                    )
                
                # 2. Lưu Embedding vào ChromaDB
                emb = get_embedding(text)
                chroma_col = get_chroma()
                chroma_col.upsert(
                    ids=[chunk_id],
                    embeddings=[emb],
                    metadatas=[{"source": source, "strategy": strategy}]
                )
                
                count += 1
                conn.commit() # Lưu ngay sau mỗi chunk để update progress lập tức
                
    cur.close()
    conn.close()
    print(f"Index hoàn tất {count} chunks (Database: {db_type}).")

def ask(question: str, k: int = 3):
    """Tìm top-k chunk và trả lời câu hỏi bằng Gemini."""
    # 1. Nhúng câu hỏi
    q_emb = get_embedding(question)
    
    # 2. Tìm Top-K trong ChromaDB
    chroma_col = get_chroma()
    results = chroma_col.query(
        query_embeddings=[q_emb],
        n_results=k
    )
    
    retrieved_texts = []
    
    # 3. Lấy Text từ DB
    if results['ids'] and results['ids'][0]:
        conn, db_type = get_db()
        cur = conn.cursor()
        
        for chunk_id in results['ids'][0]:
            if db_type == "postgres":
                cur.execute("SELECT text FROM chunks WHERE chunk_id = %s", (chunk_id,))
            else:
                cur.execute("SELECT text FROM chunks WHERE chunk_id = ?", (chunk_id,))
            
            row = cur.fetchone()
            if row:
                retrieved_texts.append(row[0])
                
        cur.close()
        conn.close()
        
    context_str = "\n\n---\n\n".join(retrieved_texts)
    
    if not ai_client:
        answer = "[CHẾ ĐỘ KHÔNG CÓ LLM - CHỈ TRẢ VỀ RETRIEVAL]"
    else:
        prompt = f"Dựa vào thông tin sau:\n{context_str}\n\nHãy trả lời câu hỏi: {question}"
        try:
            response = ai_client.models.generate_content(
                model='gemini-flash-lite-latest',
                contents=prompt
            )
            answer = response.text
        except Exception as e:
            answer = f"Lỗi khi gọi LLM: {str(e)}"
            
    return context_str, answer

def status():
    """Lấy số lượng document và chunk hiện có trong DB."""
    conn, db_type = get_db()
    cur = conn.cursor()
    
    try:
        if db_type == "postgres":
            cur.execute("SELECT COUNT(DISTINCT source) FROM chunks")
            doc_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM chunks")
            chunk_count = cur.fetchone()[0]
        else:
            cur.execute("SELECT COUNT(DISTINCT source) FROM chunks")
            doc_count = cur.fetchone()[0]
            cur.execute("SELECT COUNT(*) FROM chunks")
            chunk_count = cur.fetchone()[0]
    except Exception:
        doc_count = 0
        chunk_count = 0
        
    cur.close()
    conn.close()
    
    return {
        "documents": doc_count,
        "chunks": chunk_count,
        "db": db_type
    }

if __name__ == "__main__":
    print(status())
