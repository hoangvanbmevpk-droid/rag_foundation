import os
import sys
import importlib
import socket

# 1. Quản lý file .env
env_file = ".env"
env_example = ".env.example"

# Nếu chưa có .env, copy từ .env.example (hoặc tạo mới)
if not os.path.exists(env_file):
    if os.path.exists(env_example):
        with open(env_example, "r", encoding="utf-8") as f_in, open(env_file, "w", encoding="utf-8") as f_out:
            f_out.write(f_in.read())
    else:
        with open(env_file, "w", encoding="utf-8") as f_out:
            f_out.write("")

# Đọc nội dung .env hiện tại
with open(env_file, "r", encoding="utf-8") as f:
    env_content = f.read()

required_vars = {
    "GEMINI_API_KEY": "",
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_DB": "rag_db",
    "POSTGRES_USER": "postgres",
    "POSTGRES_PASSWORD": ""
}

# Tự động thêm nếu thiếu, KHÔNG ghi đè giá trị cũ
with open(env_file, "a", encoding="utf-8") as f:
    for k, v in required_vars.items():
        if f"{k}=" not in env_content:
            f.write(f"\n{k}={v}")

from dotenv import load_dotenv
load_dotenv(env_file)

print("="*50)
print("BÁO CÁO MÔI TRƯỜNG - BUỔI 6".center(50))
print("="*50)

print(f"\n[Python Interpreter]")
print(f"-> {sys.executable}")

# 2. Kiểm tra Package
print("\n[Trạng thái Import Package]")
packages = {
    "streamlit": "streamlit",
    "google-genai": "google.genai",
    "chromadb": "chromadb",
    "psycopg": "psycopg",
    "python-dotenv": "dotenv"
}
for name, pkg in packages.items():
    try:
        importlib.import_module(pkg)
        print(f"✅ {name:<15} : PASS")
    except ImportError:
        print(f"❌ {name:<15} : FAIL")

# 3. Kiểm tra ChromaDB
print("\n[Trạng thái ChromaDB]")
def check_port(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) == 0

if check_port("localhost", 8000):
    print("-> Server (Phát hiện đang chạy trên localhost:8000)")
else:
    print("-> Embedded Local (Sẽ lưu dữ liệu tại storage/chroma/)")

# 4. Kiểm tra PostgreSQL
print("\n[Trạng thái PostgreSQL]")
pg_host = os.getenv("POSTGRES_HOST", "localhost")
pg_port = os.getenv("POSTGRES_PORT", "5432")
pg_user = os.getenv("POSTGRES_USER", "postgres")
pg_password = os.getenv("POSTGRES_PASSWORD", "")

try:
    import psycopg
    # Thử kết nối vào db mặc định 'postgres'
    conn = psycopg.connect(
        host=pg_host,
        port=pg_port,
        user=pg_user,
        password=pg_password,
        dbname="postgres",
        autocommit=True
    )
    print("-> PostgreSQL: Đã được cài đặt và đang hoạt động.")
    
    # Kiểm tra database rag_db
    cur = conn.cursor()
    cur.execute("SELECT 1 FROM pg_database WHERE datname='rag_db'")
    exists = cur.fetchone()
    if not exists:
        print("-> Database rag_db: CHƯA TỒN TẠI. Đang tự động tạo...")
        cur.execute("CREATE DATABASE rag_db")
        print("-> Database rag_db: ĐÃ TẠO THÀNH CÔNG.")
    else:
        print("-> Database rag_db: ĐÃ TỒN TẠI (Sẵn sàng).")
    conn.close()
    
    print("\n[Hành động người dùng cần thực hiện]")
    print("-> Hệ thống đã hoàn toàn sẵn sàng. Không cần thao tác gì thêm đối với môi trường.")
    
except Exception as e:
    err_str = str(e)
    if "password authentication failed" in err_str:
        print("-> PostgreSQL: Đã cài đặt nhưng kết nối bị từ chối (Sai mật khẩu).")
        print("\n[Hành động người dùng cần thực hiện]")
        print("1. Hãy mở file .env trong thư mục buoi_06.")
        print("2. Điền đúng mật khẩu của bạn vào biến POSTGRES_PASSWORD.")
        print("3. Chạy lại script này để kiểm tra.")
    elif "could not connect to server" in err_str or "connection refused" in err_str.lower():
        print("-> PostgreSQL: Chưa được cài đặt hoặc chưa khởi động.")
        print("\n[Hành động người dùng cần thực hiện]")
        print("1. Tải PostgreSQL từ trang chính thức: https://www.postgresql.org/download/")
        print("2. Tiến hành cài đặt.")
        print("3. QUAN TRỌNG: Ghi nhớ mật khẩu của user 'postgres' khi cài đặt.")
        print("4. Mở file .env và điền mật khẩu đó vào POSTGRES_PASSWORD.")
        print("5. Chạy lại script này để kiểm tra.")
    else:
        print(f"-> Lỗi chưa xác định khi kết nối DB: {err_str}")
        print("\n[Hành động người dùng cần thực hiện]")
        print("1. Vui lòng kiểm tra lại dịch vụ PostgreSQL hoặc các thông số trong file .env.")
