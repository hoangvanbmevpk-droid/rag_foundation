import sys

if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

def check_package(package_name, import_name):
    try:
        __import__(import_name)
        print(f"{package_name:<15} | PASS")
        return True
    except ImportError:
        print(f"{package_name:<15} | FAIL")
        return False

def main():
    print("Kiểm tra môi trường Python cho OCR và RAG...")
    print(f"Phiên bản Python: {sys.version.split()[0]}\n")
    print(f"{'Công cụ':<15} | Trạng thái")
    print("-" * 27)
    
    packages = [
        ("PyMuPDF", "fitz"),
        ("Pillow", "PIL"),
        ("Llama_cloud", "llama_cloud"),
        ("Pydantic", "pydantic"),
        ("Streamlit", "streamlit"),
        ("python-dotenv", "dotenv")
    ]
    
    all_pass = True
    for pkg, imp in packages:
        if not check_package(pkg, imp):
            all_pass = False
            
    print("-" * 27)
    if all_pass:
        print("Tất cả công cụ đã sẵn sàng.")
    else:
        print("Cảnh báo: Có một số thư viện bị thiếu (FAIL).")

if __name__ == "__main__":
    main()
