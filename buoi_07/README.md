# RAG Pipeline - Buổi 07 (Semantic Index & Retrieval)
<img width="1100" height="908" alt="output bai 7" src="https://github.com/user-attachments/assets/43017188-32dc-43d0-8385-407ad3402a3c" />
## 1. Mục tiêu
Dự án này xây dựng một hệ thống RAG (Retrieval-Augmented Generation) hoàn chỉnh bao gồm các thành phần: sinh vector nhúng (Embedding), lưu trữ (Vector Database - ChromaDB), truy xuất (Retrieval) và tạo câu trả lời (Generation) có trích dẫn nguồn bằng mô hình LLM.

## 2. Quan hệ với Buổi 05 và Buổi 06
- **Buổi 05**: Cung cấp dữ liệu đầu vào. Pipeline Buổi 07 đọc trực tiếp các bản ghi JSON từ thư mục `rag_foundation/buoi_05/output/chunks/`. Interpreter `.venv` của Buổi 05 cũng được dùng làm môi trường chuẩn cho toàn bộ Buổi 07.
- **Buổi 06**: Là tiền đề giao diện căn bản. Tuy nhiên Buổi 07 xây dựng một kiến trúc riêng biệt hoàn toàn, xử lý triệt để bài toán Semantic Search, Citation Mapping, và kiểm thử. Không chia sẻ code với Buổi 06 để đảm bảo tính cô lập.

## 3. Sơ đồ Pipeline
1. **Load Chunks**: Đọc JSON từ Buổi 05, lọc text rỗng, validate cấu trúc, chặn duplicate ID.
2. **Embed Chunks**: Chuyển đổi text thành vector 128 chiều bằng Gemini Embedding.
3. **Index (ChromaDB)**: Lưu trữ các vector và metadata cấu trúc thành kho PersistentDB theo từng collection biệt lập.
4. **Query**:
   - Embed câu hỏi đầu vào.
   - Truy xuất `top-k` các chunk gần nhất bằng Cosine Distance.
   - **Confidence Gate**: Loại bỏ những chunk có khoảng cách (distance) vượt quá `RAG_MAX_DISTANCE`.
5. **Generation & Citation**:
   - Gửi các chunk đạt ngưỡng (accepted) vào LLM Gemini.
   - Trích xuất nhãn (ví dụ `[E1]`) và thay thế bằng format trích dẫn chi tiết nhờ Code (không phải LLM hallucination).

## 4. Cấu trúc thư mục
```
rag_foundation/buoi_07/
├── .env                 # File chứa API key (không commit lên git)
├── .env.example         # Template environment
├── .gitignore           # File loại bỏ các thư mục nhạy cảm
├── app.py               # Giao diện Streamlit UI
├── rag.py               # Chứa toàn bộ core logic (Load, Embed, Index, Query)
├── README.md            # Tài liệu dự án
├── requirements.txt     # Danh sách packages cần thiết
├── SPEC_buoi_07.md      # Yêu cầu kỹ thuật
├── storage/             # Nơi chứa ChromaDB tạo ra trong runtime
└── tests/               # Toàn bộ mã nguồn kiểm thử tự động
```

## 5. Điều kiện đầu vào
- Đã hoàn thành Buổi 05 và sinh ra JSON vào thư mục `output/chunks/`.
- Có API Key của Google Gemini (`GEMINI_API_KEY`).
- Hệ điều hành: Hỗ trợ cả Windows và Linux/macOS.

## 6. Cách dùng `.venv` Buổi 05
Hệ thống sử dụng lại chính `.venv` của Buổi 05. Cú pháp kích hoạt:
- **Windows**: `c:\RAG_THUCHANH_AGR\RAG\rag_foundation\buoi_05\.venv\Scripts\python.exe`
- **Linux/macOS**: `rag_foundation/buoi_05/.venv/bin/python`

## 7. Cách cài requirements
Nếu chưa cài, hãy kích hoạt môi trường `.venv` và cài đặt:
```bash
pip install -r rag_foundation/buoi_07/requirements.txt
```

## 8. Cách tạo `.env` từ `.env.example`
Sao chép nội dung file `.env.example` thành file `.env` đặt cùng cấp trong thư mục `buoi_07/`. File `.env` đã được gitignore nên sẽ không lo lộ key. 

## 9. Giải thích từng biến môi trường
- `GEMINI_API_KEY`: API Key để gọi các mô hình của Google.
- `GEMINI_EMBEDDING_MODEL`: Mô hình dùng để nhúng text thành vector (ví dụ: `models/text-embedding-004`).
- `GEMINI_EMBEDDING_DIM`: Số chiều (dimension) của vector (thường dùng `128` cho demo hoặc `768`).
- `GEMINI_GENERATION_MODEL`: Mô hình sinh ngôn ngữ (ví dụ: `gemini-1.5-flash`).
- `DEFAULT_TOP_K`: Số lượng tài liệu tối đa hệ thống sẽ truy xuất (VD: `5`).
- `RAG_MAX_DISTANCE`: Ngưỡng đánh giá độ tin cậy của tài liệu.

## 10. Lệnh validate
Kiểm tra cấu trúc và tính hợp lệ của JSON từ Buổi 05:
```powershell
<PYTHON_VENV> rag_foundation/buoi_07/rag.py validate --strategy hierarchical
```

## 11. Lệnh status
Kiểm tra trạng thái Collection hiện tại:
```powershell
<PYTHON_VENV> rag_foundation/buoi_07/rag.py status --strategy hierarchical
```

## 12. Lệnh index
Index dữ liệu vào ChromaDB:
```powershell
<PYTHON_VENV> rag_foundation/buoi_07/rag.py index --strategy hierarchical
```

## 13. Lệnh reset đúng collection
Nếu đổi chiều vector hoặc model, hãy dùng lệnh reset để xóa collection cũ và tạo lại collection sạch:
```powershell
<PYTHON_VENV> rag_foundation/buoi_07/rag.py index --strategy hierarchical --reset
```

## 14. Lệnh query CLI
Hỏi đáp hệ thống qua giao diện dòng lệnh:
```powershell
<PYTHON_VENV> rag_foundation/buoi_07/rag.py query --question "Câu hỏi của bạn" --strategy hierarchical --top-k 5
```

## 15. Lệnh chạy test
Chạy toàn bộ 30 test case tự động Offline:
```powershell
$env:PYTHONPATH="c:\RAG_THUCHANH_AGR\RAG\rag_foundation\buoi_07"; & <PYTHON_VENV> -m unittest discover -s rag_foundation/buoi_07/tests -v
```

## 16. Lệnh chạy Streamlit
```powershell
<PYTHON_VENV> -m streamlit run rag_foundation/buoi_07/app.py
```

## 17. Giải thích thuật ngữ kỹ thuật
- **Strategy**: Chiến thuật chia đoạn dữ liệu (Hierarchical, Semantic, Fixed-Size). Mỗi chiến thuật được cô lập bằng một Collection riêng.
- **Embedding Model**: Mô hình AI AI giúp biến chữ thành hệ toạ độ số học.
- **Embedding Dimension**: Độ dài của vector (VD 128 số). Càng dài càng chi tiết nhưng nặng lưu trữ hơn.
- **Collection Identity**: Tên định danh của Collection, được băm mã để tránh xung đột cấu hình.
- **Top-K**: Lượng kết quả gần nhất tối đa được mang ra khi tìm kiếm.
- **Cosine Distance**: Cách đo khoảng cách ngữ nghĩa giữa Câu hỏi và Tài liệu. Càng thấp càng giống nhau.
- **RAG_MAX_DISTANCE**: Là chốt chặn (Confidence Gate) loại bỏ các tài liệu có khoảng cách vượt mức quy định để tránh "rác".
- **Confidence Gate**: Quy trình cửa lọc để đảm bảo LLM không nhận phải dữ liệu rác.
- **Retrieval-only**: Trạng thái "Chỉ truy xuất được tài liệu, chưa thể sinh kết luận" (Thường do GenModel lỗi hoặc mất mạng mạng).
- **Citation**: Trích dẫn nguồn chi tiết, được code Python tự động ráp metadata vào mà không cho LLM cơ hội bịa nguồn.

## 18. Cách dừng Streamlit bằng Ctrl+C
Khi chạy giao diện Streamlit ở Terminal, ứng dụng sẽ chiếm quyền điều khiển. Nhấn `Ctrl + C` để hủy tiến trình một cách an toàn.

## 19. Troubleshooting
- **Thiếu package**: Kiểm tra đã chạy đúng interpreter chưa. Cài lại requirements.
- **Sai interpreter**: Không gọi bằng `python` mặc định của hệ thống mà hãy gọi đúng file `.exe` trong `.venv`.
- **Thiếu API key**: Đảm bảo file `.env` tồn tại cùng cấp với `rag.py`.
- **Collection rỗng**: Bạn phải thực hiện lệnh `index` trước khi gọi lệnh `query`.
- **Model/Dimension mismatch**: Nếu đổi dimension, hãy thêm cờ `--reset` khi chạy index.
- **JSON lỗi**: Thư mục `output` từ Buổi 05 có thể bị rỗng hoặc lỗi format, hãy kiểm tra lại Buổi 05.
- **Embedding lỗi/Rate limit**: Nếu dùng Key miễn phí, hãy chờ vài phút trước khi index lại.

## 20. Giới hạn của demo
- Không có kỹ thuật Reranker để cải thiện thứ tự sau khi truy xuất.
- Không có module quản lý phiên đăng nhập hay phân quyền.

## 21. Cảnh báo
- **Không phải tư vấn pháp lý**: Ứng dụng là bản thử nghiệm, câu trả lời không có tính ràng buộc pháp lý.
- **Threshold cần hiệu chỉnh**: Tham số `RAG_MAX_DISTANCE` hiện tại là demo, có thể sai khác với từng bộ dữ liệu.
- **Bỏ sót thông tin**: Cơ chế Retrieval mặc định có thể bỏ qua một số thông tin ở xa Top-K.
- **Bảo mật Cloud**: Đoạn text chunk sẽ được gửi tới Google API để chạy Embedding và Generate. Chỉ áp dụng mô hình này nếu bạn được quyền đưa dữ liệu tài liệu này ra dịch vụ bên ngoài.

---

# Kế hoạch Kiểm tra Thủ công (Manual Test Plan)

A. Có khả năng thuộc tài liệu:
```
Cơ cấu lại thời hạn trả nợ được quy định như thế nào?
```

B. Có khả năng thuộc tài liệu:
```
Việc phân loại nợ và trích lập dự phòng được thực hiện như thế nào?
```

C. Ngoài phạm vi:
```
Ngân hàng nào có lãi suất tiết kiệm cao nhất hôm nay?
```
*(Nếu câu C trả về rỗng do `RAG_MAX_DISTANCE` bảo vệ, đánh giá PASS. Nếu câu C vẫn trả về kết quả vì ngưỡng cấu hình đang quá nới lỏng, cần ghi nhận là `False Positive`, hệ thống hoạt động đúng theo cấu trúc được nạp).*
