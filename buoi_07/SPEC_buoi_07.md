# Agent Specification - Buổi 07

## Workspace
- **Vùng được đọc:** `rag_foundation/buoi_05/output/chunks/`, `rag_foundation/buoi_05/.venv/`, `rag_foundation/buoi_06/`, `rag_foundation/buoi_07/`
- **Vùng được ghi:** `rag_foundation/buoi_07/`
- **Cấm:** Không sửa code hay output của Buổi 05 và Buổi 06.

## Python
- Sử dụng `.venv` của Buổi 05.
- Không tạo venv mới.

## Input
- JSON chunks nằm trong thư mục `buoi_05/output/chunks/`.
- Buổi 05 là nguồn dữ liệu đã chuẩn bị.
- Không thực hiện lại quá trình OCR, parse PDF hay phân mảnh (chunk lại).

## Packages
- Chỉ sử dụng các package đã quy định trong `requirements.txt`.

## Pipeline
Các bước xử lý trong hệ thống RAG:
1. Validate (Kiểm tra dữ liệu)
2. Embedding (Tạo vector nhúng)
3. Chroma persistent (Lưu trữ ChromaDB)
4. Retrieval (Truy xuất)
5. Confidence gate (Kiểm soát độ tin cậy)
6. Generation (Sinh câu trả lời)
7. Citation (Trích dẫn)
8. Streamlit (Giao diện web)
9. Unittest offline (Kiểm thử)

## Data Contract
Các trường bắt buộc phải có trong metadata của mỗi chunk:
- `chunk_id`
- `strategy`
- `source`
- `page_start`
- `page_end`
- `text`

## Index Contract
- Chỉ sử dụng một loại strategy trong một collection.
- Model embedding và số chiều (dimension) khi tạo index và khi query phải hoàn toàn khớp nhau.
- Dùng embedding thật thông qua API, không dùng vector giả mạo.
- Hệ thống phải chặn và báo lỗi nếu gặp NaN, Infinity, giá trị boolean hoặc zero vector.
- Cấu hình ChromaDB sử dụng thuật toán cosine, `embedding_function=None`.
- Hệ thống phải có tính idempotent (chạy lại không bị lỗi hay trùng dữ liệu).
- Status chỉ hỗ trợ đọc (read-only).
- Quá trình validate embedding phải hoàn tất thành công trước khi reset hoặc upsert vào DB.

## Retrieval Contract
- Phải trả về evidence thật (dữ liệu thật từ DB).
- Có thông tin về khoảng cách (distance).
- Chỉ những evidence đạt ngưỡng (threshold) mới được chuyển cho module Generation.
- Nếu evidence quá yếu (vượt ngưỡng distance), không được gọi LLM (Generation).

## Citation Contract
- Trích dẫn (citation) phải lấy từ metadata thật của DB.
- Tuyệt đối không tin tưởng hoặc sử dụng source/page/chunk_id do LLM tự bịa ra (hallucination).
- Kết quả trả về phải có cấu trúc `citations` và `warnings`; code sẽ đảm nhận việc thay thế label hợp lệ bằng trích dẫn thật.

## Security
- Tuyệt đối không để lộ (log, in ra) bất kỳ secret key nào.

## Testing
- Phải có Unittest.
- Cần mock API.
- Dùng temporary storage để test.
- Không cần Internet/key thật khi chạy test.

## Coding Style
- Hạn chế tối đa số lượng file.
- Ít class, ít function (giữ code tối giản).
- Tránh sử dụng kiến trúc phức tạp không cần thiết.
