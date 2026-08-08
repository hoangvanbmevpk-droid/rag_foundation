# SPECIFICATION: RAG Foundation - Buổi 05 (OCR & Chunking)

## 1. Mục tiêu và Phạm vi (Scope)
Đọc, trích xuất văn bản từ tài liệu PDF tiếng Việt, chuẩn hóa văn bản và thực hiện thử nghiệm ba chiến lược chia nhỏ văn bản (chunking).
*   **KHÔNG** tạo embedding.
*   **KHÔNG** lưu vào Vector Database.
*   **KHÔNG** gọi mô hình ngôn ngữ lớn (LLM).
*   *Lưu ý:* Code được thiết kế ở mức demo đơn giản, rõ ràng, dễ hiểu, không phức tạp hóa vấn đề và đảm bảo không bỏ sót các yêu cầu dưới đây.

## 2. Dữ liệu Đầu vào (Input)
*   **Nguồn dữ liệu:** Các file PDF tiếng Việt (bao gồm cả dạng văn bản và scan) được đặt trong thư mục `datademo/`.
*   **Định dạng:** `.pdf`

## 3. Quản lý Môi trường & Bảo mật
*   Sử dụng các biến môi trường (như API Key của LlamaCloud) được định nghĩa trong file `src/.env`.
*   **Yêu cầu Bảo mật Tuyệt đối:** Quá trình chạy code, log, và xử lý **tuyệt đối không được phép in ra, log ra, hoặc đọc/lộ giá trị thật** của bất kỳ secret key nào trong file `.env`. Code chỉ được phép load để framework tự động sử dụng ngầm.

## 4. Xử lý Trích xuất và Chuẩn hóa (OCR & Processing)
*   Thực hiện nhận dạng/trích xuất văn bản (sẽ có kịch bản xử lý lỗi font, fallback sang OCR trong phần code chi tiết).
*   **Yêu cầu Chuẩn hóa:** Toàn bộ văn bản sau khi trích xuất phải được chuẩn hóa về bộ mã **Unicode NFC** (chuẩn Unicode dựng sẵn) để đảm bảo không bị lỗi font khi tìm kiếm tiếng Việt.
*   **Metadata Bắt buộc:** Mỗi tài liệu/trang sau khi trích xuất phải gắn kèm các metadata sau:
    *   `source`: Tên file gốc (VD: `TT_02_2023_NHNN.pdf`).
    *   `page`: Số trang chứa đoạn text.
    *   `ocr_used`: Cờ (boolean/string) đánh dấu text này được lấy ra trực tiếp hay phải qua hệ thống OCR.
    *   `language`: Ngôn ngữ (mặc định: `vi`).

## 5. Báo cáo Thử nghiệm Chunking (Chunking Strategies)
Phải có module/code minh họa và so sánh rõ ràng 3 chiến lược chunking sau:

1.  **Fixed-size (Kích thước cố định):**
    *   Chia văn bản bằng cách cắt theo một số lượng ký tự hoặc token cố định.
    *   Có sử dụng cơ chế chồng lấp (overlap) giữa các chunk để giữ ngữ cảnh.
2.  **Semantic (Ngữ nghĩa cơ bản):**
    *   Chia văn bản ưu tiên dựa trên các ranh giới tự nhiên của đoạn văn.
    *   Nhận diện các điểm ngắt thường gặp như: dấu ngắt câu, kết đoạn (newline), hoặc các đoạn cách dòng.
3.  **Hierarchical (Phân cấp cấu trúc):**
    *   Chia văn bản theo cấu trúc phân cấp đặc thù của văn bản pháp luật/tài liệu cấu trúc.
    *   Mỗi "Chương" → "Mục" → "Điều/Khoản" → "Điểm" sẽ đóng vai trò là mốc bắt đầu của một chunk mới. Các chunk con có thể giữ tham chiếu (metadata) lên mục cha của nó.

## 6. Đầu ra mong đợi (Output)
*   Text đã xử lý sạch sẽ, chuẩn Unicode NFC.
*   Danh sách các Chunks kèm theo Metadata chi tiết.
*   Báo cáo/kết quả log so sánh kích thước và nội dung của 3 loại Chunking trên cùng một file PDF đầu vào.
