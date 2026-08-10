# Specification Buổi 09: Hierarchical & Multi-Query RAG

## 1. Mục tiêu và khác biệt Buổi 08/09
Buổi 09 nâng cấp từ Advanced RAG lên Hierarchical RAG. Giải quyết vấn đề văn bản pháp luật quá dài, các điểm/khoản cần tham chiếu lên Điều (Article) hoặc Chương (Chapter) để giữ trọn vẹn ngữ cảnh pháp lý. Bên cạnh đó kết hợp sinh Multi-query để tăng khả năng bao phủ các biến thể câu hỏi.

## 2. Sơ đồ Kiến trúc
`Q0 + variants → per-query hybrid → cross-query RRF → child-to-parent → parent aggregation → parent rerank → generation`

## 3. Bốn Mode
- `single_flat`: Chỉ dùng Q0, retrieval trên flat chunk (tương đương Buổi 08).
- `multi_flat`: Q0 + Variants, retrieval trên flat chunk, fusion cross-query.
- `single_parent`: Chỉ dùng Q0, retrieval child -> map to parent -> rerank parent.
- `multi_parent`: Q0 + Variants -> per-query hybrid -> cross-query RRF -> map to parent -> rerank parent.

## 4. Schemas
- **QueryVariant**: Validator đảm bảo sinh ra List các câu hỏi variants.
- **Hierarchy Registry**: Bản đồ mapping child_id -> parent_id.
- **ParentDocument**: Chứa `parent_id`, `text` (nội dung tổng hợp), `children` (danh sách child).
- **MultiQueryChildHit / ParentCandidate**: Cấu trúc lưu trữ điểm số hợp nhất RRF cho Child và Parent.

## 5. Quy tắc & Công thức
- **Hierarchy Resolution**: Nếu child hit có điểm RRF cao, ánh xạ lên parent. Nếu cấu trúc thiếu metadata, raise cảnh báo Ambiguous.
- **Cross-query RRF**: `score = ORIGINAL_WEIGHT/(K+rank0) + sum(VARIANT_WEIGHT/(K+rank_v))`.
- **Parent Aggregation**: Parent score = sum of top `PARENT_SCORE_CHILD_LIMIT` child RRF scores.
- **Context Budget**: Bơm tối đa `TOTAL_CONTEXT_MAX_CHARS` vào LLM prompt.

## 6. Trạng thái & Lỗi
Không vỡ crash âm thầm. Trả về `ambiguous_hierarchy`, `context_overflow`, hoặc `generation_failed`.

## 7. Metrics
Dùng Recall@K, nDCG@K cho Retrieval. Đo lượng Token/Latency Overhead của Multi-Query.
(Chỉ lưu tại thư mục Buổi 09)
