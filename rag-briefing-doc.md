# Kiến trúc Hệ thống RAG Đột phá cho Phân tích và Truy xuất Pháp luật Việt Nam

Báo cáo này cung cấp cái nhìn toàn diện về một kiến trúc hệ thống Sinh văn bản Tăng cường Truy xuất (RAG) tiên tiến, được thiết kế chuyên biệt để giải quyết các thách thức đặc thù của hệ thống pháp luật Dân sự (Civil Law) tại Việt Nam. Hệ thống này kết hợp Đồ thị Tri thức (GraphRAG), Truy xuất Hỗn hợp Đa tầng và khung đánh giá dựa trên dữ liệu tổng hợp để đảm bảo tính chính xác tuyệt đối và loại bỏ hiện tượng "ảo giác" của các mô hình ngôn ngữ lớn (LLM).

## Tóm lược Điều hành (Executive Summary)

Sự phụ thuộc đơn thuần vào các mô hình ngôn ngữ lớn (LLM) trong lĩnh vực pháp lý đối mặt với rủi ro nghiêm trọng từ hiện tượng "ảo giác" (hallucination). Để giải quyết vấn đề này, một hệ thống RAG đột phá đã được phát triển, tập trung vào việc bảo toàn cấu trúc phân cấp và mối liên hệ logic của văn bản pháp luật Việt Nam.

Hệ thống sử dụng tập dữ liệu mã nguồn mở quy mô lớn `th1nhng0/vietnamese-legal-documents` làm nền tảng. Các đổi mới cốt lõi bao gồm:
*   **Lập chỉ mục Phân cấp (Hierarchical Indexing):** Thay thế việc chia nhỏ văn bản tĩnh bằng cách gắn siêu dữ liệu phả hệ (Phần, Chương, Điều, Khoản, Điểm).
*   **Temporal GraphRAG:** Sử dụng Đồ thị Tri thức để quản lý các thay đổi theo thời gian như sửa đổi, bổ sung và bãi bỏ văn bản.
*   **Truy xuất Hỗn hợp Đa giai đoạn:** Kết hợp thuật toán BM25 (truy xuất từ vựng) và BGE-M3 (truy xuất ngữ nghĩa) cùng bước xếp hạng lại (Re-ranking) bằng Cross-Encoder.
*   **Đánh giá Thực chứng:** Sử dụng dữ liệu tổng hợp (Synthetic Data) và thư viện `ranx` để lượng hóa hiệu năng qua các thang đo IR chuẩn quốc tế (NDCG, MRR, Recall, Hit Rate).

## Phân tích Chi tiết các Chủ đề Cốt lõi

### 1. Quản trị Ngữ liệu và Thách thức Tiền xử lý
Nền tảng của hệ thống là bộ dữ liệu từ Cổng thông tin điện tử pháp điển quốc gia (vbpl.vn). Việc xử lý dữ liệu này đòi hỏi sự chính xác kỹ thuật cao để không làm mất đi các giá trị pháp lý.

**Cấu hình Dữ liệu Tiêu chuẩn:**

| Cấu hình (Config) | Khối lượng (Số dòng) | Chức năng chính |
| :--- | :--- | :--- |
| **metadata** | 153,420 | Lưu trữ 16 trường siêu dữ liệu (ID, cơ quan ban hành, tình trạng hiệu lực...). |
| **content** | 178,665 | Nội dung toàn văn định dạng HTML thô, bảo toàn cấu trúc gốc. |
| **relationships** | 897,890 | Ma trận các mối liên hệ pháp lý (căn cứ, sửa đổi, thay thế). |
| **legacy** | ~518,000 | Dữ liệu lịch sử phục vụ đối chiếu. |

**Giải pháp Kỹ thuật:** Thay vì sử dụng Biểu thức chính quy (Regex) dễ gây lỗi khi xử lý HTML lồng nhau và tiếng Việt có dấu, hệ thống triển khai **Trình phân tích cú pháp dạng cây cấu trúc tĩnh (AST Parser)**. Cách tiếp cận này bảo toàn nguyên vẹn các bảng biểu, phụ lục và các liên kết viện dẫn phức tạp.

### 2. Chiến lược Lập chỉ mục Phân cấp (Hierarchical Indexing)
Các hệ thống RAG cơ bản thường thất bại vì chia cắt văn bản một cách cơ học (Naive Chunking). Hệ thống mới triển khai mô hình phân tách ngữ nghĩa hướng cấu trúc:
*   **Gắn ngữ cảnh động:** Mỗi khối dữ liệu (chunk) được gắn kèm chuỗi cây thứ bậc (ví dụ: Nghị định > Chương > Điều > Khoản > Điểm).
*   **Triệt tiêu nhiễu:** Việc gắn siêu dữ liệu giúp phân biệt các thuật ngữ giống nhau nhưng thuộc các lĩnh vực luật học khác nhau (ví dụ: "thời hiệu" trong Luật Dân sự vs. Luật Thương mại).

### 3. Mô hình Temporal GraphRAG và Suy luận Logic
Để xử lý các truy vấn có điều kiện phủ định (NOT) hoặc đa bối cảnh mà tìm kiếm vector truyền thống không thể thực hiện, hệ thống xây dựng Đồ thị Thuộc tính (Property Graph) trên Neo4j:
*   **Nút Hành động (Action Nodes):** Mô hình hóa các sự kiện pháp lý như "Sửa đổi", "Bãi bỏ".
*   **Truy xuất Định tuyến Nhận thức Thời gian:** Khi một điều luật bị bãi bỏ, đồ thị sẽ tự động ngắt đường dẫn và chuyển hướng người dùng đến văn bản thay thế hiện hành, ngăn chặn việc cung cấp thông tin đã hết hiệu lực.

### 4. Đường ống Truy xuất Hỗn hợp Đa chiều
Hệ thống sử dụng quy trình hai giai đoạn để đạt được sự cân bằng giữa tốc độ và độ chính xác:
*   **Giai đoạn 1 (Hybrid Retrieval):** Kết hợp **BM25** (để bắt chính xác số hiệu văn bản/từ khóa) và **BGE-M3** (với cửa sổ ngữ cảnh lên tới 8192 tokens để hiểu ý nghĩa sâu). Sử dụng kỹ thuật **Semi-Hard Negative Mining** khi huấn luyện để giúp mô hình phân biệt được các điều luật có từ ngữ tương tự nhưng nội dung khác nhau.
*   **Giai đoạn 2 (Re-ranking):** Sử dụng **Cross-Encoder** để so khớp tương tác chéo giữa câu hỏi và tài liệu, đảm bảo những kết quả phù hợp nhất được đưa lên Top-10.

### 5. Khung Đánh giá Hiệu năng Toán học
Hiệu năng hệ thống được lượng giá khắt khe thông qua việc tạo dữ liệu tổng hợp (Synthetic Data Generation) và các thang đo toán học:

| Thang đo (Metric) | Ý nghĩa trong Truy xuất Pháp luật |
| :--- | :--- |
| **Hit Rate@10** | Đảm bảo điều luật đúng phải xuất hiện trong 10 kết quả đầu tiên. |
| **MRR@10** | Ưu tiên các hệ thống đẩy điều luật quan trọng nhất lên vị trí số 1. |
| **Recall@10** | Khả năng thu gom đầy đủ các điều luật liên quan trong các vụ án phức tạp. |
| **NDCG@10** | Thang đo toàn diện nhất, đánh giá thứ tự sắp xếp dựa trên mức độ quan trọng. |

Hệ thống tích hợp thư viện **ranx** kết hợp với **Numba** để tăng tốc tính toán các chỉ số này lên tốc độ máy mã, cho phép thử nghiệm A/B liên tục mà không gây trễ hệ thống.

## Các Trích dẫn Quan trọng

> "Trong một lĩnh vực mà sự sai lệch của một từ ngữ có thể dẫn đến hậu quả pháp lý nghiêm trọng, sự phụ thuộc đơn thuần vào LLM là một rủi ro không thể chấp nhận được."

> "Ngôn ngữ HTML cho phép mức độ lồng ghép thẻ vô hạn... việc lạm dụng Regex để xóa thẻ HTML thường dẫn đến việc làm hỏng các bảng biểu phụ lục phức tạp hoặc cắt xén nhầm nội dung."

> "Truy xuất một điều khoản 'đã hết hiệu lực' để đưa cho LLM sinh câu trả lời là một lỗi chết người."

> "Đồ thị Tri thức biến hệ thống từ một cỗ máy tìm từ khóa thành một cỗ máy có khả năng suy luận đa bước (multi-hop reasoning)."

## Thông tin Hành động (Actionable Insights)

1.  **Chuyển đổi Phương pháp Parsing:** Ngừng sử dụng Regex cho các văn bản pháp luật phức tạp; thay thế bằng **Abstract Syntax Tree (AST) Parser** để bảo toàn cấu trúc bảng biểu và phân cấp.
2.  **Áp dụng Hierarchical Chunking:** Khi lập chỉ mục, bắt buộc phải nội suy (interpolate) thông tin về Chương/Điều/Khoản vào từng chunk dữ liệu để duy trì ngữ cảnh cho LLM.
3.  **Triển khai Hybrid Search với Alpha-Fusion:** Sử dụng trọng số $\alpha$ từ **0.6 đến 0.8** cho Dense Search (BGE-M3) để tối ưu hóa sự kết hợp giữa tìm kiếm ngữ nghĩa và tìm kiếm từ khóa chính xác (BM25).
4.  **Sử dụng Action Nodes cho Tính thời gian:** Xây dựng các nút "Sửa đổi" và "Bãi bỏ" trong đồ thị tri thức để quản lý tình trạng hiệu lực của văn bản theo thời gian thực.
5.  **Tự động hóa Đánh giá:** Triển khai quy trình **Synthetic Data Generation (SDG)** để tạo bộ câu hỏi-đáp mẫu từ dữ liệu thô, phục vụ việc kiểm thử hệ thống liên tục mà không cần chuyên gia pháp lý can thiệp thủ công ở mọi giai đoạn.
6.  **Tối ưu hóa Reranking:** Chỉ sử dụng Cross-Encoder ở giai đoạn cuối (xếp hạng lại Top-100 xuống Top-10) để đảm bảo độ chính xác tối đa mà vẫn duy trì được độ trễ thấp cho người dùng cuối.