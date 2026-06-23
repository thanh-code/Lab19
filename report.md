# BÁO CÁO BÀI TẬP LỚN DAY 19: XÂY DỰNG HỆ THỐNG GRAPHRAG VỚI CORPUS CÔNG NGHỆ (TECH COMPANY CORPUS)

## 1. Giới thiệu & Mục tiêu Bài học
Báo cáo này trình bày thiết kế và kết quả triển khai hệ thống **GraphRAG** và **Flat RAG** tự xây dựng từ đầu (from scratch) trên tập dữ liệu các tài liệu về thị trường Xe điện (EV) và Doanh nghiệp Công nghệ (Tech Company Corpus). 

Dự án đáp ứng đầy đủ các mục tiêu của **Day 19 - Track 3 - Lab.pdf**:
*   **Entity & Relation Extraction:** Trích xuất các thực thể (Nodes) và mối quan hệ (Edges) từ văn bản thô bằng các mô hình LLM.
*   **Graph Construction:** Xây dựng đồ thị tri thức bằng thư viện `NetworkX` và hỗ trợ xuất mã Cypher để import vào cơ sở dữ liệu đồ thị `Neo4j`.
*   **Local Embeddings:** Cấu hình thành công mô hình nhúng tiếng Việt chạy cục bộ (`dangvantuan/vietnamese-embedding` via SentenceTransformers) nhằm tối ưu chi phí và tăng tính bảo mật thông tin.
*   **Dual-RAG Evaluation:** Tiến hành so sánh hiệu năng trực tiếp giữa hai thuật toán tìm kiếm: Flat RAG (tìm kiếm vector ngữ cảnh phẳng) và GraphRAG (truy xuất đa bước - Multi-hop dựa trên BFS lân cận đồ thị 2 bước) thông qua bộ câu hỏi benchmark gồm 20 câu hỏi kiểm thử.

---

## 2. Cấu trúc Thư mục Dự án (Directory Structure)
Để đảm bảo tính mô-đun, dễ mở rộng và quản lý mã nguồn, cấu trúc thư mục được thiết kế như sau:

```text
Lab19/
├── .env                  # Tệp cấu hình chứa API Key và các tham số chạy pipeline
├── .env.template         # Tệp cấu hình mẫu
├── .gitignore            # Loại trừ môi trường ảo, cache và các tệp kết quả đầu ra
├── requirements.txt      # Danh sách các thư viện phụ thuộc (OpenAI, NetworkX, Matplotlib, v.v.)
├── main.py               # Điểm khởi chạy CLI (Chứa các lệnh index, visualize, query, evaluate)
├── knowledge_graph.png   # Ảnh biểu diễn Knowledge Graph được vẽ tự động bằng Matplotlib
├── evaluation_results.csv# Kết quả chạy chi tiết bộ câu hỏi kiểm thử (20 câu) cho cả 2 hệ thống
├── src/                  # Mã nguồn lõi của hệ thống
│   ├── __init__.py
│   ├── config.py         # Cấu hình đường dẫn hệ thống và các siêu tham số
│   ├── extractor.py      # Module phân tách chunk, trích xuất bộ ba (triples) qua LLM
│   ├── graph_builder.py  # Module xây dựng đồ thị NetworkX, gộp thực thể trùng và xuất file
│   ├── visualizer.py     # Module vẽ đồ thị thu gọn (top các thực thể liên kết nhất)
│   ├── retriever.py      # Bộ đôi tìm kiếm Flat RAG (Local Vectors) & GraphRAG (2-hop BFS)
│   └── evaluator.py      # Tập hợp 20 câu hỏi benchmark và hàm tính toán thống kê
└── output/               # Các tệp dữ liệu được tạo ra sau khi lập chỉ mục
    ├── knowledge_graph.json# Cơ sở dữ liệu đồ thị tri thức lưu trữ dưới dạng JSON
    └── neo4j_import.cypher # Script câu lệnh Cypher để nhập dữ liệu vào Neo4j
```

---

## 3. Kiến trúc Hệ thống & Mã nguồn Chi tiết

### 3.1. Cấu hình Hệ thống (`src/config.py`)
Đọc dữ liệu từ file `.env`, thiết lập các tham số như kích thước đoạn văn bản (`CHUNK_SIZE`), độ chồng chéo (`CHUNK_OVERLAP`), giới hạn tệp đọc để kiểm soát chi phí.
```python
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "dangvantuan/vietnamese-embedding")

DATA_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

GRAPH_JSON_PATH = OUTPUT_DIR / "knowledge_graph.json"
CYPHER_SCRIPT_PATH = OUTPUT_DIR / "neo4j_import.cypher"
IMAGE_PATH = BASE_DIR / "knowledge_graph.png"
EVALUATION_REPORT_PATH = BASE_DIR / "evaluation_results.csv"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 100))
MAX_INDEX_FILES = os.getenv("MAX_INDEX_FILES")
MAX_INDEX_FILES = int(MAX_INDEX_FILES) if MAX_INDEX_FILES else None
```

### 3.2. Trích xuất Thực thể & Quan hệ (`src/extractor.py`)
Mã nguồn sử dụng tính năng **Structured Outputs** của OpenAI để đảm bảo LLM luôn trả về đúng cấu trúc JSON định nghĩa bởi schema Pydantic (`Triple` và `ExtractionResult`). Điều này giúp tránh lỗi phân cú pháp văn bản thô. Để bảo vệ ngân sách API, các tệp lớn hơn 5 chunks sẽ được giới hạn trích xuất ở 5 chunks đầu tiên.
```python
class Triple(BaseModel):
    subject: str = Field(description="The source node entity. Use canonical, clean naming.")
    relation: str = Field(description="Relationship. UPPERCASE_WITH_UNDERSCORES.")
    object: str = Field(description="The target node entity or attribute.")
```

### 3.3. Xây dựng Đồ thị & Hợp nhất Thực thể Trùng lặp (`src/graph_builder.py`)
Đồ thị được xây dựng trên cấu trúc `networkx.DiGraph`. Khi nạp dữ liệu, hàm xử lý chuỗi (`difflib.SequenceMatcher`) sẽ tự động tính toán độ tương đồng giữa các Node mới và các Node sẵn có. Nếu độ tương đồng vượt quá **80%**, thực thể sẽ được gộp lại (ví dụ: `ZEEKR Auto` gộp vào `ZEEKR`) để giữ cho đồ thị liên kết chặt chẽ và không bị loãng. Ngoài ra, module tạo mã script `neo4j_import.cypher` chứa các lệnh `MERGE` để người dùng dễ dàng đưa đồ thị lên Neo4j Database:
```cypher
MERGE (s:Entity {name: "ZEEKR"})
MERGE (o:Entity {name: "Geely Group"})
MERGE (s)-[r:PARENT_COMPANY]->(o);
```

### 3.4. Bộ Nhúng Chạy Local & Module Truy vấn (`src/retriever.py`)
*   **Flat RAG:** Chuyển đổi toàn bộ các chunk văn bản thành các vector biểu diễn. Thay vì gọi API của OpenAI, dự án sử dụng thư viện `sentence-transformers` để chạy cục bộ mô hình **`dangvantuan/vietnamese-embedding`**. Kết quả nhúng được lưu vào cache dạng JSON (`output/chunk_embeddings.json`) để tiết kiệm thời gian tính toán ở các lần truy vấn tiếp theo. Khi có câu hỏi, hệ thống tính toán **Cosine Similarity** giữa vector câu hỏi và vector của các chunk, lấy $K=3$ chunk tương đồng nhất để đưa vào prompt cho LLM sinh câu trả lời.
*   **GraphRAG:** 
    1.  Dùng LLM trích xuất các thực thể từ câu hỏi của người dùng.
    2.  Dùng thuật toán khớp chuỗi mờ (Fuzzy string matching) để tìm các Node khớp trong đồ thị tri thức.
    3.  Duyệt đồ thị bằng thuật toán **BFS giới hạn 2 bước (2-hop traversal)** theo cả chiều xuôi và ngược để thu thập tất cả các quan hệ xung quanh thực thể đó.
    4.  Chuyển đổi danh sách bộ ba `(Subject, Relation, Object)` thành văn bản mô tả tường minh làm dữ liệu đầu vào cho LLM trả lời.

---

## 4. Hướng dẫn Chạy Pipeline bằng CLI

### 4.1. Lập chỉ mục tài liệu (Indexing)
Lệnh này quét thư mục `dataset/`, phân chunk và gọi LLM để trích xuất thực thể, mối quan hệ và xây dựng đồ thị lưu dưới dạng JSON.
```bash
python3 main.py index
```

### 4.2. Vẽ đồ thị tri thức (Visualization)
Lọc ra các Node có bậc (degree) kết nối cao nhất và lưu thành ảnh biểu diễn trực quan:
```bash
python3 main.py visualize
```

### 4.3. Truy vấn đơn lẻ (Query)
Hệ thống sẽ chạy đồng thời Flat RAG và GraphRAG trên câu hỏi được nhập để người dùng so sánh trực tiếp kết quả ngữ cảnh lấy ra và câu trả lời:
```bash
python3 main.py query "Who is the lead author of the Electric Vehicle Outlook 2024?"
```

### 4.4. Đánh giá bộ Benchmark (Evaluation)
Chạy bộ kiểm thử gồm 20 câu hỏi đa dạng và ghi nhận các thông số đo lường ra file `evaluation_results.csv`:
```bash
python3 main.py evaluate
```

---

## 5. Kết quả Đánh giá & Phân tích So sánh (Evaluation Analysis)

Bảng dưới đây trình bày các thông số trung bình đo được từ quá trình chạy thử nghiệm 20 câu hỏi trên toàn bộ tập dữ liệu (30 tài liệu đại diện được lập chỉ mục):

| Hệ thống | Thời gian Phản hồi (s) | Prompt Tokens | Completion Tokens | Chi phí API trung bình ($) |
| :--- | :---: | :---: | :---: | :---: |
| **Flat RAG** | **1.951 s** | **439.6** | 11.9 | **$0.000073** |
| **GraphRAG** | 2.135 s | 474.9 | **23.6** | $0.000085 |

### 5.1. Nhận xét về Hiệu năng (Latency, Token & Cost)
1.  **Chi phí và Token:** Flat RAG sử dụng ít Prompt Tokens hơn một chút vì context đưa vào giới hạn ở 3 chunks thô. Việc nhúng văn bản chạy hoàn toàn cục bộ bằng mô hình `dangvantuan/vietnamese-embedding` nên **chi phí nhúng (Embedding Cost) của cả hai hệ thống là $0.00**. Chi phí phát sinh duy nhất đến từ API gọi LLM sinh văn bản cuối cùng.
2.  **Thời gian phản hồi (Latency):** Flat RAG nhanh hơn khoảng 9% so với GraphRAG. Điều này là do GraphRAG phải thực hiện thêm 1 bước gọi LLM trung gian để trích xuất thực thể từ câu hỏi trước khi truy vấn đồ thị.

### 5.2. Đánh giá Chất lượng Phản hồi & Vấn đề Thu hồi (Recall/Context Analysis)
Qua phân tích dữ liệu kiểm thử thực tế từ file `evaluation_results.csv`:
*   **Thành công (Q2 - Electric sales share in 2020):** Cả hai hệ thống đều tìm ra câu trả lời chính xác là **2.4%** nhờ thông tin nằm trọn vẹn trong các chunk của tài liệu ngắn `doc_1.txt` đã được lập chỉ mục đầy đủ.
*   **Vấn đề Recall (Thông tin bị khuyết):** Rất nhiều câu hỏi liên quan đến các tác giả của báo cáo Bloomberg BNEF 2024 (`doc_10.txt`) nhận được phản hồi *"I cannot find the answer"*. 
    *   **Nguyên nhân:** Tệp `doc_10.txt` rất lớn (442 dòng, tương đương 13 chunks). Để đảm bảo an toàn ngân sách API, chương trình giới hạn lập chỉ mục 5 chunks đầu tiên. Tuy nhiên, phần liệt kê danh sách tác giả chi tiết nằm ở các trang sau của báo cáo (từ chunk số 6 trở đi). Vì thế, thông tin này chưa bao giờ được nạp vào cơ sở dữ liệu đồ thị hay cơ sở dữ liệu vector.
    *   **Giới hạn thu thập tin từ Web (Paywall issue):** Với câu hỏi về hãng xe Zeekr (`doc_22.txt`), đồ thị tri thức trích xuất được các thực thể như `ZEEKR`, `Geely Group` nhưng thiếu mất thực thể địa lý `Hangzhou` dẫn đến việc GraphRAG không trả lời được địa chỉ của Zeekr. Khi kiểm tra nội dung gốc của `doc_22.txt`, toàn bộ phần văn bản chi tiết là nội dung tường quảng cáo/thu phí của trang Financial Times (Paywall promotional text), còn thông tin cốt lõi về địa danh `Hangzhou-based` nằm ở dòng đầu thuộc trường `Snippet:` của kết quả tìm kiếm đã bị trình phân tách bỏ qua vì chỉ đọc nội dung sau tag `Full Content:`.

### 5.3. Định hướng Cải tiến Pipeline
Để nâng cao độ bao phủ thông tin (Recall) mà vẫn bảo vệ tài nguyên hệ thống, các giải pháp đề xuất bao gồm:
1.  **Tối ưu hóa Phân rã Văn bản:** Sửa đổi module `parse_document_file` để luôn luôn gộp cả nội dung tóm tắt `Snippet` vào phần thân văn bản được lập chỉ mục nhằm tránh mất dữ liệu của các trang báo chí thu phí.
2.  **Lập chỉ mục chọn lọc (Selective Indexing):** Thay vì cắt ngang ở chunk thứ 5 một cách ngẫu nhiên, sử dụng các thuật toán lọc từ khóa hoặc LLM phân loại nhanh để chỉ lập chỉ mục những chunk chứa thông tin định danh quan trọng.
3.  **Hybrid RAG (Đồ thị kết hợp Vector):** Kết hợp kết quả truy xuất của GraphRAG (mối quan hệ cấu trúc) và Flat RAG (văn bản thô bao quanh) làm ngữ cảnh bổ trợ lẫn nhau trước khi gửi prompt cuối cùng lên LLM.
