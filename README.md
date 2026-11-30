# PretrainQwen — Tiền xử lý dữ liệu Tiếng Việt & Pre-train mô hình Qwen3

Dự án thực hành xây dựng quy trình chuẩn bị dữ liệu tiếng Việt từ Wikipedia, tự cài đặt kiến trúc **Qwen3** từ đầu bằng PyTorch thuần (`from scratch`), đồng thời đối chiếu với quy trình huấn luyện bằng thư viện **Hugging Face `transformers`**.

## Cấu trúc thư mục

| File | Mô tả |
| :--- | :--- |
| [DataPreprocess.ipynb](DataPreprocess.ipynb) | Tải dữ liệu Wikipedia tiếng Việt (`wikimedia/wikipedia`, cấu hình `20231101.vi`), huấn luyện bộ **BPE Tokenizer** (`vocab_size=30000`), đóng gói dữ liệu (`BLOCK_SIZE=2048`) và đẩy lên Hugging Face Hub. |
| [Qwen0.5BRAW.ipynb](Qwen0.5BRAW.ipynb) | Tự cài đặt các thành phần kiến trúc Qwen3 bằng PyTorch, đối chiếu kết quả với `Qwen/Qwen3-0.6B` trong `transformers`, sau đó khởi tạo mô hình nhỏ và chạy vòng lặp pre-train + sinh văn bản thử nghiệm. |
| [QwenHuggingFace.ipynb](QwenHuggingFace.ipynb) | Sử dụng `AutoTokenizer`, `AutoModelForCausalLM`, `DataCollatorForLanguageModeling` và `Trainer` của Hugging Face để tiếp tục huấn luyện `Qwen/Qwen3-0.6B` trên tập dữ liệu tiếng Việt. |
| [README.md](README.md) | Tài liệu tổng quan và hướng dẫn sử dụng dự án. |

---

## Chi tiết các Notebook

### 1. [DataPreprocess.ipynb](DataPreprocess.ipynb) — Tokenizer & Đóng gói dữ liệu
- **Nguồn dữ liệu**: `wikimedia/wikipedia` (`20231101.vi`).
- **Huấn luyện Tokenizer**: Sử dụng `tokenizers` (`BPE` + `Whitespace` pre-tokenizer) với:
  - `vocab_size = 30000` (~1/5 kích thước từ điển Qwen3 gốc).
  - `min_frequency = 2`.
  - `special_tokens = ["<pad>", "<unk>", "<s>", "</s>"]`.
- **Xuất bản**: Chuẩn hóa bằng `PreTrainedTokenizerFast` và đẩy lên Hugging Face Hub (`thuanworking311/vi_wiki_tokenizer`).
- **Context Packing**: Nối chuỗi token liên tiếp thành các block cố định `BLOCK_SIZE = 2048` (`input_ids`) và đẩy lên Hub (`thuanworking311/vi-wiki-tokenized`, bản thử nghiệm dừng ở `10,000` block).

### 2. [Qwen0.5BRAW.ipynb](Qwen0.5BRAW.ipynb) — Tự cài đặt Qwen3 bằng PyTorch
Các khối kiến trúc được cài đặt từ đầu và kiểm chứng trực tiếp với `transformers`:
- `RMSNorm`: Chuẩn hóa không cần trừ trung bình, đối chiếu với `Qwen3RMSNorm`.
- `compute_rope_params` & `apply_rope`: Rotary Position Embedding (RoPE), đối chiếu với `Qwen3RotaryEmbedding` và `apply_rotary_pos_emb`.
- `compute_yarn_rope_params`: Mở rộng độ dài ngữ cảnh theo thuật toán **YaRN**, đối chiếu với `_compute_yarn_parameters`.
- `GQAttention`: Grouped-Query Attention hỗ trợ `qk_norm`, causal mask và KV-Cache.
- `FeedForward`: Mạng Feed-Forward sử dụng hàm kích hoạt **SwiGLU**.
- `TransformerBlock`, `Qwen3Model`, `KVCache`: Ghép thành mô hình hoàn chỉnh và hàm sinh văn bản dạng stream `generate_text_basic_stream`.
- **Pre-training thử nghiệm**: Sử dụng `CONFIG` thu gọn (`vocab_size=30000`, `n_layers=4`, `n_heads=8`, `n_kv_groups=4`, `head_dim=64`, `emb_dim=524`), `Qwen3Dataset`, `collate_fn`, optimizer `AdamW` (`lr=3e-4`, 2 epochs trên 100 mẫu thử nghiệm) và vẽ biểu đồ Training Loss.

### 3. [QwenHuggingFace.ipynb](QwenHuggingFace.ipynb) — Huấn luyện với Hugging Face `Trainer`
- Tải tokenizer và mô hình `Qwen/Qwen3-0.6B`.
- Tokenize 100 mẫu dữ liệu đầu tiên từ `thuanworking311/vi-tokenized-wiki` và gom nhóm thành các đoạn `CONTEXT_LENGTH = 128` bằng `group_texts`.
- Dùng `DataCollatorForLanguageModeling(..., mlm=False)` và `Trainer` với `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `learning_rate=2e-5`, `bf16=True`.
- Vẽ biểu đồ Training Loss và chạy `model.generate(...)` kiểm tra sinh văn bản.

---

## Yêu cầu môi trường & Cài đặt

- **Môi trường thực hiện**: Hai notebook huấn luyện [Qwen0.5BRAW.ipynb](Qwen0.5BRAW.ipynb) và [QwenHuggingFace.ipynb](QwenHuggingFace.ipynb) được chạy trên **Google Colab** (khuyến nghị bật GPU runtime hỗ trợ CUDA / `bfloat16`, chẳng hạn T4/L4/A100).
- **Cài đặt thư viện** (nếu chạy local hoặc bổ sung trên Colab):
  ```bash
  pip install torch transformers datasets tokenizers huggingface_hub python-dotenv tqdm matplotlib
  ```
- **Cấu hình `HF_TOKEN`**:
  - **Trên Google Colab**: Có thể lưu `HF_TOKEN` trong **Colab Secrets** (hoặc chạy cell đăng nhập để nhập token trực tiếp qua `login()`).
  - **Trên máy local**: Tạo file `.env` từ `.env.example` và điền Hugging Face token của bạn trước khi chạy:
    ```bash
    cp .env.example .env
    # Sau đó mở .env và điền: HF_TOKEN=hf_...
    ```

## Thứ tự thực hiện khuyến nghị

1. Chạy [DataPreprocess.ipynb](DataPreprocess.ipynb) để train tokenizer và chuẩn bị dữ liệu đã tokenize.
2. Chạy [Qwen0.5BRAW.ipynb](Qwen0.5BRAW.ipynb) để tìm hiểu từng thành phần kiến trúc Qwen3 và chạy vòng lặp pre-train thuần PyTorch.
3. Chạy [QwenHuggingFace.ipynb](QwenHuggingFace.ipynb) để tham khảo cách huấn luyện nhanh bằng Hugging Face `Trainer`.

## Lưu ý quan trọng

- **Bảo mật token**: Các notebook đọc `HF_TOKEN` từ file `.env` (hoặc biến môi trường). File `.env` đã được khai báo trong `.gitignore` để không bị đẩy lên GitHub.
- **Tên & cấu trúc dataset**: [DataPreprocess.ipynb](DataPreprocess.ipynb) đẩy dataset có cột `input_ids` lên `thuanworking311/vi-wiki-tokenized`, trong khi [Qwen0.5BRAW.ipynb](Qwen0.5BRAW.ipynb) và [QwenHuggingFace.ipynb](QwenHuggingFace.ipynb) đang tải `thuanworking311/vi-tokenized-wiki` (có cột `text`). Cần đảm bảo đồng bộ tên dataset và tên cột khi chạy end-to-end.
- **Quy mô thử nghiệm**: Các bước đóng gói và huấn luyện trong notebook hiện giới hạn ở `10,000` block hoặc `100` mẫu (`dataset.select(range(100))`) để kiểm tra nhanh pipeline; khi huấn luyện thực tế cần bỏ giới hạn này và bổ sung learning rate scheduler cũng như lưu checkpoint.

## Nguồn tham khảo

- Sebastian Raschka — Teaching & LLM from Scratch: https://sebastianraschka.com/teaching/

