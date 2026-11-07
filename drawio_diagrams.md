# Code vẽ sơ đồ trên Draw.io (Mermaid) cho Đề cương KLTN

## Hướng dẫn sử dụng
1. Mở [Draw.io](https://app.diagrams.net/)
2. Chọn menu: **Extras** → **Edit Diagram** hoặc **Arrange** → **Insert** → **Advanced** → **Mermaid...**
3. Dán đoạn code Mermaid tương ứng vào ô và bấm **Insert**

---

## Hình 1.1: Sơ đồ quy trình tổng hợp giọng nói hai giai đoạn

```mermaid
graph LR
    A["Văn bản đầu vào\n(Plaintext)"] --> B["Module G2P\n(Grapheme-to-Phoneme)"]
    B --> C["Mô hình âm học\n(Acoustic Model)"]
    C -->|"Mel-spectrogram"| D["Bộ giải mã dạng sóng\n(Vocoder HiFi-GAN)"]
    D --> E["Tín hiệu âm thanh\n(WAV Waveform)"]

    style A fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#000
    style B fill:#FFF3E0,stroke:#E65100,stroke-width:2px,color:#000
    style C fill:#FFF3E0,stroke:#E65100,stroke-width:2px,color:#000
    style D fill:#FCE4EC,stroke:#C62828,stroke-width:2px,color:#000
    style E fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#000
```

---

## Hình 1.2: So sánh luồng xử lý giữa mô hình AR và NAR

```mermaid
graph TD
    subgraph AR["1. Mô hình Autoregressive - Sinh tuần tự"]
        A1["Văn bản"] --> B1["Frame 1"]
        B1 --> B2["Frame 2"]
        B2 --> B3["Frame 3"]
        B3 --> B4["Frame ..."]
        B4 --> C1["Kết quả: Tốc độ CHẬM\nProsody TỰ NHIÊN"]
    end

    subgraph NAR["2. Mô hình Non-Autoregressive - Sinh song song"]
        A2["Văn bản"] -->|"Song song"| B5["Toàn bộ phổ Mel cùng lúc"]
        B5 --> C2["Kết quả: Tốc độ NHANH\nProsody PHẲNG"]
    end

    subgraph Hybrid["3. Kiến trúc Lai đề xuất - AR-NAR"]
        A3["Văn bản + LLM nhãn cảm xúc"] --> B6["AR Style Predictor"]
        B6 -->|"Mã hóa phong cách"| B7["NAR Audio Decoder"]
        B7 --> C3["Kết quả: Tốc độ NHANH\nProsody BIỂU CẢM"]
    end

    style C1 fill:#FFCDD2,stroke:#B71C1C,stroke-width:2px,color:#000
    style C2 fill:#FFF9C4,stroke:#F57F17,stroke-width:2px,color:#000
    style C3 fill:#C8E6C9,stroke:#1B5E20,stroke-width:2px,color:#000
```

---

## Hình 1.3: Nguyên lý Cổ chai thông tin (Information Bottleneck)

```mermaid
graph LR
    X["X: Đầu vào gốc\n(Âm sắc + Cảm xúc)\n1024 chiều"] --> IB["Z: Cổ chai thông tin\n(Nén biến phân)\n16 chiều"]
    IB --> Y["Y: Nhãn mục tiêu\n(Chỉ Cảm xúc)"]

    X -.->|"Tối thiểu hóa I(X;Z)\nLoại bỏ thông tin âm sắc"| IB
    IB -.->|"Tối đa hóa I(Z;Y)\nGiữ lại thông tin cảm xúc"| Y

    style X fill:#FFCCBC,stroke:#BF360C,stroke-width:2px,color:#000
    style IB fill:#FFF9C4,stroke:#F57F17,stroke-width:3px,color:#000
    style Y fill:#C8E6C9,stroke:#1B5E20,stroke-width:2px,color:#000
```

---

## Hình 1.4: Kiến trúc hai nhánh song song của mô hình CLAP

```mermaid
graph TD
    subgraph Input["Hai nguồn đầu vào"]
        Audio["Audio tham chiếu\n(Reference Audio tiếng Anh)"]
        Text["Văn bản mô tả phong cách\n(Text Prompt tiếng Việt)"]
    end

    Audio --> AE["CLAP Audio Encoder\n(Transformer)"]
    Text --> TE["CLAP Text Encoder\n(Transformer)"]

    AE --> Space["Không gian vector tiềm ẩn chung\n(Shared Latent Space 1024-dim)"]
    TE --> Space

    Space --> Out["Style Embedding\ncho Emotion Adapter"]

    style Audio fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#000
    style Text fill:#F3E5F5,stroke:#6A1B9A,stroke-width:2px,color:#000
    style AE fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#000
    style TE fill:#F3E5F5,stroke:#6A1B9A,stroke-width:2px,color:#000
    style Space fill:#FFF9C4,stroke:#F57F17,stroke-width:3px,color:#000
    style Out fill:#C8E6C9,stroke:#1B5E20,stroke-width:2px,color:#000
```

---

## Hình 2.1: Kiến trúc tổng thể hệ thống Controllable TTS đề xuất

```mermaid
graph TD
    subgraph K1["KHỐI 1: PHÂN TÍCH NGỮ CẢNH\n(LLM Emotion Parser)"]
        Raw["Văn bản thô\n(Sách / Kịch bản)"] --> LLM["Gemma-2B / Llama-3\n(Fine-tuned via QLoRA)"]
        LLM --> JSON["Kịch bản gán nhãn JSON\n(Nhân vật + Cảm xúc)"]
    end

    subgraph K2["KHỐI 2: MÃ HÓA PHONG CÁCH\n(CLAP Style Encoder)"]
        Ref["Reference Audio\n(Tiếng Anh)"] -->|"Audio Encoder"| SE["Style Embedding\n(1024-dim)"]
        Prompt["Text Prompt\n(Mô tả giọng)"] -->|"Text Encoder"| SE
    end

    subgraph K3["KHỐI 3: EMOTION ADAPTER\n(Thành phần huấn luyện chính)"]
        SE --> IB["Information Bottleneck\n(Nén 1024 → 16 chiều)"]
        IB --> Adv["Adversarial Discriminator"]
        Adv --> SV["Output Style Vector\n(192 chiều)"]
    end

    subgraph K4["KHỐI 4: TỔNG HỢP GIỌNG NÓI\n(Base VieNeu-TTS)"]
        JSON -->|"Phân cảnh"| FE["Text Front-end\n(G2P + Phoneme)"]
        SV -->|"Inject"| Slot["Speaker/Style Slot"]
        FE --> Synth["VieNeu-TTS Decoder\n+ HiFi-GAN Vocoder"]
        Slot --> Synth
        Synth --> WAV["Âm thanh đầu ra\n(WAV có cảm xúc)"]
    end

    style K1 fill:#E3F2FD,stroke:#0D47A1,stroke-width:2px
    style K2 fill:#F3E5F5,stroke:#4A148C,stroke-width:2px
    style K3 fill:#FFF3E0,stroke:#E65100,stroke-width:2px
    style K4 fill:#E8F5E9,stroke:#1B5E20,stroke-width:2px
    style WAV fill:#FFEB3B,stroke:#F57F17,stroke-width:3px,color:#000
```

---

## Hình 2.2: Quy trình nghiên cứu tổng quát

```mermaid
graph TD
    S1["Bước 1:\nThu thập & Tiền xử lý\ndữ liệu"] --> S2["Bước 2:\nThiết kế & Lập trình\nkiến trúc mô hình"]
    S2 --> S3["Bước 3:\nHuấn luyện\nEmotion Adapter"]
    S3 --> S4["Bước 4:\nTích hợp hệ thống\n& Xây dựng API"]
    S4 --> S5["Bước 5:\nThực nghiệm & Đo đạc\n(MCD, MOS)"]
    S5 --> S6["Bước 6:\nTổng hợp số liệu &\nViết báo cáo"]

    style S1 fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#000
    style S2 fill:#E3F2FD,stroke:#1565C0,stroke-width:2px,color:#000
    style S3 fill:#FFF3E0,stroke:#E65100,stroke-width:2px,color:#000
    style S4 fill:#FFF3E0,stroke:#E65100,stroke-width:2px,color:#000
    style S5 fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#000
    style S6 fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px,color:#000
```

---

## Hình 3.1: Sơ đồ thực thể quan hệ (ERD) cơ sở dữ liệu kịch bản

```mermaid
erDiagram
    PROJECTS ||--o{ CHAPTERS : "has"
    PROJECTS ||--o{ SPEAKERS : "has"
    CHAPTERS ||--o{ SCRIPT_BLOCKS : "contains"
    SPEAKERS ||--o{ SCRIPT_BLOCKS : "reads"
    EMOTION_REFS ||--o{ SCRIPT_BLOCKS : "conditions"

    PROJECTS {
        int id PK
        string name
        string description
        string source_file
        datetime created_at
    }
    CHAPTERS {
        int id PK
        int project_id FK
        int chapter_idx
        string title
        text raw_text
    }
    SPEAKERS {
        int id PK
        int project_id FK
        string name
        json voice_preset
        string embed_path
    }
    SCRIPT_BLOCKS {
        int id PK
        int chapter_id FK
        int block_index
        string block_type
        int speaker_id FK
        text raw_text
        string emotion_label
        string audio_output
    }
    EMOTION_REFS {
        int id PK
        string emotion_name
        string language
        string file_path
    }
```

---

## Hình 3.2: Phác thảo giao diện Web Dashboard sản xuất sách nói

```mermaid
graph TD
    subgraph Dashboard["EmoVoice Studio - ReactJS Dashboard"]
        subgraph Top["Thanh công cụ"]
            T1["Nhập văn bản sách"] --- T2["Chạy phân tích LLM"] --- T3["Xuất toàn bộ Audio"]
        end

        subgraph Left["Panel trái: Kịch bản"]
            L1["Dẫn chuyện: Ngày xửa ngày xưa..."]
            L2["Tấm: Dì ơi, con đã bắt đầy giỏ tép rồi ạ..."]
            L3["Cám: Dì ơi, chị Tấm giành hết tép của con rồi!"]
        end

        subgraph Right["Panel phải: Cấu hình"]
            subgraph Speakers["Danh sách nhân vật"]
                S1["Dẫn chuyện: giọng nam trầm ấm"]
                S2["Tấm: giọng nữ nhẹ nhàng"]
                S3["Cám: giọng nữ sắc sảo"]
            end
            subgraph Controls["Điều khiển giọng đọc"]
                C1["Cảm xúc: Vui / Buồn / Giận"]
                C2["Tốc độ: 1.0x"]
                C3["Pitch: +5%"]
                C4["Text Prompt: tự do nhập"]
            end
        end
    end

    style Top fill:#CFD8DC,stroke:#37474F,stroke-width:2px
    style Left fill:#E8F5E9,stroke:#2E7D32,stroke-width:2px
    style Right fill:#FFF9C4,stroke:#F57F17,stroke-width:2px
    style Speakers fill:#FFE082,stroke:#FF8F00
    style Controls fill:#FFE082,stroke:#FF8F00
```
