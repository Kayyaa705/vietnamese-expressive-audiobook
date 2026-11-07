import base64
import json
import urllib.request
from pathlib import Path

MERMAID_PIPELINE = """flowchart TD
    %% Tùy biến màu sắc và kiểu dáng chuẩn IEEE / NeurIPS
    classDef stageBox fill:#ffffff,stroke:#0284c7,stroke-width:2px,font-weight:bold,color:#0f172a;
    classDef nodeInput fill:#eff6ff,stroke:#3b82f6,stroke-width:1.5px,color:#1e3a8a;
    classDef nodeLLM fill:#fdf4ff,stroke:#c026d3,stroke-width:1.5px,color:#701a75;
    classDef nodeSteer fill:#fef3c7,stroke:#d97706,stroke-width:1.5px,color:#78350f;
    classDef nodeTTS fill:#ecfdf5,stroke:#059669,stroke-width:1.5px,color:#064e3b;
    classDef nodeProsody fill:#fff1f2,stroke:#e11d48,stroke-width:1.5px,color:#881337;
    classDef nodeOutput fill:#f8fafc,stroke:#475569,stroke-width:2px,color:#0f172a;

    subgraph STAGE1 ["GIAI ĐOẠN 1: ĐẦU VÀO VĂN BẢN (Text Preprocessing)"]
        T1["Văn bản kịch bản phân đoạn<br/>(Ví dụ: Tác phẩm Lão Hạc - Nam Cao)"]:::nodeInput
        T2["Chuẩn hóa Văn bản B9 (Text Normalizer)<br/>• Xử lý dấu câu biểu cảm, hư từ nghi vấn<br/>• Bảng phiên âm từ nước ngoài & tên riêng"]:::nodeInput
        T1 --> T2
    end
    class STAGE1 stageBox;

    subgraph STAGE2 ["GIAI ĐOẠN 2: PHÂN TÍCH NGỮ NGHĨA & CẢM XÚC (LLM Semantic Parser)"]
        L1["Mô hình Qwen2.5-0.5B LoRA (Thuật giải A1)<br/>• Tinh chỉnh trên 6.927 câu UIT-VSMEC<br/>• Phân tích nhân vật, ngữ cảnh, hội thoại"]:::nodeLLM
        L2["Cấu trúc Giao kèo JSON Chuẩn (B12)<br/>{ 'character': 'Lão Hạc',<br/>  'emotion': 'sad',<br/>  'intensity': 0.85 }"]:::nodeLLM
        T2 --> L1
        L1 --> L2
    end
    class STAGE2 stageBox;

    subgraph STAGE3 ["GIAI ĐOẠN 3: ĐIỀU KHIỂN KÍCH HOẠT & NEO PHÂN PHỐI (Steering & NCM Engine)"]
        S1["Véc-tơ Cảm xúc Ngoại tuyến v_e (B3)<br/>(Trích xuất từ TESS, RAVDESS Strong, ESD)"]:::nodeSteer
        S2["Mỏ neo Ngữ âm Tiếng Việt (Phonetic Anchor)<br/>(VieNeu-TTS-140h bảo tồn 6 thanh điệu)"]:::nodeSteer
        S3["Thuật giải Điều khiển Kích hoạt A6 (EmoSteer-TTS)<br/>h_L ← h_L + α · g · (v_e / ||v_e||) tại L ∈ {6, 10}<br/>• α từ LLM, g chuẩn hóa RMS tự động"]:::nodeSteer
        S4["Nearest Class Mean (NCM) Prototypes<br/>(Khóa tâm 10 chiều, chống trôi âm sắc)"]:::nodeSteer
        L2 --> S3
        S1 --> S3
        S2 --> S3
        S4 --> S3
    end
    class STAGE3 stageBox;

    subgraph STAGE4 ["GIAI ĐOẠN 4: TỔNG HỢP ÂM THANH NỀN TẢNG (VieNeu-TTS Backbone)"]
        B1["Semantic Backbone (Global AR)<br/>(Qwen2 LM sinh chuỗi semantic tokens)"]:::nodeTTS
        B2["Temporal Semantic FiLM Adapter (Lớp 6, 10)<br/>(Điều biến đặc trưng thời gian & ngữ nghĩa)"]:::nodeTTS
        B3["Neural Audio Codec Decoder (Local NAR)<br/>(MOSS giải mã song song các RVQ codebook)"]:::nodeTTS
        S3 --> B1
        B1 --> B2
        B2 --> B3
    end
    class STAGE4 stageBox;

    subgraph STAGE5 ["GIAI ĐOẠN 5: TẠO HÌNH ÂM HỌC SINH LÝ 5 LỚP (v5.2 Expressive Prosody Engine)"]
        P1["Lớp 1: Dynamic F0 Pitch Expansion (±2.4 semitones)"]:::nodeProsody
        P2["Lớp 2: Temporal Attack Boost (+30%) & Sad Declination"]:::nodeProsody
        P3["Lớp 3: Formant Biquad EQ (Actor 3.2kHz, Smiling 2.5kHz, Pharyngeal 750Hz)"]:::nodeProsody
        P4["Lớp 4: Glottal Over-Drive (tanh) & Breathiness (-38dB) + Tremor 5.8Hz"]:::nodeProsody
        P5["Lớp 5: Linear Headroom Limiter 0.92 (Khóa an toàn chống rè méo/clipping)"]:::nodeProsody
        B3 --> P1
        P1 --> P2
        P2 --> P3
        P3 --> P4
        P4 --> P5
    end
    class STAGE5 stageBox;

    subgraph STAGE6 ["GIAI ĐOẠN 6: ĐẦU RA SÁCH NÓI BIỂU CẢM (Master Audiobook Output)"]
        OUT1["Âm thanh Sách nói Kịch tính PCM 24kHz"]:::nodeOutput
        OUT2["Đo đạc Khách quan Thực nghiệm:<br/>• ESI = 3.5436 (Tăng 97.1x vs Baseline 0.0365)<br/>• Điểm Biểu cảm AES = 99.8/100 | RTF = 0.82"]:::nodeOutput
        P5 --> OUT1
        OUT1 --> OUT2
    end
    class STAGE6 stageBox;
"""

def export_diagram():
    out_dir = Path(r"E:\KLTN\docs\Word")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    png_path = out_dir / "So_Do_Luong_Pipeline_Thuc_Te.png"
    svg_path = out_dir / "So_Do_Luong_Pipeline_Thuc_Te.svg"
    
    # 1. Base64 encode
    b64_str = base64.b64encode(MERMAID_PIPELINE.encode("utf-8")).decode("ascii")
    
    # 2. Fetch PNG
    png_url = f"https://mermaid.ink/img/{b64_str}?bgColor=FFFFFF&width=1600"
    print(f"[*] Đang kết nối Mermaid Engine tải PNG chất lượng cao...")
    req = urllib.request.Request(png_url, headers={"User-Agent": "Mozilla/5.0"})
    png_data = urllib.request.urlopen(req, timeout=20).read()
    png_path.write_bytes(png_data)
    print(f"[OK] Đã lưu ảnh sơ đồ PNG ({len(png_data)} bytes) tại: {png_path}")
    
    # 3. Fetch SVG
    svg_url = f"https://mermaid.ink/svg/{b64_str}"
    print(f"[*] Đang tải tệp SVG vector...")
    req_svg = urllib.request.Request(svg_url, headers={"User-Agent": "Mozilla/5.0"})
    svg_data = urllib.request.urlopen(req_svg, timeout=20).read()
    svg_path.write_bytes(svg_data)
    print(f"[OK] Đã lưu tệp vector SVG ({len(svg_data)} bytes) tại: {svg_path}")

if __name__ == "__main__":
    export_diagram()

