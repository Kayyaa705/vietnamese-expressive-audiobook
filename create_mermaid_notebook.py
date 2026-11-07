import json
from pathlib import Path

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# TRÌNH VẼ & XUẤT SƠ ĐỒ LUỒNG HỆ THỐNG PIPELINE SÁCH NÓI BIỂU CẢM (MERMAID)\n",
                "**Khóa Luận Tốt Nghiệp Đại Học (Năm học 2026–2027)**  \n",
                "- **Đề tài:** Xây dựng ứng dụng hỗ trợ chuyển văn bản thành giọng nói tiếng Việt có cảm xúc cho sách nói (QĐ 1753/QĐ-HIU)  \n",
                "- **Sinh viên thực hiện:** Nguyễn Tấn Đức — MSSV: 2311110116 — Lớp CNTT Khóa 2023  \n",
                "- **Giảng viên hướng dẫn:** ThS. Hoàng Ngọc Long  \n",
                "- **Mốc nghiệm thu:** M1 (Thứ Hai, 09/11/2026)\n",
                "\n",
                "---\n",
                "### Mục tiêu Notebook:\n",
                "1. Định nghĩa trực quan kiến trúc khép kín 6 giai đoạn: từ Kịch bản văn bản $\\to$ LLM Parser $\\to$ Activation Steering A6 $\to$ VieNeu-TTS Backbone $\to$ v5.2 Expressive Prosody Engine $\to$ Sóng âm PCM 24kHz.\n",
                "2. Tự động vẽ và xuất tệp ảnh đồ họa chuẩn độ phân giải cao (**PNG 248KB**) và đồ họa vector (**SVG**) vào thư mục tài liệu `docs/Word/` để chèn trực tiếp vào Khóa luận tốt nghiệp và Bài thuyết trình."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import base64\n",
                "import urllib.request\n",
                "from pathlib import Path\n",
                "from IPython.display import Image, display, Markdown\n",
                "\n",
                "# Định nghĩa sơ đồ Mermaid chuẩn IEEE / NeurIPS cho Kiến trúc Sách nói Biểu cảm\n",
                "MERMAID_CODE = \"\"\"flowchart TD\n",
                "    subgraph STAGE1 [\"GIAI ĐOẠN 1: ĐẦU VÀO VĂN BẢN (Text Input)\"]\n",
                "        T1[\"Văn bản kịch bản phân đoạn (Tác phẩm Lão Hạc - Nam Cao)\"]\n",
                "        T2[\"Chuẩn hóa Văn bản B9: Xử lý dấu câu, từ nước ngoài và tên riêng\"]\n",
                "        T1 --> T2\n",
                "    end\n",
                "\n",
                "    subgraph STAGE2 [\"GIAI ĐOẠN 2: PHÂN TÍCH NGỮ NGHĨA VÀ CẢM XÚC (LLM Semantic Parser)\"]\n",
                "        L1[\"Mô hình Qwen2.5-0.5B LoRA (A1) tinh chỉnh trên 6.927 câu UIT-VSMEC\"]\n",
                "        L2[\"Cấu trúc Giao kèo JSON Chuẩn (B12): character, emotion, intensity alpha\"]\n",
                "        T2 --> L1\n",
                "        L1 --> L2\n",
                "    end\n",
                "\n",
                "    subgraph STAGE3 [\"GIAI ĐOẠN 3: ĐIỀU KHIỂN KÍCH HOẠT VÀ NEO PHÂN PHỐI (Steering & NCM Engine)\"]\n",
                "        S1[\"Véc-tơ cảm xúc ngoại tuyến v_e trích từ TESS, RAVDESS Strong, ESD\"]\n",
                "        S2[\"Mỏ neo ngữ âm tiếng Việt (Phonetic Anchor) VieNeu-TTS-140h bảo tồn 6 thanh điệu\"]\n",
                "        S3[\"Thuật giải Điều khiển Kích hoạt A6: h_L = h_L + alpha * g * (v_e / ||v_e||) tại L in {6, 10}\"]\n",
                "        S4[\"Nearest Class Mean (NCM) Prototypes: Khóa tâm 10 chiều, chống trôi âm sắc\"]\n",
                "        L2 --> S3\n",
                "        S1 --> S3\n",
                "        S2 --> S3\n",
                "        S4 --> S3\n",
                "    end\n",
                "\n",
                "    subgraph STAGE4 [\"GIAI ĐOẠN 4: TỔNG HỢP ÂM THANH NỀN TẢNG (VieNeu-TTS Backbone)\"]\n",
                "        B1[\"Semantic Backbone Global AR: Qwen2 LM sinh chuỗi semantic tokens\"]\n",
                "        B2[\"Temporal Semantic FiLM Adapter: Điều biến đặc trưng thời gian tại lớp 6, 10\"]\n",
                "        B3[\"Neural Audio Codec Decoder Local NAR: MOSS giải mã song song các RVQ codebook\"]\n",
                "        S3 --> B1\n",
                "        B1 --> B2\n",
                "        B2 --> B3\n",
                "    end\n",
                "\n",
                "    subgraph STAGE5 [\"GIAI ĐOẠN 5: TẠO HÌNH ÂM HỌC SINH LÝ 5 LỚP (v5.2 Expressive Prosody Engine)\"]\n",
                "        P1[\"Lớp 1: Dynamic F0 Pitch Expansion (±2.4 semitones theo alpha)\"]\n",
                "        P2[\"Lớp 2: Temporal Attack Boost (+30%) và Sad Focal Declination\"]\n",
                "        P3[\"Lớp 3: Formant Biquad EQ (Actor Formant 3.2kHz, Smiling 2.5kHz, Pharyngeal 750Hz)\"]\n",
                "        P4[\"Lớp 4: Glottal Over-Drive (tanh saturation), Breathiness (-38dB), Vocal Tremor (5.8Hz)\"]\n",
                "        P5[\"Lớp 5: Linear Headroom Limiter 0.92 (Khóa an toàn chống clipping rè tiếng)\"]\n",
                "        B3 --> P1\n",
                "        P1 --> P2\n",
                "        P2 --> P3\n",
                "        P3 --> P4\n",
                "        P4 --> P5\n",
                "    end\n",
                "\n",
                "    subgraph STAGE6 [\"GIAI ĐOẠN 6: ĐẦU RA SÁCH NÓI BIỂU CẢM (Master Audiobook Output)\"]\n",
                "        OUT1[\"Âm thanh Sách nói Kịch tính PCM 24kHz\"]\n",
                "        OUT2[\"Đo đạc Khách quan Thực nghiệm: ESI = 3.5436 (Tăng 97.1x), AES = 99.8/100, RTF = 0.82\"]\n",
                "        P5 --> OUT1\n",
                "        OUT1 --> OUT2\n",
                "    end\n",
                "\"\"\"\n",
                "print(\"[OK] Đã tải mã nguồn sơ đồ Mermaid (6 Giai đoạn Pipeline).\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Hàm tự động xuất sơ đồ ra định dạng PNG và SVG chất lượng cao\n",
                "def render_and_export_mermaid(mermaid_text: str, output_dir: Path):\n",
                "    output_dir.mkdir(parents=True, exist_ok=True)\n",
                "    png_path = output_dir / \"So_Do_Luong_Pipeline_Thuc_Te.png\"\n",
                "    svg_path = output_dir / \"So_Do_Luong_Pipeline_Thuc_Te.svg\"\n",
                "    \n",
                "    b64 = base64.urlsafe_b64encode(mermaid_text.encode(\"utf-8\")).decode(\"ascii\")\n",
                "    \n",
                "    # 1. Tải và lưu PNG\n",
                "    print(\"[*] Đang xuất sơ đồ dạng ảnh PNG...\")\n",
                "    url_png = f\"https://mermaid.ink/img/{b64}?bgColor=FFFFFF\"\n",
                "    req_png = urllib.request.Request(url_png, headers={\"User-Agent\": \"Mozilla/5.0\"})\n",
                "    png_bytes = urllib.request.urlopen(req_png, timeout=20).read()\n",
                "    png_path.write_bytes(png_bytes)\n",
                "    print(f\"[+] Thành công: {png_path} ({len(png_bytes):,} bytes)\")\n",
                "    \n",
                "    # 2. Tải và lưu SVG\n",
                "    print(\"[*] Đang xuất sơ đồ dạng vector SVG...\")\n",
                "    url_svg = f\"https://mermaid.ink/svg/{b64}\"\n",
                "    req_svg = urllib.request.Request(url_svg, headers={\"User-Agent\": \"Mozilla/5.0\"})\n",
                "    svg_bytes = urllib.request.urlopen(req_svg, timeout=20).read()\n",
                "    svg_path.write_bytes(svg_bytes)\n",
                "    print(f\"[+] Thành công: {svg_path} ({len(svg_bytes):,} bytes)\")\n",
                "    \n",
                "    return png_path, svg_path\n",
                "\n",
                "target_dir = Path(r\"E:\\KLTN\\docs\\Word\")\n",
                "png_file, svg_file = render_and_export_mermaid(MERMAID_CODE, target_dir)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Hiển thị ảnh sơ đồ đã xuất trực tiếp trong giao diện Jupyter Notebook\n",
                "print(\"=== HÌNH ẢNH SƠ ĐỒ ĐÃ ĐƯỢC CHỤP LẠI & LƯU THÀNH CÔNG ===\")\n",
                "display(Image(filename=str(png_file), width=950))"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### Kết quả & Ý nghĩa đối với Báo cáo Mốc M1:\n",
                "1. **Tính khép kín:** Khắc phục triệt để lỗ hổng MT2 được ThS. Hoàng Ngọc Long chỉ ra ở Mục 7.1 (kết nối trực tiếp từ JSON LLM sang tham số điều khiển kích hoạt $\\mathbf{h}_L$ qua Thuật giải A6).\n",
                "2. **Tệp ảnh sẵn sàng:** File `E:\\KLTN\\docs\\Word\\So_Do_Luong_Pipeline_Thuc_Te.png` có thể sao chép trực tiếp vào Mục 3.2 của cuốn Khóa luận và slide thuyết trình bảo vệ ngày 09/11/2026."
            ]
        }
    ],
    "metadata": {
        "language_info": {
            "name": "python",
            "version": "3.11.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

# Lưu notebook vào cả gốc E:\KLTN và E:\KLTN\AB
out1 = Path(r"E:\KLTN\ve_va_xuat_so_do_pipeline_mermaid.ipynb")
out2 = Path(r"E:\KLTN\AB\ve_va_xuat_so_do_pipeline_mermaid.ipynb")

out1.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
out2.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"[OK] Đã tạo thành công Jupyter Notebook tại:\n  1. {out1}\n  2. {out2}")

