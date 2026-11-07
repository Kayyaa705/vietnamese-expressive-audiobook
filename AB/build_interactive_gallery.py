"""
build_interactive_gallery.py
Tạo trang web tương tác hiện đại (Interactive Web Audio Player & Explorer)
cho toàn bộ 161 tệp âm thanh (23 Giọng đọc x 7 Cảm xúc) của VieNeu-TTS.
Tích hợp bộ lọc đa chiều (Vùng miền, Giới tính, Archetype, Cảm xúc), thanh tìm kiếm thời gian thực,
trình phát âm thanh HTML5 và trực quan hóa điểm định lượng âm học (CAQS, CER, F0, True-Peak).
"""
import json
import shutil
from pathlib import Path

ROOT_DIR = Path(r"e:\KLTN")
OUTPUT_DIR = ROOT_DIR / "Output" / "All_23_Voices_Master_Suite"
DRIVE_DIR = Path(r"E:\KLTN\KLTN_HIU_NguyenTanDuc_2311110116_MinhChung\07_5_Cap_Am_Thanh_Doi_Chung_A_B\All_23_Voices_7_Emotions_Suite")
ARTIFACT_DIR = Path(r"C:\Users\TAN DUC\.gemini\antigravity\brain\9a3792f4-d738-49cf-a5c3-e77ba90caab4")

rep_path = OUTPUT_DIR / "all_23_voices_master_evaluation_report.json"
data = json.loads(rep_path.read_text(encoding="utf-8"))
results = data["detailed_results"]

# Xây dựng danh sách dữ liệu cho từng mẫu
samples_payload = []
for r in results:
    fpath = Path(r["file_path"])
    # Đường dẫn tương đối từ index.html
    rel_path = f"./{fpath.parent.name}/{fpath.name}"
    abs_url = f"file:///{r['file_path'].replace(chr(92), '/')}"
    
    samples_payload.append({
        "idx": r["sample_idx"],
        "voice": r["voice_name"],
        "gender": r["gender"],
        "region": r["region"],
        "archetype": r["archetype"],
        "emotion": r["emotion"],
        "duration": r["duration_s"],
        "rel_audio": rel_path,
        "abs_audio": abs_url,
        "caqs": r["evaluation"]["composite_score_caqs"],
        "cer": r["evaluation"]["asr_metrics"]["cer_percent"],
        "peak": r["evaluation"]["energy_metrics"]["true_peak"],
        "rms": r["evaluation"]["energy_metrics"]["rms_db"],
        "f0_std": r["evaluation"]["f0_metrics"]["f0_std_hz"],
        "grade": r["evaluation"]["quality_grade"],
        "whisper_hyp": r["evaluation"]["asr_metrics"]["whisper_hyp"]
    })

def generate_html_content(use_abs_links: bool = False) -> str:
    raw_json = json.dumps(samples_payload, ensure_ascii=False)
    
    html = f"""<!DOCTYPE html>
<html lang="vi" class="dark">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>VieNeu-TTS: Bộ Mẫu Âm Thanh 23 Giọng Đọc x 7 Cảm Xúc</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script>
    tailwind.config = {{
      darkMode: 'class',
      theme: {{
        extend: {{
          colors: {{
            brand: {{
              50: '#eef2ff',
              100: '#e0e7ff',
              500: '#6366f1',
              600: '#4f46e5',
              700: '#4338ca',
              900: '#1e1b4b'
            }}
          }}
        }}
      }}
    }}
  </script>
  <style>
    body {{
      background-color: #0b0f19;
      color: #f3f4f6;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
    }}
    .custom-scroll::-webkit-scrollbar {{
      width: 6px;
      height: 6px;
    }}
    .custom-scroll::-webkit-scrollbar-track {{
      background: #111827;
    }}
    .custom-scroll::-webkit-scrollbar-thumb {{
      background: #374151;
      border-radius: 4px;
    }}
    .custom-scroll::-webkit-scrollbar-thumb:hover {{
      background: #4b5563;
    }}
    audio {{
      filter: invert(1) hue-rotate(180deg);
      height: 32px;
      outline: none;
    }}
  </style>
</head>
<body class="min-h-screen p-4 md:p-8 custom-scroll">

  <!-- HEADER -->
  <header class="max-w-7xl mx-auto mb-8 bg-gray-900/80 backdrop-blur border border-gray-800 rounded-2xl p-6 shadow-xl">
    <div class="flex flex-col md:flex-row md:items-center justify-between gap-4">
      <div>
        <div class="flex items-center gap-2 mb-2">
          <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-indigo-500/20 text-indigo-400 border border-indigo-500/30">
            Khóa Luận Tốt Nghiệp · ĐH Quốc Tế Hồng Bàng
          </span>
          <span class="px-2.5 py-0.5 rounded-full text-xs font-semibold bg-emerald-500/20 text-emerald-400 border border-emerald-500/30">
            100% Chuẩn Phòng Thu (Peak ≤ 0.89)
          </span>
        </div>
        <h1 class="text-2xl md:text-3xl font-extrabold tracking-tight bg-gradient-to-r from-white via-indigo-200 to-indigo-400 bg-clip-text text-transparent">
          Thư Viện Thực Nghiệm Âm Thanh 23 Giọng Đọc × 7 Cảm Xúc
        </h1>
        <p class="text-sm text-gray-400 mt-1">
          Hệ thống tạo sinh biểu cảm tiếng Việt VieNeu-TTS kết hợp Mạng tiếp hợp đối kháng đa ngữ (Cross-Lingual Adversarial Adapter).
        </p>
      </div>
      
      <!-- STATS BADGES -->
      <div class="grid grid-cols-2 sm:grid-cols-4 gap-3 text-center">
        <div class="bg-gray-800/60 border border-gray-700/50 rounded-xl p-3">
          <div class="text-xs text-gray-400 font-medium">Tổng Mẫu</div>
          <div class="text-xl font-bold text-white mt-0.5">161</div>
          <div class="text-[11px] text-indigo-400">23 Giọng × 7 C/X</div>
        </div>
        <div class="bg-gray-800/60 border border-gray-700/50 rounded-xl p-3">
          <div class="text-xs text-gray-400 font-medium">CAQS TB</div>
          <div class="text-xl font-bold text-emerald-400 mt-0.5">79.23</div>
          <div class="text-[11px] text-gray-400">Thang 100 điểm</div>
        </div>
        <div class="bg-gray-800/60 border border-gray-700/50 rounded-xl p-3">
          <div class="text-xs text-gray-400 font-medium">Tỷ Lệ Méo Số</div>
          <div class="text-xl font-bold text-sky-400 mt-0.5">0.0%</div>
          <div class="text-[11px] text-gray-400">True-Peak ≤ 0.89</div>
        </div>
        <div class="bg-gray-800/60 border border-gray-700/50 rounded-xl p-3">
          <div class="text-xs text-gray-400 font-medium">Thời Gian Chạy</div>
          <div class="text-xl font-bold text-amber-400 mt-0.5">67.1p</div>
          <div class="text-[11px] text-gray-400">12 Luồng Turbo</div>
        </div>
      </div>
    </div>

    <!-- CONTROLS & FILTERS -->
    <div class="mt-6 pt-6 border-t border-gray-800 flex flex-col md:flex-row gap-4 items-stretch md:items-center justify-between">
      <!-- Search -->
      <div class="relative flex-1">
        <input type="text" id="searchInput" placeholder="Tìm theo tên giọng đọc (VD: Mai Anh, Minh Quân, Adam...)" 
               class="w-full bg-gray-800/80 border border-gray-700 rounded-xl px-4 py-2.5 text-sm text-white placeholder-gray-400 focus:outline-none focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition">
        <span class="absolute right-3.5 top-3 text-xs text-gray-400 font-mono" id="matchCountBadge">161 mẫu</span>
      </div>

      <!-- Filter Controls -->
      <div class="flex flex-wrap items-center gap-2 text-xs">
        <select id="regionFilter" class="bg-gray-800 border border-gray-700 text-gray-300 rounded-lg px-3 py-2 focus:outline-none focus:border-indigo-500">
          <option value="ALL">Vùng: Tất Cả</option>
          <option value="Bắc">Miền Bắc (13 giọng)</option>
          <option value="Nam">Miền Nam (9 giọng)</option>
          <option value="Trung">Miền Trung (1 giọng)</option>
        </select>

        <select id="genderFilter" class="bg-gray-800 border border-gray-700 text-gray-300 rounded-lg px-3 py-2 focus:outline-none focus:border-indigo-500">
          <option value="ALL">Giới Tính: Tất Cả</option>
          <option value="male">Nam (12 giọng)</option>
          <option value="female">Nữ (11 giọng)</option>
        </select>

        <select id="emotionFilter" class="bg-gray-800 border border-gray-700 text-gray-300 rounded-lg px-3 py-2 focus:outline-none focus:border-indigo-500">
          <option value="ALL">Cảm Xúc: Tất Cả</option>
          <option value="angry">Giận Dữ (Angry)</option>
          <option value="happy">Vui Vẻ (Happy)</option>
          <option value="sad">Buồn Bã (Sad)</option>
          <option value="fear">Sợ Hãi (Fear)</option>
          <option value="surprise">Ngạc Nhiên (Surprise)</option>
          <option value="disgust">Ghê Tởm (Disgust)</option>
          <option value="neutral">Trung Tính (Neutral)</option>
        </select>

        <select id="sortFilter" class="bg-gray-800 border border-gray-700 text-gray-300 rounded-lg px-3 py-2 focus:outline-none focus:border-indigo-500">
          <option value="caqs_desc">Sắp xếp: Điểm CAQS Cao Nhất</option>
          <option value="cer_asc">Sắp xếp: Tỷ Lệ Lỗi CER Thấp Nhất</option>
          <option value="voice_asc">Sắp xếp: Tên Giọng (A-Z)</option>
        </select>
      </div>
    </div>
  </header>

  <!-- MAIN GALLERY CONTAINER -->
  <main class="max-w-7xl mx-auto">
    <div id="galleryGrid" class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-5">
      <!-- Cards dynamically injected here -->
    </div>
  </main>

  <footer class="max-w-7xl mx-auto mt-12 mb-6 text-center text-xs text-gray-500">
    Khóa luận tốt nghiệp: Nghiên cứu thích ứng cảm xúc đa ngữ cho mô hình tổng hợp tiếng nói VieNeu-TTS. Sinh viên: Nguyễn Tấn Đức.
  </footer>

  <!-- SCRIPT LOGIC -->
  <script>
    const SAMPLES = {raw_json};
    const USE_ABS_LINKS = {"true" if use_abs_links else "false"};

    const EMOTION_MAP = {{
      angry:    {{ label: "Giận Dữ", color: "bg-red-500/20 text-red-400 border-red-500/30", text: "Tại sao các người lại có thể dối trá và hành động tàn nhẫn như vậy hả?!" }},
      happy:    {{ label: "Vui Vẻ", color: "bg-emerald-500/20 text-emerald-400 border-emerald-500/30", text: "Ôi, tuyệt vời quá Bình ơi, chúng mình đã giành được giải nhất rồi!" }},
      sad:      {{ label: "Buồn Bã", color: "bg-blue-500/20 text-blue-400 border-blue-500/30", text: "Tôi... tôi thực sự rất buồn khi phải nói lời vĩnh biệt cậu ở nơi này." }},
      fear:     {{ label: "Sợ Hãi", color: "bg-purple-500/20 text-purple-400 border-purple-500/30", text: "Cứu tôi với, có ai ở đó không, con quái vật đang tiến lại gần rồi!" }},
      surprise: {{ label: "Ngạc Nhiên", color: "bg-amber-500/20 text-amber-400 border-amber-500/30", text: "Trời ơi, thật không thể tin nổi là cậu lại làm được điều phi thường này!" }},
      disgust:  {{ label: "Ghê Tởm", color: "bg-orange-500/20 text-orange-400 border-orange-500/30", text: "Thật bẩn thỉu và đáng khinh bỉ, xin hãy tránh xa khỏi mắt tôi ngay đi!" }},
      neutral:  {{ label: "Trung Tính", color: "bg-gray-500/20 text-gray-300 border-gray-500/30", text: "Hà Nội là trung tâm chính trị, văn hóa và kinh tế quan trọng của cả nước." }}
    }};

    function renderGallery() {{
      const q = document.getElementById('searchInput').value.trim().toLowerCase();
      const region = document.getElementById('regionFilter').value;
      const gender = document.getElementById('genderFilter').value;
      const emotion = document.getElementById('emotionFilter').value;
      const sort = document.getElementById('sortFilter').value;

      let filtered = SAMPLES.filter(s => {{
        if (q && !s.voice.toLowerCase().includes(q) && !s.emotion.toLowerCase().includes(q)) return false;
        if (region !== 'ALL' && s.region !== region) return false;
        if (gender !== 'ALL' && s.gender !== gender) return false;
        if (emotion !== 'ALL' && s.emotion !== emotion) return false;
        return true;
      }});

      // Sort
      if (sort === 'caqs_desc') {{
        filtered.sort((a, b) => b.caqs - a.caqs);
      }} else if (sort === 'cer_asc') {{
        filtered.sort((a, b) => a.cer - b.cer);
      }} else if (sort === 'voice_asc') {{
        filtered.sort((a, b) => a.voice.localeCompare(b.voice));
      }}

      document.getElementById('matchCountBadge').textContent = `${{filtered.length}} / ${{SAMPLES.length}} mẫu`;

      const grid = document.getElementById('galleryGrid');
      if (filtered.length === 0) {{
        grid.innerHTML = `<div class="col-span-full py-16 text-center text-gray-500">
          <p class="text-base font-semibold text-gray-400">Không tìm thấy mẫu phù hợp</p>
          <p class="text-xs mt-1">Hãy thử xóa bớt điều kiện lọc hoặc từ khóa tìm kiếm.</p>
        </div>`;
        return;
      }}

      grid.innerHTML = filtered.map(s => {{
        const emoInfo = EMOTION_MAP[s.emotion] || {{ label: s.emotion, color: "bg-gray-800 text-gray-300 border-gray-700", text: "" }};
        const audioSrc = USE_ABS_LINKS ? s.abs_audio : s.rel_audio;
        
        const isMaster = s.grade === 'MASTER_EXCELLENT';
        const gradeBadge = isMaster
          ? `<span class="px-2 py-0.5 text-[10px] font-bold rounded bg-indigo-500/20 text-indigo-300 border border-indigo-500/40">★ MASTER</span>`
          : `<span class="px-2 py-0.5 text-[10px] font-semibold rounded bg-gray-800 text-gray-400 border border-gray-700">STABLE</span>`;

        return `
          <div class="bg-gray-900 border border-gray-800/80 hover:border-indigo-500/50 rounded-xl p-4 transition-all duration-200 flex flex-col justify-between shadow-sm hover:shadow-lg">
            <div>
              <!-- CARD HEADER -->
              <div class="flex items-center justify-between gap-2 mb-2">
                <div class="flex items-center gap-2">
                  <span class="font-bold text-sm text-white">${{s.voice}}</span>
                  <span class="text-[11px] text-gray-400">${{s.gender === 'male' ? 'Nam' : 'Nữ'}} · ${{s.region}}</span>
                </div>
                ${{gradeBadge}}
              </div>

              <!-- EMOTION BADGE & ARCHETYPE -->
              <div class="flex items-center justify-between text-xs mb-3">
                <span class="px-2 py-0.5 rounded-full font-medium border text-[11px] ${{emoInfo.color}}">
                  ${{emoInfo.label}} (${{s.emotion}})
                </span>
                <span class="text-[11px] text-gray-400 font-mono">${{s.archetype}}</span>
              </div>

              <!-- REFERENCE SCRIPT -->
              <p class="text-xs text-gray-300 italic bg-gray-950/60 p-2.5 rounded-lg border border-gray-800/50 mb-3 leading-relaxed">
                "${{emoInfo.text}}"
              </p>
            </div>

            <!-- AUDIO PLAYER & METRICS -->
            <div class="pt-3 border-t border-gray-800/70">
              <audio controls preload="none" class="w-full mb-3" src="${{audioSrc}}"></audio>

              <!-- METRICS PILLS -->
              <div class="grid grid-cols-4 gap-1.5 text-center text-[10px] font-mono">
                <div class="bg-gray-800/80 p-1 rounded border border-gray-700/50">
                  <span class="text-gray-400 block text-[9px]">CAQS</span>
                  <span class="font-bold ${{s.caqs >= 90 ? 'text-emerald-400' : 'text-gray-200'}}">${{s.caqs.toFixed(1)}}</span>
                </div>
                <div class="bg-gray-800/80 p-1 rounded border border-gray-700/50">
                  <span class="text-gray-400 block text-[9px]">CER</span>
                  <span class="font-bold ${{s.cer === 0 ? 'text-emerald-400' : 'text-amber-400'}}">${{s.cer.toFixed(1)}}%</span>
                </div>
                <div class="bg-gray-800/80 p-1 rounded border border-gray-700/50">
                  <span class="text-gray-400 block text-[9px]">F0 STD</span>
                  <span class="text-gray-200">${{s.f0_std.toFixed(1)}}Hz</span>
                </div>
                <div class="bg-gray-800/80 p-1 rounded border border-gray-700/50">
                  <span class="text-gray-400 block text-[9px]">PEAK</span>
                  <span class="text-sky-300 font-bold">${{s.peak.toFixed(2)}}</span>
                </div>
              </div>

              <!-- WHISPER TRANSCRIPTION SNIPPET -->
              <div class="mt-2.5 text-[11px] text-gray-400 flex items-center justify-between">
                <span class="truncate max-w-[200px]" title="Whisper: ${{s.whisper_hyp}}">
                  🗣️ "${{s.whisper_hyp}}"
                </span>
                <a href="${{s.abs_audio}}" target="_blank" class="text-indigo-400 hover:text-indigo-300 text-[10px] font-medium underline flex items-center gap-0.5">
                  Tệp .wav &rarr;
                </a>
              </div>
            </div>
          </div>
        `;
      }}).join('');
    }}

    // Event listeners
    document.getElementById('searchInput').addEventListener('input', renderGallery);
    document.getElementById('regionFilter').addEventListener('change', renderGallery);
    document.getElementById('genderFilter').addEventListener('change', renderGallery);
    document.getElementById('emotionFilter').addEventListener('change', renderGallery);
    document.getElementById('sortFilter').addEventListener('change', renderGallery);

    // Initial render
    renderGallery();
  </script>
</body>
</html>
"""
    return html

# 1. Xuất file index.html trong OUTPUT_DIR (Relative links cho trình duyệt máy tính)
local_html = OUTPUT_DIR / "index.html"
local_html.write_text(generate_html_content(use_abs_links=False), encoding="utf-8")
print(f"-> Đã tạo tệp thư viện cục bộ: {local_html}")

# 2. Xuất file index.html trong DRIVE_DIR
drive_html = DRIVE_DIR / "index.html"
drive_html.write_text(generate_html_content(use_abs_links=False), encoding="utf-8")
print(f"-> Đã đồng bộ sang Drive Staging: {drive_html}")

# 3. Xuất file HTML Artifact cho Antigravity IDE (Absolute file:/// links)
artifact_html = ARTIFACT_DIR / "Trinh_Phat_Am_Thanh_23_Giong_7_Cam_Xuc.html"
artifact_html.write_text(generate_html_content(use_abs_links=True), encoding="utf-8")
print(f"-> Đã tạo tệp Artifact xem trực tiếp: {artifact_html}")

print("[+] Hoàn tất xuất bản Trình phát âm thanh tương tác!")

