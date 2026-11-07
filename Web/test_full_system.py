import sys
import os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

sys.path.insert(0, r"e:\KLTN\Web\backend")
from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

print("=" * 70)
print("KIỂM THỬ TOÀN DIỆN WEB AUDIOBOOK STUDIO (BACKEND & FRONTEND)")
print("=" * 70)

# 1. Test Static Index.html
res_index = client.get("/")
print(f"1. GET / (Frontend Static) : Status = {res_index.status_code} | Length = {len(res_index.text)} chars")
assert res_index.status_code == 200
assert "audiobook studio" in res_index.text.lower()

# 2. Test Health API
res_health = client.get("/api/health")
print(f"2. GET /api/health         : Status = {res_health.status_code} | Body = {res_health.json()}")
assert res_health.status_code == 200
assert res_health.json()["status"] == "online"

# 2b. Test System Memory & Dynamic Buffer API
res_mem = client.get("/api/system/memory")
print(f"2b. GET /api/system/memory : Status = {res_mem.status_code} | Memory Data:")
mem = res_mem.json()["memory"]
print(f"    - RAM Total: {mem['total_ram_gb']} GB | Used: {mem['used_ram_gb']} GB ({mem['used_ram_percent']}%) | Avail: {mem['available_ram_gb']} GB")
print(f"    - Safety Margin Reserved: {mem['safety_margin_gb']} GB (Luôn chừa lại an toàn)")
print(f"    - Optimal Sliding Window K: {mem['optimal_window_size']} câu thoại đệm cùng lúc")
assert res_mem.status_code == 200
assert 3.5 <= mem["safety_margin_gb"] <= 6.0
assert mem["allocated_buffer_ram_gb"] >= 1.0
assert mem["optimal_window_size"] >= 3

# 3. Test Create Project & Analyze Script
sample_payload = {
    "title": "Kiểm thử Dế Mèn",
    "content": "Dế Mèn: Ôi tuyệt vời làm sao!\nNgười dẫn chuyện: Mặt trời lặn dần phía chân trời.",
    "source_type": "direct"
}
res_create = client.post("/api/projects", json=sample_payload)
print(f"3. POST /api/projects      : Status = {res_create.status_code} | Project ID = {res_create.json()['project']['id']}")
assert res_create.status_code == 200
proj_id = res_create.json()["project"]["id"]

res_analyze = client.post(f"/api/projects/{proj_id}/analyze")
print(f"4. POST /analyze           : Status = {res_analyze.status_code} | Segments = {res_analyze.json()['segments_count']}")
assert res_analyze.status_code == 200
for s in res_analyze.json()["segments"]:
    print(f"   Seg #{s['segment_order']}: [{s['character']} | {s['voice_name']} | {s['emotion']} (V={s.get('valence')}, A={s.get('arousal')}, Conf={s.get('confidence')}%, Gate={s.get('gating_weight')})] -> '{s['text']}'")
    assert s.get("valence") is not None
    assert s.get("arousal") is not None

# 4. Test Format Script API
raw_dialogue_sample = """Lão Hạc thổi cái mồi rơm, châm đóm. Tôi đã thông điếu và bỏ thuốc rồi.
- Ông giáo hút trước đi.
- Tôi xin cụ..."""
res_format = client.post("/api/ingest/format-script", json={"text": raw_dialogue_sample})
print(f"4. POST /api/ingest/format-script : Status = {res_format.status_code}")
assert res_format.status_code == 200
formatted_text = res_format.json()["formatted_text"]
print(f"   Sample Formatted:\n{formatted_text}")
assert "Lão Hạc:" in formatted_text
assert "Ông giáo:" in formatted_text

# 5. Test Progress API
res_prog = client.get(f"/api/projects/{proj_id}/progress")
print(f"5. GET /api/projects/{proj_id}/progress : Status = {res_prog.status_code} | Body = {res_prog.json()}")
assert res_prog.status_code == 200

print("=" * 70)
print(" TẤT CẢ CÁC BƯỚC KIỂM THỬ HOÀN TẤT THÀNH CÔNG 100%!")
print("=" * 70)

