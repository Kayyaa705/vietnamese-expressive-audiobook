"""
FastAPI Server cho Web Audiobook Studio (Clean Modular Architecture).
Sử dụng Strategy Pattern & Decoupled Services:
- Dễ dàng nâng cấp, đổi mô hình TTS mới hoặc đổi thuật toán phân tích cảm xúc
  mà KHÔNG phải viết lại hay xóa bỏ mã nguồn cũ.
"""
import sys
import os
import shutil
from pathlib import Path
from typing import Optional, List, Dict, Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Đăng ký DLL paths
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from core.config import UPLOAD_DIR, OUTPUT_DIR, FRONTEND_DIR, ACTIVE_TTS_ENGINE, ACTIVE_EMOTION_ANALYZER
from database import init_db, get_db, Project, TimelineSegment, AudiobookMaster
from ingest_service import scrape_url, extract_from_file, format_dialogue_script
from dynamic_buffer import global_memory_manager
from services.audiobook_service import AudiobookOrchestrator
from engines.tts_factory import get_tts_engine

app = FastAPI(
    title="Audiobook Studio API - Modular Edition",
    description="Hệ thống Tổng hợp Sách nói Biểu cảm Đa Nhân vật Tiếng Việt (Strategy & Factory Architecture)",
    version="4.1.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
def startup_event():
    init_db()

# --- Request Schemas ---
class ScrapeRequest(BaseModel):
    url: str

class DirectInputRequest(BaseModel):
    title: Optional[str] = "Kịch bản Mới"
    content: str

class FormatScriptRequest(BaseModel):
    text: str

class UpdateSegmentsRequest(BaseModel):
    segments: List[Dict[str, Any]]

# =============================================================================
# 1. HỆ THỐNG INGEST ĐA NGUỒN (MULTI-SOURCE INGESTION)
# =============================================================================

@app.get("/api/health")
def health_check():
    import torch
    tts = get_tts_engine()
    return {
        "status": "online",
        "service": "Audiobook Studio Backend (Modular Architecture)",
        "active_tts_engine": tts.name,
        "active_emotion_analyzer": ACTIVE_EMOTION_ANALYZER,
        "cuda_available": torch.cuda.is_available(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    }

@app.get("/api/system/memory")
def get_system_memory():
    """Lấy thông số giám sát RAM và GPU VRAM thời gian thực từ AdaptiveMemoryManager."""
    status = global_memory_manager.get_memory_status()
    return {
        "status": "online",
        "memory": {
            "total_ram_gb": status.total_ram_gb,
            "available_ram_gb": status.available_ram_gb,
            "used_ram_gb": status.used_ram_gb,
            "used_ram_percent": status.used_ram_percent,
            "safety_margin_gb": status.safety_margin_gb,
            "allocated_buffer_ram_gb": status.allocated_buffer_ram_gb,
            "optimal_window_size": status.optimal_window_size,
            "gpu_total_vram_mb": status.gpu_total_vram_mb,
            "gpu_allocated_vram_mb": status.gpu_allocated_vram_mb,
            "gpu_available_vram_mb": status.gpu_available_vram_mb
        }
    }

@app.post("/api/ingest/url")
def api_scrape_url(req: ScrapeRequest):
    """Cào nội dung văn bản từ link trang web bất kỳ."""
    try:
        data = scrape_url(req.url)
        return {"success": True, "data": data}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/ingest/file")
async def api_upload_file(file: UploadFile = File(...)):
    """Tải lên tệp tài liệu (.docx, .pdf, .txt, .md) và trích xuất nội dung."""
    file_path = UPLOAD_DIR / file.filename
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        extracted = extract_from_file(file_path, file.filename)
        return {"success": True, "data": extracted}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Lỗi đọc file: {str(e)}")
    finally:
        if file_path.exists():
            try:
                file_path.unlink()
            except Exception:
                pass

@app.post("/api/ingest/format-script")
def api_format_script(req: FormatScriptRequest):
    """Tự động phân tách lời thoại và gán vai nhân vật chuẩn kịch bản sách nói."""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Văn bản không được để trống.")
    try:
        formatted = format_dialogue_script(req.text)
        return {
            "success": True,
            "formatted_text": formatted,
            "word_count": len(formatted.split()),
            "character_count": len(formatted)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi định dạng kịch bản: {str(e)}")

# =============================================================================
# 2. QUẢN LÝ DỰ ÁN & PHÂN TÍCH KỊCH BẢN (PROJECTS & TIMELINE)
# =============================================================================

@app.get("/api/projects")
def list_projects(db: Session = Depends(get_db)):
    projects = db.query(Project).order_by(Project.id.desc()).all()
    return {"projects": [p.to_dict() for p in projects]}

@app.post("/api/projects")
def create_project(data: Dict[str, Any], db: Session = Depends(get_db)):
    title = data.get("title", "Kịch bản Mới")
    content = data.get("content", "").strip()
    source_type = data.get("source_type", "direct")
    source_ref = data.get("source_ref", "")

    if not content:
        raise HTTPException(status_code=400, detail="Nội dung kịch bản không được để trống.")

    proj = Project(
        title=title,
        source_type=source_type,
        source_ref=source_ref,
        raw_content=content,
        status="draft"
    )
    db.add(proj)
    db.commit()
    db.refresh(proj)
    return {"success": True, "project": proj.to_dict()}

@app.get("/api/projects/{project_id}")
def get_project_details(project_id: int, db: Session = Depends(get_db)):
    proj = db.query(Project).filter(Project.id == project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    latest_master = proj.masters[0].to_dict() if proj.masters else None
    return {
        "project": proj.to_dict(),
        "segments": [s.to_dict() for s in proj.segments],
        "master": latest_master
    }

@app.post("/api/projects/{project_id}/analyze")
def analyze_project_script(project_id: int, db: Session = Depends(get_db)):
    """Bước 2: Phân tách kịch bản qua AudiobookOrchestrator."""
    try:
        segments = AudiobookOrchestrator.analyze_script(project_id, db)
        return {"success": True, "segments_count": len(segments), "segments": segments}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/projects/{project_id}/update-segments")
def update_project_segments(project_id: int, req: UpdateSegmentsRequest, db: Session = Depends(get_db)):
    """Cập nhật các chỉnh sửa từ người dùng trên bảng timeline."""
    proj = db.query(Project).filter(Project.id == project_id).first()
    if not proj:
        raise HTTPException(status_code=404, detail="Không tìm thấy dự án.")

    db.query(TimelineSegment).filter(TimelineSegment.project_id == project_id).delete()

    for idx, item in enumerate(req.segments):
        seg = TimelineSegment(
            project_id=project_id,
            segment_order=idx,
            character=item.get("character", "Người dẫn chuyện"),
            voice_name=item.get("voice_name", "Minh Quân"),
            archetype=item.get("archetype", "Resonant Tenor"),
            emotion=item.get("emotion", "neutral"),
            intensity=float(item.get("intensity", 0.0)),
            calibrated_gain=float(item.get("calibrated_gain", 1.0)),
            decoding_temperature=float(item.get("decoding_temperature", 0.40)),
            conditioning_mode=item.get("conditioning_mode", "orthogonal_adapter"),
            text=item.get("text", ""),
            applied_text=item.get("applied_text", item.get("text", "")),
            valence=item.get("valence"),
            arousal=item.get("arousal"),
            confidence=item.get("confidence"),
            gating_weight=item.get("gating_weight")
        )
        db.add(seg)

    db.commit()
    updated_segs = db.query(TimelineSegment).filter(TimelineSegment.project_id == project_id).order_by(TimelineSegment.segment_order).all()
    return {"success": True, "segments": [s.to_dict() for s in updated_segs]}

# =============================================================================
# 3. TỔNG HỢP ÂM THANH SÁCH NÓI (TTS SYNTHESIS & STREAMING)
# =============================================================================

# Bộ lưu trữ tiến độ tổng hợp thời gian thực theo project_id
synthesis_progress: Dict[int, Dict[str, Any]] = {}

@app.get("/api/projects/{project_id}/progress")
def get_synthesis_progress(project_id: int):
    """Lấy thông tin tiến độ tổng hợp câu thoại thời gian thực."""
    return synthesis_progress.get(project_id, {
        "status": "idle",
        "current": 0,
        "total": 0,
        "percent": 0,
        "message": "Sẵn sàng"
    })

@app.post("/api/projects/{project_id}/synthesize")
def synthesize_project(project_id: int, req: Optional[Dict[str, Any]] = None, db: Session = Depends(get_db)):
    """Bước 3: Tổng hợp toàn bộ kịch bản sách nói qua AudiobookOrchestrator."""
    cond_mode = (req or {}).get("conditioning_mode", "orthogonal_adapter")

    def on_progress(current: int, total: int, message: str, percent: int):
        synthesis_progress[project_id] = {
            "status": "processing",
            "current": current,
            "total": total,
            "percent": percent,
            "message": message
        }

    synthesis_progress[project_id] = {
        "status": "processing",
        "current": 0,
        "total": 0,
        "percent": 5,
        "message": f"Đang chuẩn bị Hàng đợi Đệm RAM Động & nạp mô hình TTS ({cond_mode})..."
    }

    try:
        master_result = AudiobookOrchestrator.synthesize_project(
            project_id=project_id,
            db=db,
            progress_callback=on_progress,
            conditioning_mode=cond_mode
        )
        synthesis_progress[project_id] = {
            "status": "done",
            "current": len(master_result.get("segments", [])),
            "total": len(master_result.get("segments", [])),
            "percent": 100,
            "message": "Hoàn tất tổng hợp sách nói!"
        }
        return {"success": True, "master": master_result}
    except Exception as e:
        synthesis_progress[project_id] = {
            "status": "error",
            "current": 0,
            "total": 0,
            "percent": 0,
            "message": f"Lỗi tổng hợp: {str(e)}"
        }
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/audio/{filename}")
def stream_audio(filename: str):
    """Phát file âm thanh trực tiếp (audio streaming)."""
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp âm thanh.")
    return FileResponse(str(file_path), media_type="audio/wav", filename=filename)

@app.get("/api/audio/{filename}/spectrogram")
def get_audio_spectrogram(filename: str):
    """Trích xuất và trả về ma trận Mel-Spectrogram chuẩn hóa phục vụ hiển thị Canvas thác nước."""
    file_path = OUTPUT_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp âm thanh.")

    cache_file = OUTPUT_DIR / f"{filename}.spec.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    try:
        import soundfile as sf
        import librosa
        import numpy as np

        y, sr = sf.read(str(file_path))
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        dur = len(y) / sr

        # Hạ tần lấy mẫu xuống 12kHz để tính toán tức thời (< 0.8s)
        target_sr = 12000
        step = max(1, sr // target_sr)
        y_sub = y[::step].astype(np.float32)
        sr_sub = sr // step

        hop_length = int(0.08 * sr_sub) # 80ms mỗi frame
        n_mels = 48
        fmax = 6000

        mel = librosa.feature.melspectrogram(
            y=y_sub,
            sr=sr_sub,
            n_mels=n_mels,
            fmin=0,
            fmax=fmax,
            hop_length=hop_length
        )
        mel_db = librosa.power_to_db(mel, ref=np.max)
        norm_mel = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0)

        res = {
            "filename": filename,
            "duration_s": round(dur, 2),
            "n_mels": n_mels,
            "fmin": 0,
            "fmax": fmax,
            "frames": norm_mel.shape[1],
            "hop_s": 0.08,
            "matrix": np.round(norm_mel, 2).tolist()
        }

        try:
            cache_file.write_text(json.dumps(res), encoding="utf-8")
        except Exception:
            pass

        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi tính toán Mel-Spectrogram: {str(e)}")

# Gắn kết Frontend Static Files

@app.get("/favicon.ico", include_in_schema=False)
def get_favicon():
    here = Path(__file__).resolve().parent
    fav_candidates = [
        FRONTEND_DIR / "favicon.ico",
        FRONTEND_DIR / "dist" / "favicon.ico",
        FRONTEND_DIR / "public" / "favicon.ico",
        here / "static" / "favicon.ico",
        here / "favicon.ico"
    ]
    for p in fav_candidates:
        if p.exists():
            return FileResponse(str(p), media_type="image/x-icon")
    from fastapi.responses import Response
    return Response(content=b"", media_type="image/x-icon", status_code=204)

from fastapi.staticfiles import StaticFiles
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)
