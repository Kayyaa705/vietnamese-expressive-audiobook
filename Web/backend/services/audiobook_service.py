"""
Dịch vụ Điều phối Sản xuất Sách nói Toàn diện (Audiobook Production Orchestrator Service).
Kết nối lỏng (Decoupled Orchestrator):
Ingest Service -> Emotion Analyzer Factory -> Dynamic RAM Buffer -> TTS Factory -> Database Repository.
"""
import sys
import os
import json
from pathlib import Path
from typing import Dict, Any, List
from sqlalchemy.orm import Session

from core.config import OUTPUT_DIR
from engines.tts_factory import get_tts_engine
from engines.emotion_factory import get_emotion_analyzer
from services.dynamic_buffer import global_memory_manager
from database import Project, TimelineSegment, AudiobookMaster

class AudiobookOrchestrator:
    """Điều phối toàn bộ quy trình sản xuất sách nói chuẩn Clean Architecture."""

    @staticmethod
    def analyze_script(project_id: int, db: Session) -> List[Dict[str, Any]]:
        """Phân tích kịch bản bằng bộ Emotion Analyzer hiện hành."""
        proj = db.query(Project).filter(Project.id == project_id).first()
        if not proj:
            raise ValueError("Không tìm thấy dự án.")

        analyzer = get_emotion_analyzer()
        print(f"[Orchestrator] Sử dụng bộ phân tích cảm xúc: '{analyzer.name}'...")
        raw_units = analyzer.analyze_script(proj.raw_content)

        # Xóa các segment cũ
        db.query(TimelineSegment).filter(TimelineSegment.project_id == project_id).delete()

        created_segments = []
        for item in raw_units:
            seg = TimelineSegment(
                project_id=project_id,
                segment_order=item["segment_order"],
                character=item["character"],
                voice_name=item["voice_name"],
                archetype=item["archetype"],
                emotion=item["emotion"],
                intensity=item["intensity"],
                calibrated_gain=item["calibrated_gain"],
                decoding_temperature=item["decoding_temperature"],
                text=item["text"],
                applied_text=item.get("applied_text", item["text"]),
                valence=item.get("valence"),
                arousal=item.get("arousal"),
                confidence=item.get("confidence"),
                gating_weight=item.get("gating_weight")
            )
            db.add(seg)
            created_segments.append(seg)

        proj.status = "analyzed"
        db.commit()
        return [s.to_dict() for s in created_segments]

    @staticmethod
    def synthesize_project(
        project_id: int,
        db: Session,
        engine_name: str = None,
        progress_callback: Any = None,
        conditioning_mode: str = "orthogonal_adapter"
    ) -> Dict[str, Any]:
        """Tổng hợp sách nói bằng động cơ TTS hiện hành qua Hàng đợi Đệm RAM Động."""
        proj = db.query(Project).filter(Project.id == project_id).first()
        if not proj:
            raise ValueError("Không tìm thấy dự án.")

        segs = db.query(TimelineSegment).filter(TimelineSegment.project_id == project_id).order_by(TimelineSegment.segment_order).all()
        if not segs:
            raise ValueError("Dự án chưa có phân đoạn câu thoại. Vui lòng phân tích trước.")

        seg_dicts = []
        for s in segs:
            d = s.to_dict()
            if conditioning_mode and (not d.get("conditioning_mode") or d.get("conditioning_mode") == "orthogonal_adapter"):
                d["conditioning_mode"] = conditioning_mode
            seg_dicts.append(d)

        tts_engine = get_tts_engine(engine_name)
        print(f"[Orchestrator] Khởi động tổng hợp bằng Động cơ: '{tts_engine.name}' (Kỹ thuật: '{conditioning_mode}')...")

        # Gọi động cơ tổng hợp với callback tiến độ
        result = tts_engine.synthesize_full_audiobook(
            project_id=project_id,
            segments=seg_dicts,
            output_dir=OUTPUT_DIR,
            progress_callback=progress_callback
        )

        # Cập nhật thông tin phân đoạn trong DB
        for res_seg in result["segments"]:
            db_seg = db.query(TimelineSegment).filter(
                TimelineSegment.project_id == project_id,
                TimelineSegment.segment_order == res_seg["segment_order"]
            ).first()
            if db_seg:
                db_seg.audio_path = res_seg["clip_filename"]
                db_seg.duration_s = res_seg["duration_s"]
                db_seg.applied_text = res_seg.get("applied_text", db_seg.text)
                if "valence" in res_seg:
                    db_seg.valence = res_seg["valence"]
                if "arousal" in res_seg:
                    db_seg.arousal = res_seg["arousal"]
                if "confidence" in res_seg:
                    db_seg.confidence = res_seg["confidence"]
                if "gating_weight" in res_seg:
                    db_seg.gating_weight = res_seg["gating_weight"]
                if "rms_dynamic_db" in res_seg:
                    db_seg.rms_dynamic_db = res_seg["rms_dynamic_db"]

        # Lưu bản ghi Master Audiobook
        master_record = AudiobookMaster(
            project_id=project_id,
            master_wav_path=result["master_filename"],
            total_duration_s=result["total_duration_s"],
            rtf=result["rtf"],
            f0_contour_json=json.dumps(result["f0_contour"]),
            rms_profile_json=json.dumps(result["rms_profile"]),
            emotion_distribution_json=json.dumps(result["emotion_distribution"])
        )
        db.add(master_record)
        proj.status = "synthesized"
        db.commit()

        return result

