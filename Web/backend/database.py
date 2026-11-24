"""
Cơ sở dữ liệu SQLite quản lý Kịch bản & Sách nói (Audiobook Studio Database).
Sử dụng SQLAlchemy 2.0 ORM với tệp cơ sở dữ liệu studio.db cục bộ.
"""
import sys
import os
import json
from datetime import datetime
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, ForeignKey, text
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

DB_PATH = Path(__file__).resolve().parent / "audiobook_studio.db"
ENGINE = create_engine(f"sqlite:///{DB_PATH}", echo=False, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=ENGINE)
Base = declarative_base()

class Project(Base):
    """Bảng lưu trữ kịch bản truyện & dự án sản xuất."""
    __tablename__ = "projects"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    title = Column(String(255), nullable=False)
    source_type = Column(String(50), default="direct") # 'url', 'file', 'direct'
    source_ref = Column(String(500), nullable=True)     # URL hoặc tên file
    raw_content = Column(Text, nullable=False)
    status = Column(String(50), default="draft")        # 'draft', 'analyzed', 'synthesized'
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    segments = relationship("TimelineSegment", back_populates="project", cascade="all, delete-orphan", order_by="TimelineSegment.segment_order")
    masters = relationship("AudiobookMaster", back_populates="project", cascade="all, delete-orphan", order_by="AudiobookMaster.id.desc()")

    def to_dict(self):
        return {
            "id": self.id,
            "title": self.title,
            "source_type": self.source_type,
            "source_ref": self.source_ref,
            "raw_content": self.raw_content,
            "status": self.status,
            "segments_count": len(self.segments),
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else ""
        }

class TimelineSegment(Base):
    """Bảng lưu trữ từng phân đoạn câu thoại kịch bản kèm tham số cảm xúc."""
    __tablename__ = "timeline_segments"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    segment_order = Column(Integer, nullable=False)
    character = Column(String(100), default="Người dẫn chuyện")
    voice_name = Column(String(100), default="Minh Quân")
    archetype = Column(String(100), default="Resonant Tenor")
    emotion = Column(String(50), default="neutral")
    intensity = Column(Float, default=0.0)
    calibrated_gain = Column(Float, default=1.0)
    decoding_temperature = Column(Float, default=0.40)
    conditioning_mode = Column(String(50), default="orthogonal_adapter")
    text = Column(Text, nullable=False)
    applied_text = Column(Text, nullable=True)
    audio_path = Column(String(500), nullable=True)
    duration_s = Column(Float, nullable=True)
    f0_mean = Column(Float, nullable=True)
    f0_range = Column(Float, nullable=True)
    rms_dynamic_db = Column(Float, nullable=True)
    valence = Column(Float, nullable=True)
    arousal = Column(Float, nullable=True)
    gating_weight = Column(Float, nullable=True)
    confidence = Column(Float, nullable=True)

    project = relationship("Project", back_populates="segments")

    def to_dict(self):
        return {
            "id": self.id,
            "project_id": self.project_id,
            "segment_order": self.segment_order,
            "character": self.character,
            "voice_name": self.voice_name,
            "archetype": self.archetype,
            "emotion": self.emotion,
            "intensity": self.intensity,
            "calibrated_gain": self.calibrated_gain,
            "decoding_temperature": self.decoding_temperature,
            "conditioning_mode": self.conditioning_mode or "orthogonal_adapter",
            "text": self.text,
            "applied_text": self.applied_text or self.text,
            "audio_path": self.audio_path,
            "duration_s": self.duration_s,
            "f0_mean": self.f0_mean,
            "f0_range": self.f0_range,
            "rms_dynamic_db": self.rms_dynamic_db,
            "valence": self.valence,
            "arousal": self.arousal,
            "gating_weight": self.gating_weight,
            "confidence": self.confidence
        }

class AudiobookMaster(Base):
    """Bảng lưu trữ thành phẩm sách nói ghép nối hoàn chỉnh và đặc trưng âm học."""
    __tablename__ = "audiobook_masters"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    project_id = Column(Integer, ForeignKey("projects.id"), nullable=False)
    master_wav_path = Column(String(500), nullable=False)
    total_duration_s = Column(Float, nullable=False)
    rtf = Column(Float, default=1.0)
    f0_contour_json = Column(Text, nullable=True)       # Danh sách điểm [time_s, f0_hz]
    rms_profile_json = Column(Text, nullable=True)      # Danh sách điểm [time_s, rms_db]
    emotion_distribution_json = Column(Text, nullable=True) # Dict {emotion: count}
    created_at = Column(DateTime, default=datetime.utcnow)

    project = relationship("Project", back_populates="masters")

    def to_dict(self):
        return {
            "id": self.id,
            "project_id": self.project_id,
            "master_filename": self.master_wav_path,
            "master_wav_path": self.master_wav_path,
            "master_audio_url": f"/api/audio/{self.master_wav_path}",
            "total_duration_s": round(self.total_duration_s, 2),
            "rtf": round(self.rtf, 3),
            "f0_contour": json.loads(self.f0_contour_json) if self.f0_contour_json else [],
            "rms_profile": json.loads(self.rms_profile_json) if self.rms_profile_json else [],
            "emotion_distribution": json.loads(self.emotion_distribution_json) if self.emotion_distribution_json else {},
            "created_at": self.created_at.strftime("%Y-%m-%d %H:%M:%S") if self.created_at else ""
        }

def init_db():
    Base.metadata.create_all(bind=ENGINE)
    # Tự động di chuyển lược đồ (Schema Migration) cho các cột mới nếu bảng đã tồn tại từ trước
    try:
        with ENGINE.connect() as conn:
            for col_name, col_type in [
                ("valence", "FLOAT"),
                ("arousal", "FLOAT"),
                ("gating_weight", "FLOAT"),
                ("confidence", "FLOAT")
            ]:
                try:
                    conn.execute(text(f"ALTER TABLE timeline_segments ADD COLUMN {col_name} {col_type}"))
                    conn.commit()
                except Exception:
                    pass
    except Exception as e:
        print(f"[Database] Lưu ý kiểm tra schema: {e}")
    print(f"Cơ sở dữ liệu SQLite đã khởi tạo tại: {DB_PATH}")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

if __name__ == "__main__":
    init_db()
