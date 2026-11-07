import React, { useEffect, useRef, useState } from 'react';
import WaveSurfer from 'wavesurfer.js';
import { api } from '../services/api';
import F0ContourChart from './visualizations/F0ContourChart';
import EmotionRadarChart from './visualizations/EmotionRadarChart';
import RMSDynamicChart from './visualizations/RMSDynamicChart';
import AcousticMetricsCard from './visualizations/AcousticMetricsCard';
import ValenceArousalPlane from './visualizations/ValenceArousalPlane';
import CharacterPaceAllocationChart from './visualizations/CharacterPaceAllocationChart';
import MelSpectrogramChart from './visualizations/MelSpectrogramChart';
import MultimodalGatingFlowChart from './visualizations/MultimodalGatingFlowChart';
import SpeechTempoChart from './visualizations/SpeechTempoChart';
import EmotionAlignmentMatrix from './visualizations/EmotionAlignmentMatrix';
import ResourceLatencyChart from './visualizations/ResourceLatencyChart';

export default function Step3_Studio({ master, onBack }) {
  const waveformRef = useRef(null);
  const wavesurferInstance = useRef(null);
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentSec, setCurrentSec] = useState(0);
  const [currentTime, setCurrentTime] = useState('00:00');
  const [totalTime, setTotalTime] = useState('00:00');
  const [viewMode, setViewMode] = useState('studio'); // 'studio' | 'research'

  useEffect(() => {
    const filename = master?.master_filename || master?.master_wav_path;
    if (!filename || !waveformRef.current) return;

    if (wavesurferInstance.current) {
      wavesurferInstance.current.destroy();
    }

    const ws = WaveSurfer.create({
      container: waveformRef.current,
      waveColor: '#d1d5db',
      progressColor: '#111827',
      cursorColor: '#000000',
      barWidth: 2,
      barRadius: 2,
      cursorWidth: 1,
      height: 64,
      barGap: 2,
      url: api.getAudioUrl(filename),
    });

    ws.on('ready', () => {
      const dur = ws.getDuration();
      setTotalTime(formatTime(dur));
    });

    ws.on('audioprocess', () => {
      const cur = ws.getCurrentTime();
      setCurrentSec(cur);
      setCurrentTime(formatTime(cur));
    });

    ws.on('seeking', () => {
      const cur = ws.getCurrentTime();
      setCurrentSec(cur);
      setCurrentTime(formatTime(cur));
    });

    ws.on('finish', () => {
      setIsPlaying(false);
    });

    wavesurferInstance.current = ws;

    return () => {
      ws.destroy();
    };
  }, [master]);

  const togglePlay = () => {
    if (!wavesurferInstance.current) return;
    wavesurferInstance.current.playPause();
    setIsPlaying(wavesurferInstance.current.isPlaying());
  };

  const handleSeek = (targetSec) => {
    if (!wavesurferInstance.current) return;
    const dur = wavesurferInstance.current.getDuration();
    if (dur > 0) {
      wavesurferInstance.current.seekTo(targetSec / dur);
      setCurrentSec(targetSec);
      setCurrentTime(formatTime(targetSec));
    }
  };

  const formatTime = (sec) => {
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    return `${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  };

  const activeFilename = master?.master_filename || master?.master_wav_path;

  return (
    <section className="space-y-8">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-lg font-bold text-gray-900 uppercase">
            BƯỚC 3: PHÒNG THU ÂM HỌC & TRỰC QUAN HÓA TOÀN DIỆN
          </h2>
          <p className="text-sm text-gray-500">
            Hệ thống phân tích âm học 6 chủ đề chuẩn mực: Dải cao độ F₀, Phân bố cảm xúc, Không gian 2D Valence-Arousal, Nhịp điệu đa nhân vật và Quang phổ Mel-Spectrogram.
          </p>
        </div>

        <div className="flex space-x-3 text-xs">
          <button
            onClick={onBack}
            className="px-4 py-2 border border-gray-300 text-gray-700 font-semibold rounded hover:bg-gray-50"
          >
            &larr; Hiệu chỉnh lại Tham số
          </button>
          <a
            href={api.getAudioUrl(activeFilename || '')}
            download
            className="px-4 py-2 bg-black text-white font-semibold rounded hover:bg-gray-800 flex items-center space-x-1"
          >
            <span>Tải File WAV Master</span>
          </a>
        </div>
      </div>

      {/* Master Waveform & Spectrogram Player Deck */}
      <div className="space-y-4">
        <div className="border border-gray-200 rounded-lg p-6 bg-white shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-3">
              <button
                onClick={togglePlay}
                className="w-10 h-10 rounded-full bg-black text-white flex items-center justify-center font-bold text-sm hover:scale-105 transition cursor-pointer"
              >
                {isPlaying ? '❚❚' : '▶'}
              </button>
              <div>
                <p className="text-xs font-semibold text-gray-500 uppercase tracking-wider">
                  Trình Phát Sách Nói Hoàn Chỉnh (Master Audio Player)
                </p>
                <p className="text-sm font-bold text-gray-900">
                  Dự án #{master?.project_id} ({master?.total_duration_s}s — RTF {master?.rtf}x)
                </p>
              </div>
            </div>

            <div className="text-right text-xs font-mono font-medium text-gray-600">
              <span className="font-bold text-black">{currentTime}</span> / <span>{totalTime}</span>
            </div>
          </div>

          <div ref={waveformRef} className="w-full bg-gray-50 rounded border border-gray-100 p-2 cursor-pointer" />
          <p className="text-[11px] text-gray-400 text-center">
            Nhấp chuột trực tiếp lên dạng sóng hoặc quang phổ để di chuyển đến vị trí cần nghe.
          </p>
        </div>

        {/* Mel-Spectrogram Waterfall Canvas (Đồng bộ thời gian thực) */}
        <MelSpectrogramChart
          filename={activeFilename}
          duration={master?.total_duration_s || 0}
          currentTime={currentSec}
          onSeek={handleSeek}
        />
      </div>

      {/* Khu Vực Phân Tích & Đối Sánh Chuyên Sâu (2 Chế Độ Xem Phân Tầng) */}
      <div className="space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between border-b border-gray-200 pb-3 gap-3">
          <div className="flex items-center space-x-3">
            <h3 className="text-sm font-bold uppercase tracking-wider text-gray-900">
              Bảng Phân Tích & Đối Sánh Chuyên Sâu
            </h3>
            
            {/* View Mode Toggle Pill */}
            <div className="inline-flex p-0.5 bg-gray-100 rounded-lg border border-gray-200 text-xs font-semibold">
              <button
                onClick={() => setViewMode('studio')}
                className={`px-3 py-1.5 rounded-md transition cursor-pointer ${
                  viewMode === 'studio'
                    ? 'bg-white text-black shadow-xs font-bold'
                    : 'text-gray-500 hover:text-gray-900'
                }`}
              >
                Chế Độ Phòng Thu (6 Khối Âm Học)
              </button>
              <button
                onClick={() => setViewMode('research')}
                className={`px-3 py-1.5 rounded-md transition cursor-pointer flex items-center space-x-1.5 ${
                  viewMode === 'research'
                    ? 'bg-black text-white shadow-xs font-bold'
                    : 'text-gray-500 hover:text-gray-900'
                }`}
              >
                <span>Chẩn Đoán KLTN (4 Khối Đóng Góp Mới)</span>
                <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 inline-block animate-pulse"></span>
              </button>
            </div>
          </div>

          <span className="text-xs text-gray-400">
            {viewMode === 'studio' 
              ? 'Thẩm định chất lượng: F₀, RMS, 2D Russell & Nhịp điệu' 
              : 'Đóng góp khoa học: Cổng Gating g(L), Speech Tempo & SupCon'}
          </span>
        </div>

        {/* Chế Độ 1: Chế Độ Phòng Thu Chuẩn Mực */}
        {viewMode === 'studio' && (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* 1. F0 Pitch Contour */}
            <F0ContourChart f0Points={master?.f0_contour} f0Stats={master?.acoustic_stats} />

            {/* 2. Emotion Radar */}
            <EmotionRadarChart distribution={master?.emotion_distribution} />

            {/* 3. RMS Dynamic Profile */}
            <RMSDynamicChart rmsProfile={master?.rms_profile} dynamicRangeDb={master?.acoustic_stats?.dynamic_range_db} />

            {/* 4. 2D Valence - Arousal Circumplex Plane */}
            <ValenceArousalPlane segments={master?.segments} />

            {/* 5. Character Pace & Voice Allocation */}
            <CharacterPaceAllocationChart segments={master?.segments} totalDuration={master?.total_duration_s} />

            {/* 6. Academic Technical Metrics & Playlist */}
            <AcousticMetricsCard master={master} />
          </div>
        )}

        {/* Chế Độ 2: Chẩn Đoán Nghiên Cứu Chuyên Sâu KLTN */}
        {viewMode === 'research' && (
          <div className="space-y-6">
            {/* Hàng 1: Cổng Gating Đa Phương Thức & Biến Thiên Nhịp Điệu */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* 1. Multimodal Gating Flow Chart */}
              <MultimodalGatingFlowChart segments={master?.segments} />

              {/* 2. Speech Tempo & Temporal Prosody Chart */}
              <SpeechTempoChart segments={master?.segments} />
            </div>

            {/* Hàng 2: Ma Trận Căn Chỉnh Cảm Xúc SupCon & Giám Sát Tài Nguyên GPU RTX 2050 */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              {/* 3. Emotion Alignment & Confusion Matrix Heatmap */}
              <EmotionAlignmentMatrix segments={master?.segments} />

              {/* 4. GPU RTF & Buffer Latency Monitor */}
              <ResourceLatencyChart master={master} segments={master?.segments} />
            </div>
          </div>
        )}
      </div>
    </section>
  );
}

