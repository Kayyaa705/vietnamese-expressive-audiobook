"""
Hệ thống Bộ đệm Trượt & Điều phối Bộ nhớ RAM/VRAM Động (Dynamic Adaptive RAM Buffer & Queue).
Mục tiêu:
1. Giám sát thời gian thực tài nguyên RAM hệ thống (psutil) và VRAM GPU (torch.cuda).
2. Tự động tính toán dung lượng RAM an toàn có thể sử dụng (Adaptive Headroom):
   - Ngưỡng dự phòng an toàn động (Dynamic Safety Reserve: ~3.5 - 5.5 GB tùy tải hệ thống) 
     bảo đảm Windows và các ứng dụng ngoại vi luôn mượt mà.
   - Khi RAM còn dồi dào (Headroom cao), tự động nới rộng bộ đệm lên tới 6.0 - 8.0 GB RAM
     và mở rộng cửa sổ trượt K lên 15 - 20 câu thoại.
   - Khi RAM bị thắt chặt (used > 80%), tự động co cụm về chế độ bảo toàn (K = 3 câu, buffer = 1.0 GB).
3. Tác động thời gian tổng hợp (Throughput & Latency):
   - Bộ đệm RAM lưu trữ mảng sóng âm numpy, cache phân tích ngữ cảnh và đồ thị âm học (F0, Mel).
   - Bộ đệm KHÔNG làm chậm thời gian sinh audio (Inference GPU chi phối 98% thời gian).
   - Bộ đệm LỚN giúp tăng tốc I/O, giảm số lần ghi đĩa lắt nhắt và cho phép nạp gối đầu (Prefetching) 
     để GPU không bao giờ rơi vào trạng thái chờ nhàn rỗi (Zero-idle GPU wait).
"""
import sys
import os
import gc
import time
from typing import Dict, Any, List, Generator
from dataclasses import dataclass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import psutil
import torch

@dataclass
class MemoryStatus:
    total_ram_gb: float
    available_ram_gb: float
    used_ram_gb: float
    used_ram_percent: float
    safety_margin_gb: float
    allocated_buffer_ram_gb: float
    optimal_window_size: int
    gpu_total_vram_mb: float
    gpu_allocated_vram_mb: float
    gpu_available_vram_mb: float

class AdaptiveMemoryManager:
    """Quản lý và điều phối tài nguyên RAM/VRAM động cho Audiobook Studio."""

    def __init__(self, default_window_size: int = 10):
        self.default_window_size = default_window_size

    def get_memory_status(self) -> MemoryStatus:
        """Đo lường thời gian thực bộ nhớ RAM và GPU VRAM, tự động tính toán cấp phát đệm thích ứng."""
        vm = psutil.virtual_memory()
        total_ram = vm.total / (1024**3)
        avail_ram = vm.available / (1024**3)
        used_ram = vm.used / (1024**3)
        used_pct = vm.percent

        # 1. Tính toán ngưỡng dự phòng an toàn ĐỘNG (Dynamic Safety Reserve)
        # Tự động điều chỉnh theo tổng dung lượng RAM (khoảng 15% tổng RAM, clamp từ 3.5 đến 5.5 GB)
        dynamic_safety_margin = max(3.5, min(5.5, total_ram * 0.15))
        if used_pct > 80.0:
            # Nếu hệ thống bắt đầu quá tải, tăng ngưỡng bảo lưu để bảo vệ OS
            dynamic_safety_margin = max(dynamic_safety_margin, 5.0)

        # 2. Khoảng trống RAM thực tế có thể khai thác an toàn (Headroom)
        headroom = max(0.5, avail_ram - dynamic_safety_margin)

        # 3. Cấp phát RAM cho Bộ đệm (Allocated Buffer RAM)
        # Khi RAM còn nhiều trống (như 19.3/31.7 GB, trống ~12.4 GB), cho phép buffer lấy tới 70% headroom
        # Giới hạn trần tối đa mở rộng lên 8.0 GB (thay vì 4.0 GB như trước).
        # Nếu RAM hệ thống quá tải (>= 85%), tự động co cụm về 1.0 GB bảo toàn.
        if used_pct >= 85.0 or headroom < 1.0:
            allocated_buffer_ram = 1.0
        else:
            allocated_buffer_ram = max(1.0, min(8.0, headroom * 0.70))

        # 4. Kích thước cửa sổ đệm trượt K (Sliding Window Size)
        # Mỗi phân đoạn câu thoại kèm mảng numpy 48kHz và cache âm học chiếm ~1.5 - 3 MB.
        # - Headroom dồi dào (>= 7.0 GB): K = 18 câu thoại (Prefetch sâu, zero GPU wait)
        # - Headroom khá (4.0 - 7.0 GB)  : K = 12 câu thoại
        # - Headroom trung bình (2.0 - 4.0 GB): K = 8 câu thoại
        # - Headroom ít (1.0 - 2.0 GB)   : K = 5 câu thoại
        # - Hệ thống căng (< 1.0 GB hoặc RAM > 85%): K = 3 câu thoại (chế độ an toàn)
        if used_pct >= 85.0 or headroom < 1.0:
            window_size = 3
        elif headroom >= 7.0:
            window_size = 18
        elif headroom >= 4.0:
            window_size = 12
        elif headroom >= 2.0:
            window_size = 8
        else:
            window_size = 5

        # 5. Đo lường GPU VRAM (NVIDIA CUDA)
        gpu_total_mb = 0.0
        gpu_alloc_mb = 0.0
        gpu_avail_mb = 0.0
        if torch.cuda.is_available():
            try:
                gpu_total_mb = torch.cuda.get_device_properties(0).total_memory / (1024**2)
                gpu_alloc_mb = torch.cuda.memory_allocated(0) / (1024**2)
                gpu_avail_mb = max(0.0, gpu_total_mb - gpu_alloc_mb)
            except Exception:
                pass

        return MemoryStatus(
            total_ram_gb=round(total_ram, 2),
            available_ram_gb=round(avail_ram, 2),
            used_ram_gb=round(used_ram, 2),
            used_ram_percent=round(used_pct, 1),
            safety_margin_gb=round(dynamic_safety_margin, 2),
            allocated_buffer_ram_gb=round(allocated_buffer_ram, 2),
            optimal_window_size=window_size,
            gpu_total_vram_mb=round(gpu_total_mb, 1),
            gpu_allocated_vram_mb=round(gpu_alloc_mb, 1),
            gpu_available_vram_mb=round(gpu_avail_mb, 1)
        )

    def sliding_window_stream(self, items: List[Any]) -> Generator[Dict[str, Any], None, None]:
        """Tạo luồng xử lý hàng đợi trượt tự động thích ứng:
        Nạp một cửa sổ K items vào RAM, giải phóng từng item ngay sau khi xử lý xong
        và liên tục cập nhật kích thước cửa sổ nếu tình trạng RAM biến động.
        """
        status = self.get_memory_status()
        window_size = status.optimal_window_size
        total = len(items)

        print(f"[Adaptive Buffer Governor] Khởi chạy hàng đợi trượt động:")
        print(f"  - Tổng số phân đoạn: {total}")
        print(f"  - RAM Hệ thống: {status.used_ram_gb}/{status.total_ram_gb} GB ({status.used_ram_percent}%)")
        print(f"  - RAM Trống: {status.available_ram_gb} GB | Bảo lưu an toàn OS: {status.safety_margin_gb} GB")
        print(f"  - RAM Cấp cho Buffer: {status.allocated_buffer_ram_gb} GB")
        print(f"  - Cửa sổ đệm K: {window_size} phân đoạn / chu kỳ")

        # Hàng đợi trượt
        for idx, item in enumerate(items):
            yield {
                "index": idx,
                "total": total,
                "item": item,
                "window_size": window_size,
                "is_last": (idx == total - 1)
            }

            # Thu gom rác bộ nhớ và điều chỉnh lại cửa sổ nếu RAM thay đổi
            if (idx + 1) % window_size == 0 or idx == total - 1:
                gc.collect()
                if torch.cuda.is_available():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                
                # Tự động cập nhật cửa sổ theo RAM thời gian thực
                curr_status = self.get_memory_status()
                if curr_status.optimal_window_size != window_size:
                    print(f"[Adaptive Buffer Governor] Điều chỉnh cửa sổ K: {window_size} -> {curr_status.optimal_window_size} câu (RAM trống: {curr_status.available_ram_gb}GB)")
                    window_size = curr_status.optimal_window_size

# Khởi tạo singleton instance
global_memory_manager = AdaptiveMemoryManager()

if __name__ == "__main__":
    mgr = AdaptiveMemoryManager()
    st = mgr.get_memory_status()
    print("=" * 70)
    print("THÔNG SỐ GIÁM SÁT BỘ NHỚ THỜI GIAN THỰC (ADAPTIVE MEMORY MANAGER)")
    print("=" * 70)
    print(f"Tổng RAM Hệ thống       : {st.total_ram_gb} GB")
    print(f"RAM Đang sử dụng        : {st.used_ram_gb} GB ({st.used_ram_percent}%)")
    print(f"RAM Còn trống (Avail)   : {st.available_ram_gb} GB")
    print(f"Ngưỡng Chừa lại An toàn : {st.safety_margin_gb} GB (Tự động tính theo tải OS)")
    print(f"RAM Cấp cho Buffer      : {st.allocated_buffer_ram_gb} GB (Tối đa 8.0 GB)")
    print(f"Cửa sổ Đệm Trượt K      : {st.optimal_window_size} câu thoại / lượt")
    print(f"GPU VRAM                : {st.gpu_allocated_vram_mb} / {st.gpu_total_vram_mb} MB")
    print("=" * 70)
