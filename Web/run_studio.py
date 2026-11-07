"""
Launcher Python đồng thời chạy cả Backend (FastAPI) và Frontend (Vite React).
Chạy trực tiếp:
    python run_studio.py
Tự động mở trình duyệt tại http://localhost:3000 (được proxy tự động về Backend port 8000).
Khi nhấn Ctrl+C, script sẽ tự động dừng cả 2 tiến trình sạch sẽ.
"""
import os
import sys
import time
import subprocess
import webbrowser
import threading
import signal
from pathlib import Path

# Cấu hình UTF-8 cho console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Đăng ký DLL paths cho Windows Anaconda & PyTorch
conda_bin = r"C:\Users\TAN DUC\anaconda3\Library\bin"
if os.path.exists(conda_bin):
    try:
        os.add_dll_directory(conda_bin)
    except Exception:
        pass

torch_lib = r"C:\Users\TAN DUC\anaconda3\Lib\site-packages\torch\lib"
if os.path.exists(torch_lib):
    try:
        os.add_dll_directory(torch_lib)
    except Exception:
        pass

web_dir = Path(__file__).resolve().parent
backend_dir = web_dir / "backend"
frontend_dir = web_dir / "frontend"
python_exe = sys.executable

def is_port_in_use(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0

def open_browser():
    time.sleep(3.0)
    # Nếu port 3000 bị chiếm bởi tiến trình khác (ví dụ Java), Vite sẽ tự chuyển sang 3001
    target_port = 3001 if is_port_in_use(3001) or (is_port_in_use(3000) and not is_port_in_use(8000)) else 3000
    print(f"\n[OK] Đang mở giao diện Audiobook Studio tại: http://localhost:{target_port} ...")
    try:
        webbrowser.open(f"http://localhost:{target_port}")
    except Exception:
        pass

def main():
    print("=" * 80)
    print("    AUDIOBOOK STUDIO - HỆ THỐNG TRUYỆN NÓI BIỂU CẢM ĐA NHÂN VẬT TIẾNG VIỆT")
    print("           Khoá Luận Tốt Nghiệp - Trường Đại học Quốc tế Hồng Bàng (HIU)")
    print("=" * 80)
    print("\n[1/3] Khởi động Backend FastAPI (Port 8000)...")
    
    backend_env = os.environ.copy()
    backend_proc = subprocess.Popen(
        [python_exe, "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--reload"],
        cwd=str(backend_dir),
        env=backend_env
    )

    print("[2/3] Khởi động Frontend React Vite (Port 3000)...")
    npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
    frontend_proc = subprocess.Popen(
        [npm_cmd, "run", "dev"],
        cwd=str(frontend_dir)
    )

    print("[3/3] Trình duyệt sẽ tự động kết nối sau vài giây...")
    print("\n" + "-" * 80)
    print("  ► Giao diện Người dùng (React Vite HMR) : http://localhost:3000")
    print("  ► Máy chủ Backend API (FastAPI)         : http://localhost:8000")
    print("  ► Tài liệu Swagger API tương tác       : http://localhost:8000/docs")
    print("-" * 80)
    print("Nhấn phím Ctrl + C để dừng đồng thời cả Backend và Frontend.\n")

    threading.Thread(target=open_browser, daemon=True).start()

    try:
        while True:
            time.sleep(0.5)
            # Kiểm tra nếu 1 trong 2 tiến trình bị dừng đột ngột
            if backend_proc.poll() is not None:
                print("\n[CẢNH BÁO] Backend đã dừng.")
                break
            if frontend_proc.poll() is not None:
                print("\n[CẢNH BÁO] Frontend đã dừng.")
                break
    except KeyboardInterrupt:
        print("\n[INFO] Đang đóng Backend và Frontend...")
    finally:
        try:
            if backend_proc.poll() is None:
                backend_proc.terminate()
        except Exception:
            pass
        try:
            if frontend_proc.poll() is None:
                frontend_proc.terminate()
        except Exception:
            pass
        print("[XONG] Toàn bộ hệ thống đã tắt an toàn.")

if __name__ == "__main__":
    main()
