@echo off
chcp 65001 >nul
echo ========================================================
echo ĐANG ĐẨY DỮ LIỆU KHÓA LUẬN TỐT NGHIỆP LÊN GITHUB...
echo Repo: https://github.com/Kayyaa705/vietnamese-expressive-audiobook.git
echo ========================================================
echo.

cd /d "E:\KLTN"

echo [1/2] Đẩy 2 nhánh chính (master, develop) và các thẻ Release Tags (v1.0.0-m1, v2.0.0-m2)...
git push -u origin master develop --tags
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [LƯU Ý] Nếu xuất hiện cửa sổ đăng nhập GitHub, bạn chỉ cần bấm xác nhận/đăng nhập.
    pause
    exit /b %ERRORLEVEL%
)

echo.
echo [2/2] Đẩy 4 nhánh thực nghiệm chuyên đề để GitHub vẽ sơ đồ cây nghiên cứu...
git push origin feat/m2-orthogonal-adapter feat/web-audiobook-studio perf/tensorcores-fp16-batch exp/longform-audiobook-stability

echo.
echo ========================================================
echo HOÀN TẤT! TOÀN BỘ LỊCH SỬ VÀ NHÁNH NGHIÊN CỨU ĐÃ LÊN GITHUB!
echo Kiểm tra tại: https://github.com/Kayyaa705/vietnamese-expressive-audiobook
echo ========================================================
pause
