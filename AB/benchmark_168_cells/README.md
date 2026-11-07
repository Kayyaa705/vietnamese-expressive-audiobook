# Cách dùng bộ code 168

Có đủ 26 file `cell_01.py` … `cell_26.py`, mỗi file là toàn bộ code của một cell. Không có đoạn `...` thay cho code. Đếm cell theo thứ tự code, bỏ qua Markdown và số thực thi `In [ ]`.

## Dùng notebook đã ghép sẵn

Mở `E:/KLTN/AB/run_local_168.ipynb`. Chọn kernel Python Anaconda của môi trường hiện tại, Restart Kernel rồi chạy từ trên xuống. Notebook gốc `E:/KLTN/AB/run_local.ipynb` được giữ nguyên. Bản sao không mang output từ lượt cũ.

## Chép vào notebook hiện tại

Thay toàn bộ **cell 1, 19, 21, 22, 23, 26** bằng file cùng số. Các cell còn lại không thay đổi; vẫn được xuất đầy đủ để dùng khi cần. Cell 5 và 17 giữ các sửa lỗi pilot đã có trong notebook hiện tại.

- `FULL_CODE_CELLS_CAN_THAY.md`: toàn bộ code của 6 cell cần thay.
- `FULL_CODE_26_CELLS.md`: toàn bộ code cả 26 cell.
- Không dán cả file Markdown vào một cell Python; chỉ chép nội dung trong từng khối code.

## Chọn số file ở cuối cell 1

```python
BENCH_VARIANTS = VARIANTS.copy()  # 5 cấu hình × 168 = 840 file benchmark
```

Để chạy riêng một cấu hình trước, thay chính dòng trên bằng:

```python
BENCH_VARIANTS = ["dual_adv"]  # 168 file benchmark
```

Tên dual_adv là ví dụ chọn cấu hình, không có nghĩa đã chứng minh chất lượng tốt nhất. Giữ `VARIANTS` cho huấn luyện và studio. Bộ benchmark luôn có đủ 168 trường hợp, độc lập với `PROFILE` và `PILOT_RUN`. Chạy một cấu hình vẫn giữ quá trình chuẩn bị/huấn luyện cũ.

## Nội dung và kết quả

- 28 đoạn nguyên văn của bản cũ, mỗi cảm xúc có Ngắn 1, Ngắn 2, Ngắn 3, Dài; hai giọng male/female; ba mức mild/medium/strong.
- Cell 19 tạo 168 file cho mỗi cấu hình nếu không có lỗi. File có tên cảm xúc, giọng, cường độ, loại đoạn và cấu hình. Mỗi file có metadata JSON.
- Neutral có cường độ hiệu lực 0 ở cả ba nhãn. Vì vậy vẫn có 168 file/cấu hình nhưng 152 điều kiện hiệu lực. Bảng tổng hợp báo rõ số file và số điều kiện sau bỏ trùng.
- Cell 21 ghi bảng tổng, theo cảm xúc, giọng, cường độ, đoạn ngắn/dài. Nếu không có baseline thì bỏ bảng chênh lệch với baseline và báo rõ.
- Cell 22 có trình nghe chọn cảm xúc → giọng → cường độ → 4 đoạn, có tùy chọn so sánh các cấu hình của cùng câu. Bấm “Hiện 4 đoạn” sau khi đổi lựa chọn.
- Cell 23 tạo bộ MOS con tối đa 12 trường hợp × số cấu hình, có đoạn ngắn/dài, nam/nữ và ba mức; chỉ dùng nhóm đủ audio. Không tự tạo điểm nghe.
- Benchmark mới có key riêng trong `Output_pilot_v1/benchmark/` với thiết lập pilot hiện tại. Checkpoint huấn luyện vẫn có thể dùng cache cũ nếu config khớp. Đổi lựa chọn cấu hình tạo thư mục benchmark khác.
- Mốc 168/840 chỉ đếm audio benchmark, không tính audio gốc, script, cache hoặc bản sao MOS. Cell 24 và 25 vẫn là studio như trước.

Thay bộ câu có thể làm cách đọc khác đi, nhưng chưa sửa cơ chế sinh cảm xúc của adapter. Nội dung khác nhau theo cảm xúc nên không dùng bộ này một mình để kết luận hiệu quả điều khiển ngữ điệu. Bộ dữ liệu huấn luyện vẫn là pilot hiện có, không phải toàn bộ dataset.

Gói code được kiểm tra cú pháp và logic tạo bộ thử. Chưa chạy lại huấn luyện, sinh 168/840 audio hoặc đo chất lượng cảm xúc mới.
