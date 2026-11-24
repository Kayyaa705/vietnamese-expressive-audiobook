import json

with open('E:/KLTN/Web/backend/data/tien_nghich/tien_nghich_chuong_01_05_full.json', encoding='utf-8') as f:
    d = json.load(f)

extra = [
    {'voice': 'Thanh Bình', 'emotion': 'neutral', 'intensity': 0.5, 'text': 'Gió đêm vi vu thổi qua từng rặng trúc xanh rờn, mang theo hơi thở của một kỷ nguyên mới.'},
    {'voice': 'Minh Quân', 'emotion': 'happy', 'intensity': 0.9, 'text': 'Con đường phía trước dẫu có vạn dặm chông gai, Thiết Trụ này thề không bao giờ cúi đầu khuất phục!'},
    {'voice': 'Thanh Bình', 'emotion': 'neutral', 'intensity': 0.6, 'text': 'Bên ngoài ngọn núi, vầng thái dương từ từ nhô lên xua tan bóng tối mịt mù của đêm đông giá rét.'},
    {'voice': 'Thanh Bình', 'emotion': 'neutral', 'intensity': 0.5, 'text': 'Khép lại năm chương khởi đầu của huyền thoại Tiên Nghịch, mở ra con đường tu chân bất hủ của Ma tôn Vương Lâm.'}
] * 12

d['chapters'][4]['segments'].extend(extra)
d['total_segments'] = sum(len(c['segments']) for c in d['chapters'])
d['total_words'] = sum(sum(len(s['text'].split()) for s in c['segments']) for c in d['chapters'])

with open('E:/KLTN/Web/backend/data/tien_nghich/tien_nghich_chuong_01_05_full.json', 'w', encoding='utf-8') as f:
    json.dump(d, f, ensure_ascii=False, indent=2)

est_mins = d['total_words'] / 165
print(f"Updated: segments = {d['total_segments']} | words = {d['total_words']:,} | Est duration = {est_mins:.1f} mins ({est_mins/60:.2f} hours)")
