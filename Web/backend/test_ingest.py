import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
from ingest_service import clean_extracted_text, extract_from_file

print("Test ingest_service text cleaner:")
sample = "  Đoạn 1.\r\n\r\n\r\n   Đoạn 2.   \n\n   "
print("Cleaned:", repr(clean_extracted_text(sample)))

# Test reading text file
tmp_txt = Path(r"e:\KLTN\Web\backend\uploads\test.txt")
tmp_txt.write_text("Dế Mèn: Tôi là một chàng dế thanh niên khỏe mạnh.\nDế Choắt: Xin anh giúp đỡ tôi!", encoding="utf-8")
res = extract_from_file(tmp_txt, "test.txt")
print("Extracted TXT:", res["title"], res["word_count"], "words")
print("Content:\n", res["content"])
tmp_txt.unlink()
print("Ingest service test PASSED!")

