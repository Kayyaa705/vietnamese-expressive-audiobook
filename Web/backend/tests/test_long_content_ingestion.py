import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ingest_service import scrape_url
from engines.lmstudio_analyzer import LMStudioEmotionAnalyzer


class LongContentIngestionTests(unittest.TestCase):
    def test_scrape_uses_longest_article_candidate(self):
        long_text = "\n".join(
            f"<p>Đây là đoạn văn đầy đủ số {index} có chứa nội dung câu chuyện.</p>"
            for index in range(40)
        )
        response = Mock(
            status_code=200,
            apparent_encoding="utf-8",
            text=(
                "<html><head><title>Truyện dài</title></head><body>"
                "<article><p>Đây chỉ là phần giới thiệu rất ngắn.</p></article>"
                f"<div class='content'>{long_text}</div>"
                "</body></html>"
            ),
        )

        with patch("ingest_service.requests.get", return_value=response):
            result = scrape_url("https://example.test/story")

        self.assertIn("đoạn văn đầy đủ số 39", result["content"])
        self.assertGreater(result["word_count"], 200)

    def test_rule_fallback_receives_entire_long_script_after_model_error(self):
        from engines import rule_lexicon_analyzer

        class BrokenAnalyzer:
            def analyze_script(self, text):
                raise RuntimeError("Cannot copy out of meta tensor, no data!")

        class RuleFallback:
            def analyze_script(self, text):
                return [{"text": line} for line in text.splitlines() if line.strip()]

        long_script = "\n".join(f"Câu chuyện dài số {index}." for index in range(40))
        analyzer = LMStudioEmotionAnalyzer()

        with (
            patch.object(analyzer, "_get_fallback_analyzer", return_value=BrokenAnalyzer()),
            patch.object(rule_lexicon_analyzer, "RuleLexiconEmotionAnalyzer", RuleFallback),
        ):
            segments = analyzer._analyze_with_fallback(long_script)

        self.assertEqual(len(segments), 40)
        self.assertEqual(segments[-1]["text"], "Câu chuyện dài số 39.")


if __name__ == "__main__":
    unittest.main()
