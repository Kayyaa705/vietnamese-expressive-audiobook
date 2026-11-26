import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engines.formal_verification_loop import (
    AcousticClosedLoopVerifier,
    synthesize_with_verification,
)


class ConditioningTechniqueTests(unittest.TestCase):
    def test_closed_loop_retries_and_records_verified_result(self):
        intensities = []

        def synthesize_clip(**options):
            intensities.append(options["intensity"])
            return np.zeros(480, dtype=np.float32), {"seed": 42}

        reports = [
            {
                "status": "REJECT_SWALLOWED_WORDS",
                "is_verified": False,
                "cer_pct": 12.0,
                "true_peak": 0.5,
                "recommended_adjustment": {
                    "scale_intensity": 0.88,
                    "disable_energy_envelope": True,
                },
            },
            {
                "status": "PASSED",
                "is_verified": True,
                "cer_pct": 1.0,
                "true_peak": 0.5,
                "recommended_adjustment": {},
            },
        ]

        with patch.object(
            AcousticClosedLoopVerifier,
            "verify_speech_clip",
            side_effect=reports,
        ):
            audio, trace = synthesize_with_verification(
                synthesize_clip=synthesize_clip,
                text="Câu thoại đầy đủ để kiểm tra.",
                voice_name="Minh Quân",
                emotion="angry",
                intensity=0.8,
                sample_rate=48000,
            )

        self.assertEqual(len(audio), 480)
        self.assertEqual(len(intensities), 2)
        self.assertAlmostEqual(intensities[1], 0.704)
        self.assertEqual(trace["conditioning_mode"], "neuro_symbolic_closed_loop")
        self.assertEqual(
            trace["verification"]["final_status"],
            "FORMALLY_VERIFIED_SUCCESS",
        )
        self.assertEqual(len(trace["verification"]["audit_trail"]), 2)

    def test_missing_whisper_is_reported_as_unverified(self):
        def synthesize_clip(**_options):
            return np.zeros(480, dtype=np.float32), {}

        with patch.object(AcousticClosedLoopVerifier, "get_whisper", return_value=None):
            audio, trace = synthesize_with_verification(
                synthesize_clip=synthesize_clip,
                text="Câu thoại cần xác minh.",
                voice_name="Minh Quân",
                emotion="neutral",
                intensity=0.0,
                sample_rate=48000,
            )

        self.assertEqual(len(audio), 480)
        self.assertFalse(trace["verification"]["is_verified"])
        self.assertIsNone(trace["verification"]["cer_pct"])
        self.assertEqual(
            trace["verification"]["final_status"],
            "VERIFICATION_UNAVAILABLE",
        )
        self.assertEqual(len(trace["verification"]["audit_trail"]), 1)

    def test_closed_loop_rejects_empty_script_before_synthesis(self):
        synthesize_clip = unittest.mock.Mock()
        with self.assertRaises(ValueError):
            synthesize_with_verification(
                synthesize_clip=synthesize_clip,
                text=" ",
                voice_name="Minh Quân",
                emotion="neutral",
                intensity=0.0,
                sample_rate=48000,
            )
        synthesize_clip.assert_not_called()


if __name__ == "__main__":
    unittest.main()
