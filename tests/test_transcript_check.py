import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import app as app_module


class TranscriptCheckHelperTests(unittest.TestCase):
    def test_next_fiscal_period_advances_and_rolls_over(self):
        quarter_transcripts = [
            SimpleNamespace(fiscal_year=2025, fiscal_quarter=2),
            SimpleNamespace(fiscal_year=2025, fiscal_quarter=4),
        ]
        next_year_transcripts = [
            SimpleNamespace(fiscal_year=2025, fiscal_quarter=4),
            SimpleNamespace(fiscal_year=2026, fiscal_quarter=1),
        ]

        self.assertEqual(app_module._next_fiscal_period(quarter_transcripts), (2026, 1))
        self.assertEqual(app_module._next_fiscal_period(next_year_transcripts), (2026, 2))

    def test_analysis_helper_generates_and_saves_report(self):
        transcript = SimpleNamespace(
            user_id=7,
            transcript_id=12,
            transcript_raw="Transcript text",
        )
        report = SimpleNamespace(report_id=19)
        mistral = Mock()
        mistral.analyze_transcript.return_value.model_dump.return_value = {
            "summary": "Report summary"
        }
        manager = Mock()
        manager.create_analysis_report.return_value = report

        with (
            patch.object(app_module, "mistral_service", mistral),
            patch.object(app_module, "data_manager", manager),
        ):
            result, error = app_module._generate_analysis_report(transcript, 7)

        self.assertIs(result, report)
        self.assertIsNone(error)
        manager.create_analysis_report.assert_called_once_with(
            user_id=7,
            transcript_id=12,
            mistral_analysis_json={"summary": "Report summary"},
        )

    def test_analysis_helper_rejects_transcripts_owned_by_another_user(self):
        transcript = SimpleNamespace(
            user_id=8,
            transcript_id=12,
            transcript_raw="Transcript text",
        )
        mistral = Mock()
        manager = Mock()

        with (
            patch.object(app_module, "mistral_service", mistral),
            patch.object(app_module, "data_manager", manager),
        ):
            report, error = app_module._generate_analysis_report(transcript, 7)

        self.assertIsNone(report)
        self.assertIn("permission", error)
        mistral.analyze_transcript.assert_not_called()
        manager.create_analysis_report.assert_not_called()


if __name__ == "__main__":
    unittest.main()
