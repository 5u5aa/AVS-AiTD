"""Small API regression checks for the historical-log detector."""

import csv
import io
import unittest
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from app import app


class HistoryDetectorApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def upload(self, content: str, filename: str = "history.log"):
        return self.client.post(
            "/api/analyze-history",
            data={"log_file": (io.BytesIO(content.encode("utf-8")), filename)},
            content_type="multipart/form-data",
        )

    def test_dashboard_exposes_historical_analysis_and_download(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn("Historical log threat detection", page)
        self.assertIn("/api/analyze-history", page)
        self.assertIn("Download JSON report", page)

    def test_normal_pipe_log_has_no_false_alert(self):
        content = "".join(
            f"2026-10-05T19:00:{second:02d} | 192.0.2.10 | GET | home_page | 200\n"
            for second in (1, 20, 40)
        )
        response = self.upload(content)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["windows_analyzed"], 1)
        self.assertEqual(response.json["window_seconds"], 300)
        self.assertEqual(response.json["suspicious_windows"], 0)
        self.assertEqual(response.json["findings"], [])

    def test_apache_login_failure_burst_is_flagged_without_echoing_ip(self):
        raw_ip = "198.51.100.22"
        content = "".join(
            f'{raw_ip} - - [05/Oct/2026:19:00:{second:02d} +0000] '
            '"POST /login HTTP/1.1" 401 120 "-" "test-agent"\n'
            for second in range(12)
        )
        response = self.upload(content, "access.log")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["events_analyzed"], 12)
        self.assertEqual(response.json["suspicious_windows"], 1)
        self.assertEqual(response.json["findings"][0]["severity"], "High")
        self.assertIn("severity_bands", response.json)
        self.assertNotIn(raw_ip, response.get_data(as_text=True))
        self.assertTrue(response.json["findings"][0]["recommendations"])

    def test_varied_scan_paths_are_flagged(self):
        content = "".join(
            f"2026-10-05T19:00:{second:02d} | 192.0.2.25 | GET | scan_probe:/candidate-{second} | 404\n"
            for second in range(12)
        )
        response = self.upload(content)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["suspicious_windows"], 1)
        self.assertGreaterEqual(response.json["findings"][0]["evidence"]["responses_404"], 10)

    def test_held_out_normal_typo_404_windows_stay_normal(self):
        dataset = (
            Path(__file__).resolve().parent.parent
            / "testwebsite" / "dataset" / "generated_web_activity_dataset_v2.csv"
        )
        grouped = defaultdict(list)
        last_event = {}
        labels = defaultdict(set)
        has_typo = set()
        with dataset.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                event_time = datetime.fromisoformat(row["timestamp"])
                key = (row["ip_address"], int(event_time.timestamp()) // 300)
                grouped[key].append(row)
                last_event[key] = int(event_time.timestamp())
                labels[key].add(row["label"])
                if row["action"].startswith("normal_not_found:"):
                    has_typo.add(key)
        ordered = sorted(grouped, key=lambda key: last_event[key])
        held_out = set(ordered[int(len(ordered) * 0.8):])
        normal_typo_windows = [
            key for key in ordered
            if key in held_out and key in has_typo and labels[key] == {"normal"}
        ]
        self.assertTrue(normal_typo_windows, "Expected normal typo windows in the v2 holdout.")
        content = "".join(
            " | ".join([
                row["timestamp"], row["ip_address"], row["method"],
                row["action"], row["status_code"],
            ]) + "\n"
            for key in normal_typo_windows
            for row in grouped[key]
        )
        response = self.upload(content)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["windows_analyzed"], len(normal_typo_windows))
        self.assertEqual(response.json["suspicious_windows"], 0)

    def test_unsupported_upload_returns_client_error(self):
        response = self.upload("this is not a supported log line\n")
        self.assertEqual(response.status_code, 400)
        self.assertIn("error", response.json)


if __name__ == "__main__":
    unittest.main()
