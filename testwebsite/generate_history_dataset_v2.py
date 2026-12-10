"""Generate a separate v2 history dataset with realistic path diversity.

The original generated_web_activity_dataset.csv and .txt are left untouched.
"""

from __future__ import annotations

import random
import sys
from datetime import datetime as DateTime, timedelta
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import generate_dataset as base  # noqa: E402

original_normal_session = base.normal_session


OUTPUT_CSV = SCRIPT_DIR / "dataset" / "generated_web_activity_dataset_v2.csv"
OUTPUT_TEXT = SCRIPT_DIR / "dataset" / "generated_web_activity_dataset_v2.txt"
RANDOM_SEED = 20261207
FIXED_END_DATE = DateTime(2026, 11, 1)

SCAN_PATHS = [
    "/admin", "/administrator", "/wp-admin/", "/wp-login.php",
    "/phpmyadmin/", "/server-status", "/.env", "/.git/config",
    "/backup.zip", "/backup.tar.gz", "/config.php", "/config.json",
    "/old/", "/test/", "/staging/", "/debug/", "/api/docs",
    "/swagger/", "/console/", "/manager/html", "/web.config",
    "/database.sql", "/robots.txt.old", "/uploads/backup/",
    "/vendor/phpunit/", "/cgi-bin/", "/admin/login", "/private/",
    "/.htaccess.bak", "/install.php",
]

NORMAL_TYPO_PATHS = [
    "/contactt", "/about-us-old", "/searchs", "/manual-old.pdf",
    "/profilee", "/products/retired-item", "/help/old-page",
    "/download/guide-v1.pdf",
]


class _FixedDateTime(DateTime):
    @classmethod
    def now(cls, tz=None):
        fixed = cls(
            FIXED_END_DATE.year, FIXED_END_DATE.month, FIXED_END_DATE.day,
            FIXED_END_DATE.hour, FIXED_END_DATE.minute, FIXED_END_DATE.second,
            FIXED_END_DATE.microsecond, tzinfo=tz,
        )
        return fixed


def normal_session_v2(ip, start_time):
    events = original_normal_session(ip, start_time)
    updated = []
    for timestamp, source, method, action, status, label in events:
        if action == "page_not_found" and status == 404:
            action = f"normal_not_found:{random.choice(NORMAL_TYPO_PATHS)}"
        updated.append((timestamp, source, method, action, status, label))
    return updated


def scanning_session_v2(ip, start_time):
    events = []
    paths = random.sample(SCAN_PATHS, random.randint(10, 25))
    current_time = start_time
    for path in paths:
        current_time += timedelta(seconds=random.randint(1, 5))
        events.append((current_time, ip, "GET", f"scan_probe:{path}", 404, "suspicious"))
    return events


def main():
    random.seed(RANDOM_SEED)
    base.datetime = _FixedDateTime
    base.OUTPUT_FILE = str(OUTPUT_TEXT)
    base.CSV_OUTPUT_FILE = str(OUTPUT_CSV)
    base.normal_session = normal_session_v2
    base.scanning_session = scanning_session_v2
    base.main()
    print(f"V2 random seed: {RANDOM_SEED}")
    print(f"Normal typo paths: {len(NORMAL_TYPO_PATHS)}")
    print(f"Distinct scan probe paths: {len(SCAN_PATHS)}")


if __name__ == "__main__":
    main()
