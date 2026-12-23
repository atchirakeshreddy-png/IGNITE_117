"""One-click cross-platform launcher for FIXORA.

Usage:
    python run_fixora.py
"""
from __future__ import annotations

import threading
import time
import webbrowser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.config import DB_PATH, HOST, PORT
from backend.database import db_session, get_table_counts, init_db
from backend.seed import seed_database


def main() -> None:
    print("=" * 64)
    print("  FIXORA — AI-Powered Civic Complaint Management Platform")
    print("  Vizianagaram, Andhra Pradesh (Hackathon Demo Mode)")
    print("=" * 64)

    init_db(DB_PATH)
    with db_session(DB_PATH) as conn:
        user_count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if user_count == 0:
        print("[FIXORA] First-time setup: generating 520 synthetic complaints & seeding DB...")
        seed_database(DB_PATH, reset=False)

    counts = get_table_counts(DB_PATH)
    print(f"[FIXORA] Database ready: {DB_PATH}")
    print(f"         Users: {counts['users']} | Complaints: {counts['complaints']} | Incident Groups: {counts['incident_groups']}")
    print(f"         Duplicate Suggestions: {counts['duplicate_suggestions']} | Feedback: {counts['feedback']}")
    print("")
    print("  DEMO CREDENTIALS (Synthetic Hackathon Accounts — removed from login UI):")
    print("    Admin   : admin@fixora.demo       / FixoraAdmin@2026")
    print("    Citizen : ravi.kumar@fixora.demo  / Citizen@2026")
    print("    Citizen : lakshmi.p@fixora.demo   / Citizen@2026 (Telugu)")
    print("")
    url = f"http://{HOST}:{PORT}"
    print(f"[FIXORA] Starting web server at {url}")
    print("         Press Ctrl+C to stop.")
    print("=" * 64)

    def _open_browser() -> None:
        time.sleep(1.3)
        try:
            webbrowser.open(url)
        except Exception:
            pass

    threading.Thread(target=_open_browser, daemon=True).start()

    from app import app
    app.run(host=HOST, port=PORT, debug=False)


if __name__ == "__main__":
    main()
