# FIXORA — AI-Powered Civic Complaint Management Platform

**Vizianagaram, Andhra Pradesh | Hackathon Ready Edition (Zero Paid APIs Required)**

FIXORA is a full-stack, persistent, multilingual civic complaint management platform designed for citizens and municipal administrators in Vizianagaram. It solves **Problem Statement 1: Semantic Duplicate Incident Detection and Intelligent Complaint Clustering** end-to-end with genuine machine learning algorithms, interactive geographic visualization, role-based access control, and a preloaded 520-record demonstration environment.

> **Disclaimer:** All preloaded user accounts, complaints, incident groups, GPS coordinates, and demonstration evidence photos in this repository are **synthetic demonstration records** created strictly for hackathon testing and live presentation. They do not represent real citizen complaints.

---

## Quick Start (One-Click Runnable!)

### Windows
Double-click **`run_fixora.bat`** — or run:
```bat
python run_fixora.py
```

### macOS / Linux
```bash
chmod +x run_fixora.sh
./run_fixora.sh
```

Your browser will automatically open **`http://127.0.0.1:5000`** with the pre-populated database ready for demonstration!

---

## Key Features

- **Multilingual AI Duplicate Detection** (`backend/ai_engine.py`):
  - Normalizes **English**, **Telugu Unicode (తెలుగు)**, and **transliterated Telugu/Tanglish** descriptions using a canonical concept bridge dictionary + spelling synonym normalization.
  - Combines **Word TF-IDF (45%)**, **Character N-gram TF-IDF (25%)**, and **TruncatedSVD LSA semantic embeddings (30%)**.
  - Blends semantic similarity **(62%)** with exact **Haversine great-circle geographic proximity (38%)** and applies hard radius filtering so distant complaints with similar wording are **not** incorrectly merged.
- **Interactive Similarity Threshold Explorer**: Live slider (`0.30` – `0.85`) and geographic radius filter (`150m` – `1500m`) demonstrating how cluster membership merges or splits in real time.
- **Geographic Density Clustering (DBSCAN)**: Uses scikit-learn `DBSCAN` with the **Haversine metric** (`eps=200m`, `min_samples=5` default) to identify municipal hotspots and isolated noise points — intentionally kept **separate** from semantic incident grouping.
- **Transparent Priority Scoring**: Explains every complaint's `0–100` priority score across 4 factors: Frequency/Support (30 pts), Category & Urgency Keywords (35 pts), Landmark Footfall (20 pts), and Days Unresolved (15 pts).
- **Offline-Ready Interactive Vizianagaram GIS Map**: Custom zero-CDN HTML5 Canvas GIS map featuring real lat/lon projection, arterial corridors, zoom/pan, colored category markers, density heatmap overlay, DBSCAN hotspot cluster rings, and clickable complaint popups — works even without venue Wi-Fi!
- **Complete Citizen & Administrator Portals**:
  - Citizen: EN/తెలుగు toggle, submit with live AI duplicate check, click-to-pin map, JPG/PNG photo uploads, join existing incidents, notifications, resolution confirmation, star ratings, and reopen resolved complaints.
  - Admin: Live database KPIs, pure SVG analytics charts, filterable complaints table, AI duplicate review queue (Approve/Reject), status lifecycle updates with automatic supporter notifications, AI evaluation benchmark, feedback summary, downloadable CSV/JSON/SQLite exports, and safe demo reset.
- **Strong Security & RBAC**: Werkzeug `scrypt` password hashing, HTTP-only session cookies, backend-enforced role decorators (`@login_required`, `@admin_required`), strict citizen privacy isolation (other citizens' phone/email stripped), signup role-escalation protection, parameterized SQLite queries, idempotency keys, and Pillow magic-byte image validation.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.12, Flask 3.1, Werkzeug 3.1 (scrypt hashing) |
| Database | SQLite 3 (WAL mode, foreign keys enforced, indexed relational schema) |
| AI / ML | scikit-learn (`TfidfVectorizer`, `TruncatedSVD`, `DBSCAN`), NumPy, SciPy |
| Evidence Images | Pillow (validates real uploads + generates labeled synthetic demo illustrations) |
| Frontend | Responsive HTML5 / CSS3 / Vanilla JS, EN/తెలుగు i18n, zero-CDN SVG Charts & Canvas GIS Map |

---

## Prerequisites & Installation

- **Python 3.10+** (tested on Python 3.12.4)
- No Node.js, Docker, or external database server required!

Install dependencies (if not already installed):
```bash
pip install -r requirements.txt
```

---

## Environment Configuration

Copy `.env.example` to `.env` (optional for local demos — safe defaults work immediately):

```env
FIXORA_SECRET_KEY=replace-with-a-random-long-secret-key
FIXORA_DB_PATH=data/fixora.db
FIXORA_HOST=127.0.0.1
FIXORA_PORT=5000
FIXORA_DEBUG=false
FIXORA_SIMILARITY_THRESHOLD=0.45
FIXORA_GEO_RADIUS_METERS=350
FIXORA_DBSCAN_EPS_METERS=200
FIXORA_DBSCAN_MIN_SAMPLES=5
```

> **Security Note:** Never commit real passwords, production secret keys, or API keys to GitHub.

---

## Database Initialization & Seeding

The repository already ships with a ready-to-run `data/fixora.db` and separated raw datasets under `datasets/`.

| Command | Purpose |
|---|---|
| `python -m backend.generate_dataset` | Regenerates deterministic raw CSV/JSON datasets & labeled synthetic demo photos under `datasets/` and `static/demo_photos/` |
| `python -m backend.seed` | **Idempotent** seed — safe to run repeatedly; does NOT duplicate records or overwrite admin edits |
| `python -m backend.seed --reset` | **Explicit destructive reset** (prompts for `RESET` confirmation) restoring the clean demo database |
| `reset_demo_db.bat` | Windows shortcut for safe demo database reset |
| `python app.py` | Starts Flask server directly (never auto-resets existing data) |

---

## Synthetic Demo Accounts

All accounts below are clearly marked **synthetic demonstration users**. The login page also includes a **1-click auto-fill picker** for fast switching during presentations.

### Administrator
| User ID | Name | Email | Mobile | Password | Role |
|---|---|---|---|---|---|
| `ADM-001` | K. Srinivas Rao | `admin@fixora.demo` | `+91-90000-00001` | `FixoraAdmin@2026` | `admin` |

### Citizens (12 Independent Accounts — Password: `Citizen@2026`)
| User ID | Name | Email | Mobile | Neighborhood | Lang |
|---|---|---|---|---|---|
| `CIT-001` | Ravi Kumar Korada | `ravi.kumar@fixora.demo` | `+91-90000-00101` | RTC Complex | EN |
| `CIT-002` | Lakshmi Narayana P. | `lakshmi.p@fixora.demo` | `+91-90000-00102` | RTC Complex | TE |
| `CIT-003` | Ananya Devi Challa | `ananya.challa@fixora.demo` | `+91-90000-00103` | Railway Station | EN |
| `CIT-004` | Venkata Sai Reddy | `venkat.reddy@fixora.demo` | `+91-90000-00104` | Balaji Nagar | TE |
| `CIT-005` | Priya Darshini M. | `priya.m@fixora.demo` | `+91-90000-00105` | Three Lantern Junction | EN |
| `CIT-006` | Suresh Babu Gedela | `suresh.gedela@fixora.demo` | `+91-90000-00106` | Dasannapeta | TE |
| `CIT-007` | Swathi Kothapalli | `swathi.k@fixora.demo` | `+91-90000-00107` | Phool Bagh | EN |
| `CIT-008` | Naveen Teja Varma | `naveen.varma@fixora.demo` | `+91-90000-00108` | Clock Tower & Fort Area | EN |
| `CIT-009` | Bhavani Prasad N. | `bhavani.n@fixora.demo` | `+91-90000-00109` | VUDA Colony | TE |
| `CIT-010` | Harika Srikanth | `harika.s@fixora.demo` | `+91-90000-00110` | Kotha Agraharam | EN |
| `CIT-011` | Mahesh Chandra B. | `mahesh.b@fixora.demo` | `+91-90000-00111` | Gajularega | EN |
| `CIT-012` | Padmavathi S. | `padmavathi.s@fixora.demo` | `+91-90000-00112` | Babametta | TE |

**How to switch accounts:** Click **Log Out** in the sidebar bottom, then click another demo user chip on the login screen and press **Sign In**.

---

## Actual Seeded Dataset Statistics

Computed directly from the generated `data/fixora.db`:

- **Total complaints:** `520`
- **Registered users:** `13` (`1` Admin + `12` Citizens)
- **Ground-truth incident groups:** `32` (multi-lingual clusters across all 7 categories & 14 Vizianagaram neighborhoods)
- **Attached synthetic demo photos:** `145` (14 clearly watermarked category illustrations)
- **Citizen support/join records:** `108`
- **AI duplicate suggestions:** `42` (`22` Pending, `13` Approved, `7` Rejected)
- **Status lifecycle history rows:** `1,942`
- **Notifications:** `114`
- **Sample resolution feedback records:** `45`

### Language Distribution
| Language | Count | Share |
|---|---|---|
| English (`en`) | 342 | 65.8% |
| Telugu Unicode (`te`) | 92 | 17.7% |
| Telugu-English Mixed / Tanglish (`mixed`) | 86 | 16.5% |

### Category Distribution
| Category | Count |
|---|---|
| Roads & Potholes | 84 |
| Water Leakage | 79 |
| Drainage & Sewage | 77 |
| Streetlight Failures | 75 |
| Other Infrastructure | 73 |
| Public Sanitation | 67 |
| Garbage Accumulation | 65 |

### Status Distribution
| Status | Count |
|---|---|
| Resolved | 110 |
| Submitted | 95 |
| In Progress | 79 |
| Assigned | 74 |
| Verified | 65 |
| Under Review | 62 |
| Reopened | 18 |
| Rejected | 17 |

### AI Evaluation Benchmark (Default `threshold=0.45`, `geo_radius=350m`)
Computed offline against synthetic ground-truth labels (not production municipal performance):
- **Precision:** `65.9%` | **Recall:** `55.4%` | **F1-Score:** `60.2%` | **Cluster Purity:** `88.5%`
- **True Positives:** `139` | **False Positives:** `72` | **False Negatives:** `112`
- **Mean Combined Score:** Same Incident = `0.515` vs. Different Incident = `0.024` (~21× separation!)
- **DBSCAN (`eps=200m`, `min_samples=5`):** `12` spatial clusters (`9` major hotspots), `450` clustered points, `70` isolated noise points.

---

## Downloadable Datasets & Backups

Direct files in this repository:
- `datasets/vizianagaram_complaints.csv` (UTF-8 BOM — opens Telugu cleanly in Excel!)
- `datasets/vizianagaram_complaints.json`
- `datasets/incident_groups.json`
- `datasets/demo_users.csv` (no password hashes)
- `data/fixora.db` (persistent SQLite database)

Or download live exports directly inside the **Admin Dashboard → Demo Guide & Export**:
- `/api/admin/export/complaints.csv`
- `/api/admin/export/complaints.json`
- `/api/admin/export/users.csv`
- `/api/admin/export/evaluation.json`
- `/api/admin/export/fixora.db`

---

## Automated Tests

Run the full automated verification suite (`12` comprehensive tests covering DB counts, seed idempotency, admin-edit preservation, all 13 demo logins, RBAC, citizen privacy isolation, signup escalation defense, PNG validation, multilingual duplicate detection, distant-location non-merging, DBSCAN, evaluation metrics, and the complete 10-step E2E workflow):

```bash
python -m unittest discover -s tests -v
```
Or double-click **`run_tests.bat`** on Windows.

See [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) for the live presentation script and [docs/TEST_CASES.md](docs/TEST_CASES.md) for the QA matrix.

---

## Database Reset (Destructive)

To restore the original clean demonstration dataset after live testing:
```bash
python -m backend.seed --reset
```
> **Warning:** This deletes all newly submitted complaints, custom status changes, and feedback added after seeding, restoring the 520 synthetic demo records.

---

## Troubleshooting

- **`python` not recognized on Windows:** Reinstall Python 3.12 with *"Add Python to PATH"* checked, or run `py run_fixora.py`.
- **Port `5000` already in use:** Set `FIXORA_PORT=5050` before running (`set FIXORA_PORT=5050 && python run_fixora.py`).
- **Telugu text shows boxes in terminal:** That is only a terminal font quirk; browsers and Excel (via UTF-8 BOM CSV) render Telugu Unicode properly.
- **Map looks blank after switching tabs:** Click the **↻ Update GIS** or **⌖ Reset view** button in the top-right corner of the map canvas.
- **Forgot demo password:** Use the 1-click demo chips on `/login`, or check the Demo Accounts table above.
