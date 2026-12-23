"""FIXORA — AI-Powered Civic Complaint Management Platform (Vizianagaram, AP).

Main Flask server providing web UI pages and secured JSON REST APIs backed by
SQLite, multilingual TF-IDF + LSA duplicate detection, and Haversine DBSCAN
geographic clustering.
"""
from __future__ import annotations

import csv
import io
import json
import math
import re
import uuid
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from flask import (
    Flask,
    Response,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    url_for,
)
from PIL import Image
from werkzeug.utils import secure_filename

from backend.ai_engine import (
    calculate_priority,
    cluster_by_threshold,
    detect_language,
    evaluate_duplicate_detection,
    find_duplicate_candidates,
    preprocess_text,
    run_dbscan_clustering,
)
from backend.auth import (
    admin_required,
    citizen_required,
    hash_password,
    load_current_user,
    login_required,
    login_user_session,
    logout_user_session,
    verify_password,
)
from backend.cluster_service import (
    match_complaint_to_verified_or_candidate,
    sync_ai_incident_clusters,
)
from backend.config import (
    ADMIN_RESOLVED_STATUSES,
    ALLOWED_CORS_ORIGINS,
    ALLOWED_IMAGE_EXTENSIONS,
    CATEGORIES,
    CATEGORY_COLORS,
    CONFIRMABLE_STATUSES,
    DB_PATH,
    DEBUG_MODE,
    DEFAULT_DBSCAN_EPS_METERS,
    DEFAULT_DBSCAN_MIN_SAMPLES,
    DEFAULT_GEO_RADIUS_METERS,
    DEFAULT_SIMILARITY_THRESHOLD,
    HOST,
    MAX_UPLOAD_SIZE_BYTES,
    PHOTO_TYPES,
    PORT,
    SECRET_KEY,
    STATUSES,
    UPLOADS_DIR,
    VZM_CENTER_LAT,
    VZM_CENTER_LON,
)
from backend.database import db_session, get_table_counts, init_db, migrate_db, sanitize_user, utc_now_iso
from backend.generate_dataset import DEMO_USERS, NEIGHBORHOODS
from backend.import_csv import import_complaints_csv
from backend.seed import seed_database


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = SECRET_KEY
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE_BYTES
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(hours=12)
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"

    # Ensure database schema exists (DO NOT auto-reset on startup!)
    init_db(DB_PATH)
    # Only populate if completely empty so first-time launch works immediately
    with db_session(DB_PATH) as conn:
        user_cnt = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if user_cnt == 0:
        seed_database(DB_PATH, reset=False)

    @app.before_request
    def _load_user() -> None:
        g.user = load_current_user()

    @app.after_request
    def _security_and_cors(resp: Response) -> Response:
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "SAMEORIGIN"
        if resp.mimetype in ("text/html", "application/javascript", "text/javascript", "text/css"):
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            resp.headers["Pragma"] = "no-cache"
        origin = request.headers.get("Origin")
        if origin and origin in ALLOWED_CORS_ORIGINS:
            resp.headers["Access-Control-Allow-Origin"] = origin
            resp.headers["Access-Control-Allow-Credentials"] = "true"
            resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Requested-With"
            resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
        return resp

    @app.errorhandler(413)
    def _too_large(_e: Any):
        return jsonify({"error": "File is too large. Maximum allowed photo size is 5 MB."}), 413

    # ------------------------------------------------------------------
    # Helper utilities
    # ------------------------------------------------------------------
    def _save_validated_photo(file_storage: Any) -> tuple[str | None, str | None, str | None]:
        """Validate JPG/JPEG/PNG upload using extension + Pillow magic verification."""
        if not file_storage or not file_storage.filename:
            return None, None, None
        orig = secure_filename(file_storage.filename)
        if "." not in orig:
            return None, None, "Invalid file name. Please upload a JPG, JPEG, or PNG image."
        ext = orig.rsplit(".", 1)[1].lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            return None, None, "Unsupported file type. Only JPG, JPEG, and PNG images are allowed."

        raw = file_storage.read()
        if len(raw) > MAX_UPLOAD_SIZE_BYTES:
            return None, None, "Photo exceeds maximum size of 5 MB."
        if len(raw) < 100:
            return None, None, "Uploaded image file appears empty or corrupted."

        try:
            with Image.open(io.BytesIO(raw)) as img:
                img.verify()
                fmt = (img.format or "").upper()
                if fmt not in ("JPEG", "PNG"):
                    return None, None, "Uploaded file content is not a valid JPEG or PNG image."
        except Exception:
            return None, None, "Could not verify image file. Please upload a valid JPG or PNG photo."

        UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
        safe_ext = "jpg" if ext in ("jpg", "jpeg") else "png"
        fname = f"{uuid.uuid4().hex}.{safe_ext}"
        (UPLOADS_DIR / fname).write_bytes(raw)
        return f"/uploads/{fname}", orig, None

    def _safe_float(val: Any, default: float) -> float:
        try:
            return float(val)
        except (TypeError, ValueError):
            return default

    def _safe_int(val: Any, default: int) -> int:
        try:
            return int(val)
        except (TypeError, ValueError):
            return default

    def _clean_text(val: Any, max_len: int = 1200) -> str:
        text = str(val or "").strip()
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        return text[:max_len]

    def _notify_user(conn: Any, user_id: int, complaint_id: int | None, title: str, message: str, notif_type: str = "info") -> None:
        conn.execute(
            """
            INSERT INTO notifications (user_id, complaint_id, title, message, notif_type, is_read, created_at)
            VALUES (?, ?, ?, ?, ?, 0, ?)
            """,
            (user_id, complaint_id, title, message, notif_type, utc_now_iso()),
        )

    def _next_complaint_code(conn: Any) -> str:
        row = conn.execute("SELECT MAX(id) FROM complaints").fetchone()
        next_num = (row[0] or 0) + 1
        while True:
            code = f"FXR-{next_num:04d}"
            exists = conn.execute("SELECT 1 FROM complaints WHERE complaint_code = ?", (code,)).fetchone()
            if not exists:
                return code
            next_num += 1

    # ------------------------------------------------------------------
    # Web Page Routes
    # ------------------------------------------------------------------
    @app.route("/")
    def index():
        if not g.user:
            return redirect(url_for("login_page"))
        if g.user["role"] == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("citizen_dashboard"))

    @app.route("/login")
    def login_page():
        if g.user:
            return redirect(url_for("admin_dashboard" if g.user["role"] == "admin" else "citizen_dashboard"))
        return render_template("login.html")

    @app.route("/citizen")
    @login_required
    def citizen_dashboard():
        return render_template(
            "citizen_dashboard.html",
            user=g.user,
            categories=CATEGORIES,
            category_colors=CATEGORY_COLORS,
            statuses=STATUSES,
            neighborhoods=NEIGHBORHOODS,
            vzm_center={"lat": VZM_CENTER_LAT, "lon": VZM_CENTER_LON},
        )

    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        return render_template(
            "admin_dashboard.html",
            user=g.user,
            categories=CATEGORIES,
            category_colors=CATEGORY_COLORS,
            statuses=STATUSES,
            neighborhoods=NEIGHBORHOODS,
            vzm_center={"lat": VZM_CENTER_LAT, "lon": VZM_CENTER_LON},
            defaults={
                "similarity_threshold": DEFAULT_SIMILARITY_THRESHOLD,
                "geo_radius": DEFAULT_GEO_RADIUS_METERS,
                "eps_meters": DEFAULT_DBSCAN_EPS_METERS,
                "min_samples": DEFAULT_DBSCAN_MIN_SAMPLES,
            },
        )

    @app.route("/admin/incident-groups/<int:group_id>")
    @admin_required
    def incident_group_detail_page(group_id: int):
        return render_template(
            "incident_group_detail.html",
            user=g.user,
            group_id=group_id,
            categories=CATEGORIES,
            category_colors=CATEGORY_COLORS,
            statuses=STATUSES,
        )

    @app.route("/complaints/<int:complaint_id>")
    @login_required
    def complaint_detail_page(complaint_id: int):
        return render_template(
            "complaint_detail.html",
            user=g.user,
            complaint_id=complaint_id,
            categories=CATEGORIES,
            category_colors=CATEGORY_COLORS,
            statuses=STATUSES,
        )

    @app.route("/uploads/<path:filename>")
    @login_required
    def serve_upload(filename: str):
        safe = secure_filename(filename)
        return send_from_directory(UPLOADS_DIR, safe)

    # ------------------------------------------------------------------
    # Public / Auth API Routes
    # ------------------------------------------------------------------
    @app.route("/api/health")
    def api_health():
        counts = get_table_counts(DB_PATH)
        return jsonify({"status": "ok", "app": "FIXORA", "counts": counts})

    @app.route("/api/config")
    def api_config():
        return jsonify({
            "app_name": "FIXORA",
            "city": "Vizianagaram, Andhra Pradesh",
            "center": {"lat": VZM_CENTER_LAT, "lon": VZM_CENTER_LON},
            "categories": CATEGORIES,
            "category_colors": CATEGORY_COLORS,
            "statuses": STATUSES,
            "neighborhoods": NEIGHBORHOODS,
            "synthetic_notice": "All preloaded accounts, complaints, coordinates, and demo photos are synthetic demonstration records.",
        })

    @app.route("/api/demo/accounts")
    def api_demo_accounts():
        """Return safe synthetic demo account list (never returns password hashes)."""
        public_list = [
            {
                "user_code": u["user_code"],
                "full_name": u["full_name"],
                "email": u["email"],
                "phone": u["phone"],
                "role": u["role"],
                "neighborhood": u["neighborhood"],
                "preferred_language": u["preferred_language"],
                "is_synthetic": True,
            }
            for u in DEMO_USERS
        ]
        return jsonify({"accounts": public_list})

    @app.route("/api/auth/login", methods=["POST"])
    def api_login():
        data = request.get_json(silent=True) or {}
        identifier = _clean_text(data.get("email") or data.get("identifier") or "", 160).lower()
        password = str(data.get("password") or "")
        if not identifier or not password:
            return jsonify({"error": "Please enter both email/phone and password."}), 400

        with db_session(DB_PATH) as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE lower(email) = ? OR phone = ? OR lower(user_code) = ?",
                (identifier, identifier, identifier),
            ).fetchone()
            if not row or not verify_password(row["password_hash"], password):
                return jsonify({"error": "Invalid credentials. Please check your email and password."}), 401
            user = sanitize_user(row)

        login_user_session(user)
        return jsonify({
            "user": user,
            "redirect": url_for("admin_dashboard" if user["role"] == "admin" else "citizen_dashboard"),
        })

    @app.route("/api/auth/signup", methods=["POST"])
    def api_signup():
        data = request.get_json(silent=True) or {}
        full_name = _clean_text(data.get("full_name"), 120)
        email = _clean_text(data.get("email"), 160).lower()
        phone = _clean_text(data.get("phone"), 30)
        password = str(data.get("password") or "")
        neighborhood = _clean_text(data.get("neighborhood") or "RTC Complex", 100)
        pref_lang = data.get("preferred_language") if data.get("preferred_language") in ("en", "te") else "en"

        if len(full_name) < 2:
            return jsonify({"error": "Please enter your full name."}), 400
        if "@" not in email or "." not in email:
            return jsonify({"error": "Please enter a valid email address."}), 400
        if len(phone) < 8:
            return jsonify({"error": "Please enter a valid mobile number."}), 400
        if len(password) < 6:
            return jsonify({"error": "Password must be at least 6 characters long."}), 400

        with db_session(DB_PATH) as conn:
            dup = conn.execute(
                "SELECT id FROM users WHERE lower(email) = ? OR phone = ?",
                (email, phone),
            ).fetchone()
            if dup:
                return jsonify({"error": "An account with this email or mobile number already exists."}), 409

            next_num = (conn.execute("SELECT MAX(id) FROM users").fetchone()[0] or 0) + 1
            user_code = f"CIT-U{next_num:03d}"
            # ALWAYS force 'citizen' role on public self-registration (prevent privilege escalation!)
            cur = conn.execute(
                """
                INSERT INTO users (user_code, full_name, email, phone, password_hash, role, neighborhood, preferred_language, is_synthetic, created_at)
                VALUES (?, ?, ?, ?, ?, 'citizen', ?, ?, 0, ?)
                """,
                (user_code, full_name, email, phone, hash_password(password), neighborhood, pref_lang, utc_now_iso()),
            )
            row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
            user = sanitize_user(row)

        login_user_session(user)
        return jsonify({"user": user, "redirect": url_for("citizen_dashboard")}), 201

    @app.route("/api/auth/logout", methods=["POST"])
    def api_logout():
        logout_user_session()
        return jsonify({"ok": True, "redirect": url_for("login_page")})

    @app.route("/api/auth/me")
    @login_required
    def api_me():
        return jsonify({"user": g.user})

    @app.route("/api/user/language", methods=["POST"])
    @login_required
    def api_set_user_language():
        data = request.get_json(silent=True) or {}
        lang = _clean_text(data.get("language"), 5).lower()
        if lang not in ("en", "te"):
            return jsonify({"error": "Language must be 'en' or 'te'."}), 400
        with db_session(DB_PATH) as conn:
            conn.execute(
                "UPDATE users SET preferred_language = ? WHERE id = ?",
                (lang, g.user["id"]),
            )
        return jsonify({"ok": True, "preferred_language": lang})

    # ------------------------------------------------------------------
    # Citizen Dashboard, Notifications & Submission APIs
    # ------------------------------------------------------------------
    @app.route("/api/citizen/dashboard")
    @citizen_required
    def api_citizen_dashboard():
        uid = g.user["id"]
        with db_session(DB_PATH) as conn:
            my_rows = conn.execute(
                """
                SELECT c.*,
                       (SELECT COUNT(*) FROM complaint_photos p WHERE p.complaint_id = c.id) AS photo_count,
                       (SELECT rating FROM feedback f WHERE f.complaint_id = c.id AND f.user_id = ?) AS my_rating,
                       (SELECT resolution_confirmed FROM feedback f WHERE f.complaint_id = c.id AND f.user_id = ?) AS my_confirmed,
                       (SELECT decision FROM resolution_verifications rv WHERE rv.complaint_id = c.id AND rv.user_id = ?) AS my_verification,
                       ig.group_code, ig.title AS group_title
                FROM complaints c
                LEFT JOIN incident_groups ig ON ig.id = c.incident_group_id
                WHERE c.user_id = ?
                ORDER BY c.created_at DESC
                """,
                (uid, uid, uid, uid),
            ).fetchall()

            joined_rows = conn.execute(
                """
                SELECT c.id, c.complaint_code, c.title, c.description, c.category, c.language,
                       c.status, c.resolution_stage, c.neighborhood, c.support_count,
                       c.priority_level, c.created_at, c.updated_at,
                       cs.created_at AS joined_at, cs.note AS join_note,
                       (SELECT rating FROM feedback f WHERE f.complaint_id = c.id AND f.user_id = ?) AS my_rating,
                       (SELECT resolution_confirmed FROM feedback f WHERE f.complaint_id = c.id AND f.user_id = ?) AS my_confirmed,
                       (SELECT decision FROM resolution_verifications rv WHERE rv.complaint_id = c.id AND rv.user_id = ?) AS my_verification,
                       ig.group_code, ig.title AS group_title
                FROM complaint_supports cs
                JOIN complaints c ON c.id = cs.complaint_id
                LEFT JOIN incident_groups ig ON ig.id = cs.incident_group_id
                WHERE cs.user_id = ? AND c.user_id != ?
                ORDER BY cs.created_at DESC
                """,
                (uid, uid, uid, uid, uid),
            ).fetchall()

            notifs = conn.execute(
                "SELECT * FROM notifications WHERE user_id = ? ORDER BY created_at DESC LIMIT 30",
                (uid,),
            ).fetchall()
            unread = conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE user_id = ? AND is_read = 0",
                (uid,),
            ).fetchone()[0]

            fb_rows = conn.execute(
                """
                SELECT f.*, c.complaint_code, c.title
                FROM feedback f
                JOIN complaints c ON c.id = f.complaint_id
                WHERE f.user_id = ?
                ORDER BY f.created_at DESC
                """,
                (uid,),
            ).fetchall()

        my_complaints = [dict(r) for r in my_rows]
        status_counts = Counter(c["status"] for c in my_complaints)
        awaiting_my_confirm = sum(
            1 for c in my_complaints
            if c["status"] in ("Admin Resolved", "Resolved") and not c.get("my_verification")
        )
        awaiting_joined_confirm = sum(
            1 for j in joined_rows
            if j["status"] in ("Admin Resolved", "Resolved") and not j["my_verification"]
        )

        return jsonify({
            "user": g.user,
            "kpis": {
                "total_submitted": len(my_complaints),
                "in_progress": status_counts.get("In Progress", 0) + status_counts.get("Assigned", 0),
                "pending": status_counts.get("Submitted", 0) + status_counts.get("Under Review", 0) + status_counts.get("Verified", 0) + status_counts.get("Reopened", 0),
                "admin_resolved": status_counts.get("Admin Resolved", 0) + status_counts.get("Resolved", 0),
                "citizen_confirmed": status_counts.get("Citizen Confirmed", 0),
                "disputed": status_counts.get("Resolution Disputed", 0),
                "resolved": status_counts.get("Resolved", 0) + status_counts.get("Admin Resolved", 0) + status_counts.get("Citizen Confirmed", 0),
                "awaiting_confirmation": awaiting_my_confirm + awaiting_joined_confirm,
                "joined_incidents": len(joined_rows),
                "unread_notifications": unread,
            },
            "complaints": my_complaints,
            "joined_incidents": [dict(r) for r in joined_rows],
            "notifications": [dict(n) for n in notifs],
            "feedback_history": [dict(f) for f in fb_rows],
        })

    @app.route("/api/complaints/my")
    @citizen_required
    def api_my_complaints():
        uid = g.user["id"]
        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT * FROM complaints WHERE user_id = ? ORDER BY created_at DESC",
                (uid,),
            ).fetchall()
        return jsonify({"complaints": [dict(r) for r in rows]})

    @app.route("/api/complaints/browse")
    @login_required
    def api_browse_complaints():
        """Public citizen browsing list (strictly strips private contact details)."""
        uid = g.user["id"]
        category = _clean_text(request.args.get("category"), 80)
        status = _clean_text(request.args.get("status"), 40)
        neighborhood = _clean_text(request.args.get("neighborhood"), 100)
        priority = _clean_text(request.args.get("priority"), 20)
        search = _clean_text(request.args.get("search"), 120)
        limit = min(200, max(10, _safe_int(request.args.get("limit"), 100)))
        offset = max(0, _safe_int(request.args.get("offset"), 0))

        clauses = []
        params: list[Any] = []
        if category:
            clauses.append("c.category = ?")
            params.append(category)
        if status:
            if status == "Admin Resolved":
                clauses.append("c.status IN ('Admin Resolved', 'Resolved')")
            else:
                clauses.append("c.status = ?")
                params.append(status)
        if neighborhood:
            clauses.append("c.neighborhood = ?")
            params.append(neighborhood)
        if priority:
            clauses.append("c.priority_level = ?")
            params.append(priority)
        if search:
            like = f"%{search}%"
            clauses.append("(c.complaint_code LIKE ? OR c.title LIKE ? OR c.description LIKE ? OR c.neighborhood LIKE ?)")
            params.extend([like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with db_session(DB_PATH) as conn:
            total = conn.execute(f"SELECT COUNT(*) FROM complaints c {where_sql}", params).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT c.id, c.complaint_code, c.title, c.description, c.category, c.language, c.status,
                       c.resolution_stage, c.priority_score, c.priority_level, c.neighborhood,
                       c.location_description, c.latitude, c.longitude, c.support_count, c.is_recurring,
                       c.created_at, c.user_id, ig.group_code,
                       (SELECT COUNT(*) FROM complaint_photos p WHERE p.complaint_id = c.id) AS photo_count,
                       EXISTS(SELECT 1 FROM complaint_supports cs WHERE cs.complaint_id = c.id AND cs.user_id = ?) AS has_joined
                FROM complaints c
                LEFT JOIN incident_groups ig ON ig.id = c.incident_group_id
                {where_sql}
                ORDER BY c.priority_score DESC, c.created_at DESC
                LIMIT ? OFFSET ?
                """,
                [uid] + params + [limit, offset],
            ).fetchall()

        items = []
        for r in rows:
            d = dict(r)
            d["is_mine"] = (d.pop("user_id") == uid)
            d["has_joined"] = bool(d["has_joined"])
            items.append(d)
        return jsonify({"total": total, "limit": limit, "offset": offset, "complaints": items})

    @app.route("/api/notifications")
    @login_required
    def api_notifications():
        uid = g.user["id"]
        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                "SELECT * FROM notifications WHERE user_id = ? ORDER BY created_at DESC LIMIT 50",
                (uid,),
            ).fetchall()
            unread = conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE user_id = ? AND is_read = 0",
                (uid,),
            ).fetchone()[0]
        return jsonify({"notifications": [dict(r) for r in rows], "unread_count": unread})

    @app.route("/api/notifications/read", methods=["POST"])
    @login_required
    def api_notifications_read():
        uid = g.user["id"]
        data = request.get_json(silent=True) or {}
        notif_id = data.get("notification_id")
        with db_session(DB_PATH) as conn:
            if notif_id:
                conn.execute(
                    "UPDATE notifications SET is_read = 1 WHERE id = ? AND user_id = ?",
                    (int(notif_id), uid),
                )
            else:
                conn.execute("UPDATE notifications SET is_read = 1 WHERE user_id = ?", (uid,))
        return jsonify({"ok": True})

    # ------------------------------------------------------------------
    # AI Live Duplicate Check + Complaint Submission
    # ------------------------------------------------------------------
    @app.route("/api/ai/check-duplicates", methods=["POST"])
    @login_required
    def api_check_duplicates():
        data = request.get_json(silent=True) or {}
        title = _clean_text(data.get("title"), 200)
        description = _clean_text(data.get("description"), 1500)
        category = _clean_text(data.get("category"), 80)
        lat = _safe_float(data.get("latitude"), VZM_CENTER_LAT)
        lon = _safe_float(data.get("longitude"), VZM_CENTER_LON)
        threshold = min(0.90, max(0.25, _safe_float(data.get("threshold"), DEFAULT_SIMILARITY_THRESHOLD)))
        geo_radius = min(3000.0, max(100.0, _safe_float(data.get("geo_radius_meters"), DEFAULT_GEO_RADIUS_METERS)))

        if len(f"{title} {description}".strip()) < 6:
            return jsonify({"candidates": [], "detected_language": "en"})

        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT id, complaint_code, title, description, normalized_text, category,
                       status, neighborhood, latitude, longitude, language, support_count,
                       incident_group_id
                FROM complaints
                WHERE status != 'Rejected'
                """
            ).fetchall()
            existing = [dict(r) for r in rows]

        candidates = find_duplicate_candidates(
            new_complaint={
                "title": title,
                "description": description,
                "category": category,
                "latitude": lat,
                "longitude": lon,
            },
            existing_complaints=existing,
            threshold=threshold,
            geo_radius_meters=geo_radius,
            top_k=5,
        )
        return jsonify({
            "detected_language": detect_language(f"{title} {description}"),
            "normalized_preview": preprocess_text(description, title, ""),
            "threshold": threshold,
            "geo_radius_meters": geo_radius,
            "candidates": candidates,
        })

    @app.route("/api/complaints", methods=["POST"])
    @citizen_required
    def api_create_complaint():
        is_multipart = request.content_type and "multipart/form-data" in request.content_type.lower()
        data = request.form if is_multipart else (request.get_json(silent=True) or {})

        title = _clean_text(data.get("title"), 200)
        description = _clean_text(data.get("description"), 1500)
        category = _clean_text(data.get("category"), 80)
        neighborhood = _clean_text(data.get("neighborhood") or "RTC Complex", 100)
        location_desc = _clean_text(data.get("location_description"), 240)
        idempotency_key = _clean_text(data.get("idempotency_key"), 100) or None

        lat = _safe_float(data.get("latitude"), VZM_CENTER_LAT)
        lon = _safe_float(data.get("longitude"), VZM_CENTER_LON)

        if len(title) < 4:
            return jsonify({"error": "Please enter a brief title (at least 4 characters)."}), 400
        if len(description) < 10:
            return jsonify({"error": "Please provide a clearer description (at least 10 characters)."}), 400
        if category not in CATEGORIES:
            return jsonify({"error": "Please select a valid complaint category."}), 400
        if not (math.isfinite(lat) and math.isfinite(lon) and 17.85 <= lat <= 18.35 and 83.15 <= lon <= 83.65):
            return jsonify({"error": "Coordinates appear outside the Vizianagaram service area. Please pick a valid location on the map."}), 400

        # Validate optional photo upload before touching DB
        photo_path = photo_orig = None
        if is_multipart and "photo" in request.files and request.files["photo"].filename:
            photo_path, photo_orig, err = _save_validated_photo(request.files["photo"])
            if err:
                return jsonify({"error": err}), 400

        uid = g.user["id"]
        now_iso = utc_now_iso()
        req_lang = _clean_text(data.get("language"), 16).lower()
        lang = req_lang if req_lang in ("en", "te", "mixed") else detect_language(f"{title} {description}")
        norm_text = preprocess_text(description, title, "")
        reported_severity = _clean_text(data.get("reported_severity") or "normal", 20).lower()
        if reported_severity not in ("normal", "serious", "dangerous"):
            reported_severity = "normal"

        with db_session(DB_PATH) as conn:
            # Guard against accidental duplicate rapid submission
            if idempotency_key:
                existing_idem = conn.execute(
                    "SELECT id, complaint_code FROM complaints WHERE idempotency_key = ?",
                    (idempotency_key,),
                ).fetchone()
                if existing_idem:
                    return jsonify({
                        "duplicate_request": True,
                        "complaint_id": existing_idem["id"],
                        "complaint_code": existing_idem["complaint_code"],
                        "message": "Complaint already submitted.",
                    }), 200

            code = _next_complaint_code(conn)
            prio = calculate_priority(
                description=description,
                category=category,
                neighborhood=neighborhood,
                location_description=location_desc,
                support_count=1,
                cluster_size=1,
                created_at=now_iso,
                title=title,
                reported_severity=reported_severity,
                has_photo=bool(photo_path),
            )

            cur = conn.execute(
                """
                INSERT INTO complaints
                (complaint_code, user_id, title, description, normalized_text, category, language,
                 status, priority_score, priority_level, reported_severity, ai_severity, priority_reason,
                 neighborhood, location_description, latitude, longitude, incident_group_id, ground_truth_label,
                 is_recurring, support_count, resolution_notes, assigned_to, is_synthetic, idempotency_key,
                 created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'Submitted', ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, 0, 1, '', '', 0, ?, ?, ?)
                """,
                (
                    code, uid, title, description, norm_text, category, lang,
                    prio["score"], prio["level"], prio["reported_severity"], prio["ai_severity"], prio["explanation"],
                    neighborhood, location_desc, round(lat, 6), round(lon, 6), idempotency_key, now_iso, now_iso,
                ),
            )
            new_cid = cur.lastrowid

            conn.execute(
                """
                INSERT INTO priority_audit_log
                (complaint_id, old_level, new_level, old_score, new_score, action, reason, changed_by, created_at)
                VALUES (?, NULL, ?, NULL, ?, 'ai_assessed', ?, ?, ?)
                """,
                (new_cid, prio["level"], prio["score"], prio["explanation"], uid, now_iso),
            )

            if photo_path:
                conn.execute(
                    """
                    INSERT INTO complaint_photos
                    (complaint_id, file_path, original_name, caption, photo_type, uploaded_by, is_synthetic, uploaded_at)
                    VALUES (?, ?, ?, 'Citizen submitted BEFORE evidence photo', 'before', ?, 0, ?)
                    """,
                    (new_cid, photo_path, photo_orig or "photo.jpg", uid, now_iso),
                )

            conn.execute(
                """
                INSERT INTO status_history (complaint_id, old_status, new_status, changed_by, note, created_at)
                VALUES (?, NULL, 'Submitted', ?, 'Complaint submitted via FIXORA citizen portal.', ?)
                """,
                (new_cid, uid, now_iso),
            )

            # Run real AI duplicate detection against existing complaints
            other_rows = conn.execute(
                """
                SELECT id, complaint_code, title, description, normalized_text, category,
                       status, neighborhood, latitude, longitude, language, support_count,
                       incident_group_id
                FROM complaints
                WHERE id != ? AND status != 'Rejected'
                """,
                (new_cid,),
            ).fetchall()
            candidates = find_duplicate_candidates(
                new_complaint={
                    "title": title,
                    "description": description,
                    "category": category,
                    "latitude": lat,
                    "longitude": lon,
                },
                existing_complaints=[dict(r) for r in other_rows],
                threshold=DEFAULT_SIMILARITY_THRESHOLD,
                geo_radius_meters=DEFAULT_GEO_RADIUS_METERS,
                top_k=5,
            )

            for cand in candidates:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO duplicate_suggestions
                    (source_complaint_id, target_complaint_id, incident_group_id,
                     semantic_score, geo_distance_meters, geo_score, combined_score,
                     explanation, status, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Pending', ?)
                    """,
                    (
                        new_cid,
                        cand["complaint_id"],
                        cand.get("incident_group_id"),
                        cand["semantic_score"],
                        cand["geo_distance_meters"],
                        cand["geo_score"],
                        cand["combined_score"],
                        cand["explanation"],
                        now_iso,
                    ),
                )

            # Incrementally refresh AI incident clusters so admin sees updated cluster immediately!
            if candidates:
                try:
                    match_complaint_to_verified_or_candidate(
                        conn,
                        new_cid,
                        threshold=DEFAULT_SIMILARITY_THRESHOLD,
                        geo_radius_meters=DEFAULT_GEO_RADIUS_METERS,
                    )
                except Exception:
                    pass

            _notify_user(
                conn,
                uid,
                new_cid,
                f"Complaint {code} Submitted",
                f"Your {category} report in {neighborhood} has been registered.",
                "submission",
            )
            if candidates:
                top = candidates[0]
                _notify_user(
                    conn,
                    uid,
                    new_cid,
                    "Possible Duplicate Incident Found",
                    f"AI found a {int(round(top['combined_score']*100))}% match with {top['complaint_code']} ({top['title']}). You can join it to boost priority.",
                    "duplicate",
                )

            if prio["level"] == "Critical":
                for adm in conn.execute("SELECT id FROM users WHERE role = 'admin'").fetchall():
                    _notify_user(
                        conn,
                        adm["id"],
                        new_cid,
                        f"🚨 Critical Alert: {code}",
                        f"Urgent {category} issue in {neighborhood}: {title}. {prio['explanation']}",
                        "critical_alert",
                    )

            row = conn.execute("SELECT * FROM complaints WHERE id = ?", (new_cid,)).fetchone()

        return jsonify({
            "complaint": dict(row),
            "priority_breakdown": prio,
            "duplicate_candidates": candidates,
        }), 201

    @app.route("/api/complaints/<int:complaint_id>/join", methods=["POST"])
    @citizen_required
    def api_join_incident(complaint_id: int):
        uid = g.user["id"]
        data = request.get_json(silent=True) or {}
        note = _clean_text(data.get("note") or "Experiencing the same civic issue.", 300)
        source_complaint_id = data.get("source_complaint_id")
        now_iso = utc_now_iso()

        with db_session(DB_PATH) as conn:
            target = conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
            if not target:
                return jsonify({"error": "Incident not found."}), 404
            if target["user_id"] == uid:
                return jsonify({"error": "You are already the reporter of this complaint."}), 400
            if target["status"] == "Rejected":
                return jsonify({"error": "Cannot join a rejected complaint."}), 400

            gid = target["incident_group_id"]
            if not gid:
                # Promote target into a new incident group if needed
                next_g = (conn.execute("SELECT MAX(id) FROM incident_groups").fetchone()[0] or 0) + 1
                gcode = f"INC-AI-{next_g:03d}"
                cur = conn.execute(
                    """
                    INSERT INTO incident_groups
                    (group_code, title, summary, category, neighborhood, latitude, longitude,
                     status, priority_score, priority_level, support_count, is_recurring,
                     source_type, is_synthetic, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, 'ai_detected', 0, ?, ?)
                    """,
                    (
                        gcode, target["title"], target["description"][:200], target["category"],
                        target["neighborhood"], target["latitude"], target["longitude"],
                        target["status"], target["priority_score"], target["priority_level"],
                        now_iso, now_iso,
                    ),
                )
                gid = cur.lastrowid
                conn.execute("UPDATE complaints SET incident_group_id = ? WHERE id = ?", (gid, complaint_id))

            res = conn.execute(
                """
                INSERT OR IGNORE INTO complaint_supports (complaint_id, incident_group_id, user_id, note, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (complaint_id, gid, uid, note, now_iso),
            )
            already_joined = (res.rowcount == 0)

            # Link the citizen's newly submitted duplicate complaint if provided & owned by them
            if source_complaint_id:
                src = conn.execute("SELECT id, user_id FROM complaints WHERE id = ?", (int(source_complaint_id),)).fetchone()
                if src and src["user_id"] == uid and src["id"] != complaint_id:
                    conn.execute(
                        "UPDATE complaints SET incident_group_id = ?, updated_at = ? WHERE id = ?",
                        (gid, now_iso, src["id"]),
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO duplicate_suggestions
                        (source_complaint_id, target_complaint_id, incident_group_id,
                         semantic_score, geo_distance_meters, geo_score, combined_score,
                         explanation, status, created_at)
                        VALUES (?, ?, ?, 0.75, 100.0, 0.85, 0.79, 'Citizen confirmed same incident & joined', 'Pending', ?)
                        """,
                        (src["id"], complaint_id, gid, now_iso),
                    )

            # Recount support & recompute transparent priority
            new_support = 1 + conn.execute(
                "SELECT COUNT(*) FROM complaint_supports WHERE complaint_id = ?",
                (complaint_id,),
            ).fetchone()[0]
            group_members = conn.execute(
                "SELECT COUNT(*) FROM complaints WHERE incident_group_id = ?",
                (gid,),
            ).fetchone()[0]
            prio = calculate_priority(
                description=target["description"],
                category=target["category"],
                neighborhood=target["neighborhood"],
                location_description=target["location_description"],
                support_count=new_support,
                cluster_size=group_members,
                created_at=target["created_at"],
                is_recurring=bool(target["is_recurring"]),
                title=target["title"],
                reported_severity=(target["reported_severity"] if "reported_severity" in target.keys() else "normal"),
            )
            if target["priority_overridden"] if "priority_overridden" in target.keys() else 0:
                new_score = target["priority_score"]
                new_level = target["priority_level"]
                conn.execute(
                    "UPDATE complaints SET support_count = ?, updated_at = ? WHERE id = ?",
                    (new_support, now_iso, complaint_id),
                )
            else:
                new_score = prio["score"]
                new_level = prio["level"]
                conn.execute(
                    "UPDATE complaints SET support_count = ?, priority_score = ?, priority_level = ?, priority_reason = ?, updated_at = ? WHERE id = ?",
                    (new_support, new_score, new_level, prio["explanation"], now_iso, complaint_id),
                )
            conn.execute(
                "UPDATE incident_groups SET support_count = ?, priority_score = ?, priority_level = ?, updated_at = ? WHERE id = ?",
                (new_support, new_score, new_level, now_iso, gid),
            )

            if not already_joined:
                _notify_user(
                    conn, uid, complaint_id,
                    f"Joined Incident {target['complaint_code']}",
                    f"You are now supporting \"{target['title']}\". Community support count is {new_support}.",
                    "join",
                )
                if target["user_id"] != uid:
                    _notify_user(
                        conn, target["user_id"], complaint_id,
                        "Another Citizen Joined Your Incident",
                        f"Support for {target['complaint_code']} increased to {new_support}, boosting priority to {prio['level']}.",
                        "join",
                    )

        return jsonify({
            "ok": True,
            "already_joined": already_joined,
            "complaint_id": complaint_id,
            "incident_group_id": gid,
            "support_count": new_support,
            "priority_score": prio["score"],
            "priority_level": prio["level"],
        })

    @app.route("/api/complaints/<int:complaint_id>/verify-resolution", methods=["POST"])
    @citizen_required
    def api_verify_resolution(complaint_id: int):
        """Two-stage Stage 2: individual citizen YES/NO resolution confirmation."""
        uid = g.user["id"]
        is_multipart = request.content_type and "multipart/form-data" in request.content_type.lower()
        data = request.form if is_multipart else (request.get_json(silent=True) or {})
        decision = _clean_text(data.get("decision"), 20).lower()
        if decision in ("yes", "solved", "confirm", "confirmed"):
            decision = "confirmed"
        elif decision in ("no", "not_solved", "dispute", "disputed", "persists"):
            decision = "disputed"
        else:
            return jsonify({"error": "Decision must be 'confirmed' (YES) or 'disputed' (NO)."}), 400

        explanation = _clean_text(data.get("explanation") or data.get("comments") or "", 800)
        if decision == "disputed" and len(explanation) < 5:
            return jsonify({"error": "Please provide a written explanation describing why the problem still exists."}), 400

        photo_path = photo_orig = None
        if is_multipart and "photo" in request.files and request.files["photo"].filename:
            photo_path, photo_orig, err = _save_validated_photo(request.files["photo"])
            if err:
                return jsonify({"error": err}), 400

        now_iso = utc_now_iso()
        with db_session(DB_PATH) as conn:
            comp = conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
            if not comp:
                return jsonify({"error": "Complaint not found."}), 404
            is_supporter = bool(
                conn.execute(
                    "SELECT 1 FROM complaint_supports WHERE complaint_id = ? AND user_id = ?",
                    (complaint_id, uid),
                ).fetchone()
            )
            if g.user["role"] != "admin" and comp["user_id"] != uid and not is_supporter:
                return jsonify({"error": "Only the reporter or citizens who joined this incident can confirm its resolution."}), 403
            if comp["status"] not in CONFIRMABLE_STATUSES:
                return jsonify({"error": "Resolution verification is only available after the administrator marks the issue resolved."}), 400

            conn.execute(
                """
                INSERT INTO resolution_verifications (complaint_id, user_id, decision, explanation, photo_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(complaint_id, user_id) DO UPDATE SET
                  decision = excluded.decision,
                  explanation = excluded.explanation,
                  photo_path = CASE WHEN excluded.photo_path != '' THEN excluded.photo_path ELSE resolution_verifications.photo_path END,
                  updated_at = excluded.updated_at
                """,
                (complaint_id, uid, decision, explanation, photo_path or "", now_iso, now_iso),
            )

            if photo_path:
                conn.execute(
                    """
                    INSERT INTO complaint_photos
                    (complaint_id, file_path, original_name, caption, photo_type, uploaded_by, is_synthetic, uploaded_at)
                    VALUES (?, ?, ?, ?, 'citizen_followup', ?, 0, ?)
                    """,
                    (complaint_id, photo_path, photo_orig or "followup.jpg", f"Citizen {decision} follow-up photo", uid, now_iso),
                )

            # Recompute aggregate confirmation status honestly (non-responders stay pending!)
            ver_rows = conn.execute(
                "SELECT decision FROM resolution_verifications WHERE complaint_id = ?",
                (complaint_id,),
            ).fetchall()
            disputed_cnt = sum(1 for v in ver_rows if v["decision"] == "disputed")
            confirmed_cnt = sum(1 for v in ver_rows if v["decision"] == "confirmed")

            old_status = comp["status"]
            if decision == "disputed" or disputed_cnt > 0:
                new_status = "Resolution Disputed"
                new_stage = "disputed"
                conn.execute(
                    "UPDATE complaints SET status = ?, resolution_stage = ?, updated_at = ? WHERE id = ?",
                    (new_status, new_stage, now_iso, complaint_id),
                )
                conn.execute(
                    """
                    INSERT INTO status_history (complaint_id, old_status, new_status, changed_by, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (complaint_id, old_status, new_status, uid, f"Citizen disputed resolution: {explanation}", now_iso),
                )
                # Notify all administrators about the dispute!
                for adm in conn.execute("SELECT id FROM users WHERE role = 'admin'").fetchall():
                    _notify_user(
                        conn, adm["id"], complaint_id,
                        f"Resolution Disputed: {comp['complaint_code']}",
                        f"A citizen reported that {comp['complaint_code']} is NOT solved: {explanation}",
                        "dispute",
                    )
            else:
                new_status = "Citizen Confirmed"
                new_stage = "citizen_confirmed"
                conn.execute(
                    "UPDATE complaints SET status = ?, resolution_stage = ?, updated_at = ? WHERE id = ?",
                    (new_status, new_stage, now_iso, complaint_id),
                )
                conn.execute(
                    """
                    INSERT INTO status_history (complaint_id, old_status, new_status, changed_by, note, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (complaint_id, old_status, new_status, uid, f"Citizen confirmed issue is solved. {explanation}".strip(), now_iso),
                )

            summary = _resolution_confirmation_summary(conn, complaint_id, comp["user_id"])

        return jsonify({
            "ok": True,
            "decision": decision,
            "status": new_status,
            "resolution_stage": new_stage,
            "confirmed_count": confirmed_cnt,
            "disputed_count": disputed_cnt,
            "resolution_summary": summary,
        })

    def _resolution_confirmation_summary(conn: Any, complaint_id: int, owner_user_id: int) -> dict[str, int]:
        sup_ids = {
            r["user_id"]
            for r in conn.execute("SELECT DISTINCT user_id FROM complaint_supports WHERE complaint_id = ?", (complaint_id,)).fetchall()
        }
        eligible_ids = sup_ids | {owner_user_id}
        ver_rows = conn.execute(
            "SELECT user_id, decision FROM resolution_verifications WHERE complaint_id = ?",
            (complaint_id,),
        ).fetchall()
        confirmed = sum(1 for v in ver_rows if v["decision"] == "confirmed")
        disputed = sum(1 for v in ver_rows if v["decision"] == "disputed")
        responded = len(ver_rows)
        total_notified = max(len(eligible_ids), responded)
        return {
            "notified": total_notified,
            "confirmed": confirmed,
            "disputed": disputed,
            "awaiting": max(0, total_notified - responded),
        }

    @app.route("/api/complaints/<int:complaint_id>/feedback", methods=["POST"])
    @citizen_required
    def api_submit_feedback(complaint_id: int):
        uid = g.user["id"]
        is_multipart = request.content_type and "multipart/form-data" in request.content_type.lower()
        data = request.form if is_multipart else (request.get_json(silent=True) or {})
        rating = _safe_int(data.get("rating"), 0)
        confirmed = 1 if data.get("resolution_confirmed") in (True, 1, "1", "true", "yes", "confirmed") else 0
        comments = _clean_text(data.get("comments"), 600)
        explanation = _clean_text(data.get("explanation") or comments, 800)
        reopen = data.get("reopen") in (True, 1, "1", "true", "yes") or (confirmed == 0 and data.get("auto_reopen") in (True, "true", "1"))

        if rating < 1 or rating > 5:
            return jsonify({"error": "Please select a rating between 1 and 5 stars."}), 400

        # Mandatory explanation for ratings of 1, 2, or 3!
        if rating <= 3 and len(explanation.strip()) < 5:
            return jsonify({
                "error": "A written explanation is required for ratings of 1, 2, or 3 stars. Please tell us what went wrong.",
            }), 400

        photo_path = photo_orig = None
        if is_multipart and "photo" in request.files and request.files["photo"].filename:
            photo_path, photo_orig, err = _save_validated_photo(request.files["photo"])
            if err:
                return jsonify({"error": err}), 400

        now_iso = utc_now_iso()
        with db_session(DB_PATH) as conn:
            comp = conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
            if not comp:
                return jsonify({"error": "Complaint not found."}), 404
            # Check ownership or supporter access (citizens cannot edit others' feedback)
            is_supporter = conn.execute(
                "SELECT 1 FROM complaint_supports WHERE complaint_id = ? AND user_id = ?",
                (complaint_id, uid),
            ).fetchone()
            if g.user["role"] != "admin" and comp["user_id"] != uid and not is_supporter:
                return jsonify({"error": "You can only submit feedback for complaints you reported or joined."}), 403
            if comp["status"] not in CONFIRMABLE_STATUSES + ("Reopened",):
                return jsonify({"error": "Feedback can only be submitted after a complaint is resolved."}), 400

            conn.execute(
                """
                INSERT INTO feedback (complaint_id, user_id, resolution_confirmed, rating, comments, explanation, evidence_photo_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(complaint_id, user_id) DO UPDATE SET
                  resolution_confirmed = excluded.resolution_confirmed,
                  rating = excluded.rating,
                  comments = excluded.comments,
                  explanation = excluded.explanation,
                  evidence_photo_path = CASE WHEN excluded.evidence_photo_path != '' THEN excluded.evidence_photo_path ELSE feedback.evidence_photo_path END,
                  updated_at = excluded.updated_at
                """,
                (complaint_id, uid, confirmed, rating, comments or explanation, explanation, photo_path or "", now_iso, now_iso),
            )

            if photo_path:
                conn.execute(
                    """
                    INSERT INTO complaint_photos
                    (complaint_id, file_path, original_name, caption, photo_type, uploaded_by, is_synthetic, uploaded_at)
                    VALUES (?, ?, ?, ?, 'citizen_followup', ?, 0, ?)
                    """,
                    (complaint_id, photo_path, photo_orig or "feedback.jpg", f"Citizen feedback photo (rating {rating}/5)", uid, now_iso),
                )

            # Sync individual verification record
            ver_dec = "confirmed" if confirmed == 1 else "disputed"
            conn.execute(
                """
                INSERT INTO resolution_verifications (complaint_id, user_id, decision, explanation, photo_path, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(complaint_id, user_id) DO UPDATE SET
                  decision = excluded.decision,
                  explanation = excluded.explanation,
                  photo_path = CASE WHEN excluded.photo_path != '' THEN excluded.photo_path ELSE resolution_verifications.photo_path END,
                  updated_at = excluded.updated_at
                """,
                (complaint_id, uid, ver_dec, explanation, photo_path or "", now_iso, now_iso),
            )

            if reopen:
                conn.execute(
                    "UPDATE complaints SET status = 'Reopened', resolution_stage = 'disputed', updated_at = ? WHERE id = ?",
                    (now_iso, complaint_id),
                )
                conn.execute(
                    """
                    INSERT INTO status_history (complaint_id, old_status, new_status, changed_by, note, created_at)
                    VALUES (?, ?, 'Reopened', ?, ?, ?)
                    """,
                    (complaint_id, comp["status"], uid, f"Citizen reported issue persists: {explanation or 'No comment'}", now_iso),
                )
                _notify_user(
                    conn, uid, complaint_id,
                    f"Complaint {comp['complaint_code']} Reopened",
                    "Your feedback indicated the issue persists. Municipal team has been notified.",
                    "status",
                )
                for adm in conn.execute("SELECT id FROM users WHERE role = 'admin'").fetchall():
                    _notify_user(
                        conn, adm["id"], complaint_id,
                        f"Reopened via Low Rating: {comp['complaint_code']}",
                        f"Citizen rated {rating}/5 and requested reopening: {explanation}",
                        "dispute",
                    )

        return jsonify({"ok": True, "reopened": reopen, "rating": rating, "photo_uploaded": bool(photo_path)})

    @app.route("/api/complaints/<int:complaint_id>/reopen", methods=["POST"])
    @citizen_required
    def api_reopen_complaint(complaint_id: int):
        uid = g.user["id"]
        data = request.get_json(silent=True) or {}
        reason = _clean_text(data.get("reason") or "Issue persists after resolution.", 400)
        now_iso = utc_now_iso()

        with db_session(DB_PATH) as conn:
            comp = conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
            if not comp:
                return jsonify({"error": "Complaint not found."}), 404
            is_supporter = conn.execute(
                "SELECT 1 FROM complaint_supports WHERE complaint_id = ? AND user_id = ?",
                (complaint_id, uid),
            ).fetchone()
            if g.user["role"] != "admin" and comp["user_id"] != uid and not is_supporter:
                return jsonify({"error": "Not authorized to reopen this complaint."}), 403
            if comp["status"] not in ("Resolved", "Admin Resolved", "Resolution Disputed", "Citizen Confirmed"):
                return jsonify({"error": "Only resolved or disputed complaints can be reopened."}), 400

            conn.execute(
                "UPDATE complaints SET status = 'Reopened', resolution_stage = 'disputed', updated_at = ? WHERE id = ?",
                (now_iso, complaint_id),
            )
            conn.execute(
                """
                INSERT INTO status_history (complaint_id, old_status, new_status, changed_by, note, created_at)
                VALUES (?, ?, 'Reopened', ?, ?, ?)
                """,
                (complaint_id, comp["status"], uid, reason, now_iso),
            )
            _notify_user(
                conn, comp["user_id"], complaint_id,
                f"Complaint {comp['complaint_code']} Reopened",
                f"Status changed to Reopened. Reason: {reason}",
                "status",
            )
        return jsonify({"ok": True, "status": "Reopened"})

    # ------------------------------------------------------------------
    # Complaint Detail & Photo Upload API
    # ------------------------------------------------------------------
    @app.route("/api/complaints/<int:complaint_id>")
    @login_required
    def api_complaint_detail(complaint_id: int):
        uid = g.user["id"]
        is_admin = g.user["role"] == "admin"

        with db_session(DB_PATH) as conn:
            row = conn.execute(
                """
                SELECT c.*, u.full_name AS reporter_name, u.user_code AS reporter_code,
                       u.email AS reporter_email, u.phone AS reporter_phone,
                       ig.group_code, ig.title AS group_title, ig.summary AS group_summary
                FROM complaints c
                JOIN users u ON u.id = c.user_id
                LEFT JOIN incident_groups ig ON ig.id = c.incident_group_id
                WHERE c.id = ?
                """,
                (complaint_id,),
            ).fetchone()
            if not row:
                return jsonify({"error": "Complaint not found."}), 404

            comp = dict(row)
            is_owner = (comp["user_id"] == uid)
            is_supporter = bool(
                conn.execute(
                    "SELECT 1 FROM complaint_supports WHERE complaint_id = ? AND user_id = ?",
                    (complaint_id, uid),
                ).fetchone()
            )

            # Strictly protect other citizens' private contact details!
            if not (is_admin or is_owner):
                comp.pop("reporter_email", None)
                comp.pop("reporter_phone", None)
                comp["reporter_name"] = f"Citizen ({comp['reporter_code']})"
                comp.pop("ground_truth_label", None)

            photos = [
                dict(p)
                for p in conn.execute(
                    """
                    SELECT p.*, u.full_name AS uploader_name, u.role AS uploader_role
                    FROM complaint_photos p
                    LEFT JOIN users u ON u.id = p.uploaded_by
                    WHERE p.complaint_id = ?
                    ORDER BY p.uploaded_at DESC
                    """,
                    (complaint_id,),
                ).fetchall()
            ]
            # Strip private uploader full name for other citizens viewing photos
            if not (is_admin or is_owner):
                for p in photos:
                    p["uploader_name"] = "Administrator" if p.get("uploader_role") == "admin" else "Citizen"
            photos_grouped = {
                "before": [p for p in photos if (p.get("photo_type") or "before") == "before"],
                "after": [p for p in photos if p.get("photo_type") == "after"],
                "citizen_followup": [p for p in photos if p.get("photo_type") == "citizen_followup"],
            }
            my_ver_row = conn.execute(
                "SELECT * FROM resolution_verifications WHERE complaint_id = ? AND user_id = ?",
                (complaint_id, uid),
            ).fetchone()
            my_verification = dict(my_ver_row) if my_ver_row else None
            res_summary = _resolution_confirmation_summary(conn, complaint_id, comp["user_id"])
            verifications_list = []
            if is_admin:
                verifications_list = [
                    dict(v)
                    for v in conn.execute(
                        """
                        SELECT rv.*, u.full_name, u.user_code
                        FROM resolution_verifications rv
                        JOIN users u ON u.id = rv.user_id
                        WHERE rv.complaint_id = ?
                        ORDER BY rv.updated_at DESC, rv.created_at DESC
                        """,
                        (complaint_id,),
                    ).fetchall()
                ]
            history = [
                dict(h)
                for h in conn.execute(
                    """
                    SELECT h.*, u.full_name AS actor_name, u.role AS actor_role
                    FROM status_history h
                    LEFT JOIN users u ON u.id = h.changed_by
                    WHERE h.complaint_id = ?
                    ORDER BY h.id ASC
                    """,
                    (complaint_id,),
                ).fetchall()
            ]
            related = []
            if comp.get("incident_group_id"):
                related = [
                    dict(r)
                    for r in conn.execute(
                        """
                        SELECT id, complaint_code, title, language, status, neighborhood, support_count, created_at
                        FROM complaints
                        WHERE incident_group_id = ? AND id != ?
                        ORDER BY created_at DESC
                        """,
                        (comp["incident_group_id"], complaint_id),
                    ).fetchall()
                ]
            dups = [
                dict(d)
                for d in conn.execute(
                    """
                    SELECT ds.*, c2.complaint_code AS other_code, c2.title AS other_title,
                           c2.status AS other_status, c2.neighborhood AS other_neighborhood,
                           c2.language AS other_language
                    FROM duplicate_suggestions ds
                    JOIN complaints c2 ON c2.id = CASE WHEN ds.source_complaint_id = ? THEN ds.target_complaint_id ELSE ds.source_complaint_id END
                    WHERE ds.source_complaint_id = ? OR ds.target_complaint_id = ?
                    ORDER BY ds.combined_score DESC
                    """,
                    (complaint_id, complaint_id, complaint_id),
                ).fetchall()
            ]
            fb_rows = []
            if is_admin:
                fb_rows = [
                    dict(f)
                    for f in conn.execute(
                        """
                        SELECT f.*, u.full_name, u.user_code
                        FROM feedback f JOIN users u ON u.id = f.user_id
                        WHERE f.complaint_id = ? ORDER BY f.created_at DESC
                        """,
                        (complaint_id,),
                    ).fetchall()
                ]
            else:
                fb_rows = [
                    dict(f)
                    for f in conn.execute(
                        "SELECT * FROM feedback WHERE complaint_id = ? AND user_id = ?",
                        (complaint_id, uid),
                    ).fetchall()
                ]

            prio_audit = [
                dict(pa)
                for pa in conn.execute(
                    """
                    SELECT pa.*, u.full_name AS actor_name, u.role AS actor_role
                    FROM priority_audit_log pa
                    LEFT JOIN users u ON u.id = pa.changed_by
                    WHERE pa.complaint_id = ?
                    ORDER BY pa.id DESC
                    """,
                    (complaint_id,),
                ).fetchall()
            ] if is_admin else []

        prio = calculate_priority(
            description=comp["description"],
            category=comp["category"],
            neighborhood=comp["neighborhood"],
            location_description=comp.get("location_description", ""),
            support_count=comp["support_count"],
            cluster_size=len(related) + 1,
            created_at=comp["created_at"],
            is_recurring=bool(comp["is_recurring"]),
            title=comp["title"],
            reported_severity=comp.get("reported_severity") or "normal",
            has_photo=bool(photos),
        )
        # Keep stored override level/score authoritative if admin manually changed it
        if comp.get("priority_overridden"):
            prio["effective_level"] = comp["priority_level"]
            prio["effective_score"] = comp["priority_score"]
            prio["overridden"] = True
            prio["override_reason"] = comp.get("priority_override_reason") or ""
        else:
            prio["effective_level"] = comp["priority_level"] or prio["level"]
            prio["effective_score"] = comp["priority_score"] if comp.get("priority_score") is not None else prio["score"]
            prio["overridden"] = False
            prio["override_reason"] = ""
        if comp.get("priority_reason"):
            prio["stored_reason"] = comp["priority_reason"]

        return jsonify({
            "complaint": comp,
            "google_maps_url": f"https://www.google.com/maps/search/?api=1&query={comp['latitude']},{comp['longitude']}",
            "permissions": {
                "is_admin": is_admin,
                "is_owner": is_owner,
                "is_supporter": is_supporter,
                "can_join": (not is_owner and not is_supporter and comp["status"] != "Rejected"),
                "can_verify_resolution": ((is_owner or is_supporter) and comp["status"] in CONFIRMABLE_STATUSES),
                "can_feedback": ((is_owner or is_supporter) and comp["status"] in CONFIRMABLE_STATUSES + ("Reopened",)),
                "can_reopen": ((is_owner or is_supporter or is_admin) and comp["status"] in ("Resolved", "Admin Resolved", "Resolution Disputed", "Citizen Confirmed")),
            },
            "priority_breakdown": prio,
            "priority_audit_log": prio_audit,
            "photos": photos,
            "photos_grouped": photos_grouped,
            "resolution_summary": res_summary,
            "my_verification": my_verification,
            "verifications": verifications_list,
            "status_history": history,
            "related_incidents": related,
            "duplicate_suggestions": dups,
            "feedback": fb_rows,
        })

    @app.route("/api/complaints/<int:complaint_id>/photos", methods=["POST"])
    @login_required
    def api_upload_photo(complaint_id: int):
        if "photo" not in request.files or not request.files["photo"].filename:
            return jsonify({"error": "Please select a JPG, JPEG, or PNG photo."}), 400
        requested_type = _clean_text(request.form.get("photo_type") or "before", 30).lower()
        if requested_type not in PHOTO_TYPES:
            requested_type = "before"

        with db_session(DB_PATH) as conn:
            comp = conn.execute("SELECT id, user_id FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
            if not comp:
                return jsonify({"error": "Complaint not found."}), 404
            is_admin = g.user["role"] == "admin"
            is_owner = comp["user_id"] == g.user["id"]
            if requested_type == "after" and not is_admin:
                return jsonify({"error": "Only administrators can upload AFTER resolution photographs."}), 403
            if not (is_admin or is_owner):
                return jsonify({"error": "Only the complaint reporter or administrator can upload photos."}), 403

        photo_path, photo_orig, err = _save_validated_photo(request.files["photo"])
        if err:
            return jsonify({"error": err}), 400

        default_caption = {
            "before": "Before evidence photo",
            "after": "Administrator AFTER resolution photo",
            "citizen_followup": "Citizen follow-up photo",
        }[requested_type]
        caption = _clean_text(request.form.get("caption") or default_caption, 200)
        with db_session(DB_PATH) as conn:
            cur = conn.execute(
                """
                INSERT INTO complaint_photos
                (complaint_id, file_path, original_name, caption, photo_type, uploaded_by, is_synthetic, uploaded_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (complaint_id, photo_path, photo_orig or "photo.jpg", caption, requested_type, g.user["id"], utc_now_iso()),
            )
            photo = dict(conn.execute("SELECT * FROM complaint_photos WHERE id = ?", (cur.lastrowid,)).fetchone())
        return jsonify({"photo": photo}), 201

    # ------------------------------------------------------------------
    # Administrator Analytics, Review, AI & GIS Endpoints
    # ------------------------------------------------------------------
    def _compute_avg_resolution_hours(conn: Any, where_sql: str = "", params: list[Any] | None = None) -> tuple[float, int]:
        p = list(params or [])
        extra = "status IN ('Admin Resolved', 'Resolved', 'Citizen Confirmed') AND (admin_resolved_at IS NOT NULL OR resolved_at IS NOT NULL)"
        clause = f"{where_sql} AND {extra}" if where_sql else f"WHERE {extra}"
        rows = conn.execute(
            f"SELECT created_at, COALESCE(admin_resolved_at, resolved_at) AS res_at FROM complaints {clause}",
            p,
        ).fetchall()
        diffs: list[float] = []
        for r in rows:
            try:
                c_dt = datetime.fromisoformat(str(r["created_at"]).replace("Z", "+00:00"))
                r_dt = datetime.fromisoformat(str(r["res_at"]).replace("Z", "+00:00"))
                if c_dt.tzinfo is None:
                    c_dt = c_dt.replace(tzinfo=timezone.utc)
                if r_dt.tzinfo is None:
                    r_dt = r_dt.replace(tzinfo=timezone.utc)
                hrs = (r_dt - c_dt).total_seconds() / 3600.0
                if hrs >= 0:
                    diffs.append(hrs)
            except Exception:
                continue
        if not diffs:
            return 0.0, 0
        return round(sum(diffs) / len(diffs), 1), len(diffs)

    def _bucket_stats_from_rows(rows: list[Any], key_fn: Any) -> list[dict[str, Any]]:
        buckets: dict[str, dict[str, Any]] = {}
        for r in rows:
            k = key_fn(r)
            if k not in buckets:
                buckets[k] = {
                    "key": k,
                    "total": 0,
                    "citizen_submitted": 0,
                    "grouped": 0,
                    "pending": 0,
                    "in_progress": 0,
                    "resolved": 0,
                    "reopened_disputed": 0,
                    "rejected": 0,
                    "critical": 0,
                    "_users": set(),
                }
            b = buckets[k]
            st = r["status"]
            b["total"] += 1
            b["citizen_submitted"] += 1
            if r["incident_group_id"] is not None:
                b["grouped"] += 1
            if st in ("Submitted", "Under Review", "Verified"):
                b["pending"] += 1
            elif st in ("Assigned", "In Progress"):
                b["in_progress"] += 1
            elif st in ("Admin Resolved", "Resolved", "Citizen Confirmed"):
                b["resolved"] += 1
            elif st in ("Reopened", "Resolution Disputed"):
                b["reopened_disputed"] += 1
            elif st == "Rejected":
                b["rejected"] += 1
            if r["priority_level"] == "Critical":
                b["critical"] += 1
            b["_users"].add(r["user_id"])
        out = []
        for k in sorted(buckets.keys()):
            b = buckets[k]
            users = b.pop("_users")
            b["unique_citizens"] = len(users)
            out.append(b)
        return out

    def _iso_week_bounds(iso_str: str) -> tuple[str, str, str]:
        try:
            dt = datetime.strptime(iso_str[:10], "%Y-%m-%d")
            y, w, _ = dt.isocalendar()
            start = dt - timedelta(days=dt.weekday())
            end = start + timedelta(days=6)
            return f"{y}-W{w:02d}", start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        except Exception:
            d = iso_str[:10]
            return d, d, d

    def _month_label(ym: str) -> str:
        try:
            return datetime.strptime(ym + "-01", "%Y-%m-%d").strftime("%b %Y")
        except Exception:
            return ym

    def _day_label(ymd: str) -> str:
        try:
            return datetime.strptime(ymd, "%Y-%m-%d").strftime("%d %b")
        except Exception:
            return ymd

    def _parse_date_range() -> tuple[str, str]:
        start_d = _clean_text(request.args.get("start_date"), 10)
        end_d = _clean_text(request.args.get("end_date"), 10)
        if start_d and not re.match(r"^\d{4}-\d{2}-\d{2}$", start_d):
            start_d = ""
        if end_d and not re.match(r"^\d{4}-\d{2}-\d{2}$", end_d):
            end_d = ""
        return start_d, end_d

    @app.route("/api/admin/stats")
    @admin_required
    def api_admin_stats():
        with db_session(DB_PATH) as conn:
            total = conn.execute("SELECT COUNT(*) FROM complaints").fetchone()[0]
            pending_comp = conn.execute("SELECT COUNT(*) FROM complaints WHERE status IN ('Submitted', 'Under Review', 'Verified', 'Reopened')").fetchone()[0]
            pending_strict = conn.execute("SELECT COUNT(*) FROM complaints WHERE status IN ('Submitted', 'Under Review', 'Verified')").fetchone()[0]
            in_prog = conn.execute("SELECT COUNT(*) FROM complaints WHERE status IN ('Assigned', 'In Progress')").fetchone()[0]
            admin_res = conn.execute("SELECT COUNT(*) FROM complaints WHERE status IN ('Admin Resolved', 'Resolved')").fetchone()[0]
            cit_confirmed = conn.execute("SELECT COUNT(*) FROM complaints WHERE status = 'Citizen Confirmed'").fetchone()[0]
            disputed = conn.execute("SELECT COUNT(*) FROM complaints WHERE status = 'Resolution Disputed'").fetchone()[0]
            reopened = conn.execute("SELECT COUNT(*) FROM complaints WHERE status = 'Reopened'").fetchone()[0]
            rejected = conn.execute("SELECT COUNT(*) FROM complaints WHERE status = 'Rejected'").fetchone()[0]
            critical_cnt = conn.execute("SELECT COUNT(*) FROM complaints WHERE priority_level = 'Critical' AND status NOT IN ('Citizen Confirmed', 'Resolved', 'Admin Resolved', 'Rejected')").fetchone()[0]
            total_resolved = admin_res + cit_confirmed
            reopened_disputed = reopened + disputed
            resolution_pct = round((total_resolved / total) * 100.0, 1) if total > 0 else 0.0
            avg_res_hrs, res_sample = _compute_avg_resolution_hours(conn)
            avg_res_days = round(avg_res_hrs / 24.0, 1) if avg_res_hrs > 0 else 0.0
            citizens = conn.execute("SELECT COUNT(*) FROM users WHERE role = 'citizen'").fetchone()[0]
            groups = conn.execute("SELECT COUNT(*) FROM incident_groups").fetchone()[0]
            cand_clusters = conn.execute("SELECT COUNT(*) FROM incident_groups WHERE verification_status = 'pending'").fetchone()[0]
            ver_clusters = conn.execute("SELECT COUNT(*) FROM incident_groups WHERE verification_status = 'verified' OR source_type = 'admin_verified'").fetchone()[0]
            rej_clusters = conn.execute("SELECT COUNT(*) FROM incident_groups WHERE verification_status = 'rejected'").fetchone()[0]
            pending_dups = conn.execute("SELECT COUNT(*) FROM duplicate_suggestions WHERE status = 'Pending'").fetchone()[0]
            approved_dups = conn.execute("SELECT COUNT(*) FROM duplicate_suggestions WHERE status = 'Approved'").fetchone()[0]
            rejected_dups = conn.execute("SELECT COUNT(*) FROM duplicate_suggestions WHERE status = 'Rejected'").fetchone()[0]
            supported = conn.execute("SELECT COUNT(DISTINCT complaint_id) FROM complaint_supports").fetchone()[0]
            total_supports = conn.execute("SELECT COUNT(*) FROM complaint_supports").fetchone()[0]
            recurring = conn.execute("SELECT COUNT(*) FROM complaints WHERE is_recurring = 1").fetchone()[0]
            all_coords = [
                dict(r)
                for r in conn.execute("SELECT id, complaint_code, title, category, status, neighborhood, latitude, longitude, is_recurring FROM complaints").fetchall()
            ]
            geo_hotspots = run_dbscan_clustering(all_coords, eps_meters=DEFAULT_DBSCAN_EPS_METERS, min_samples=DEFAULT_DBSCAN_MIN_SAMPLES)["hotspot_count"] if all_coords else 0

            by_category = [
                {"label": r["category"], "count": r["cnt"], "color": CATEGORY_COLORS.get(r["category"], "#64748b")}
                for r in conn.execute("SELECT category, COUNT(*) AS cnt FROM complaints GROUP BY category ORDER BY cnt DESC").fetchall()
            ]
            by_status = [
                {"label": r["status"], "count": r["cnt"]}
                for r in conn.execute("SELECT status, COUNT(*) AS cnt FROM complaints GROUP BY status ORDER BY cnt DESC").fetchall()
            ]
            by_language = [
                {"label": r["language"], "count": r["cnt"]}
                for r in conn.execute("SELECT language, COUNT(*) AS cnt FROM complaints GROUP BY language ORDER BY cnt DESC").fetchall()
            ]
            by_neighborhood = [
                {"label": r["neighborhood"], "count": r["cnt"]}
                for r in conn.execute("SELECT neighborhood, COUNT(*) AS cnt FROM complaints GROUP BY neighborhood ORDER BY cnt DESC").fetchall()
            ]
            trends = [
                {"date": r["dt"], "count": r["cnt"]}
                for r in conn.execute(
                    "SELECT substr(created_at, 1, 10) AS dt, COUNT(*) AS cnt FROM complaints GROUP BY dt ORDER BY dt ASC"
                ).fetchall()
            ]
            monthly_trends = [
                {"month": r["ym"], "label": _month_label(r["ym"]), "count": r["cnt"]}
                for r in conn.execute(
                    "SELECT substr(created_at, 1, 7) AS ym, COUNT(*) AS cnt FROM complaints GROUP BY ym ORDER BY ym ASC"
                ).fetchall()
            ]
            fb_stats = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       ROUND(AVG(rating), 2) AS avg_rating,
                       SUM(CASE WHEN resolution_confirmed = 1 THEN 1 ELSE 0 END) AS confirmed_count
                FROM feedback
                """
            ).fetchone()
            recent = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT c.id, c.complaint_code, c.title, c.category, c.status, c.language,
                           c.priority_level, c.priority_score, c.priority_reason, c.neighborhood, c.support_count, c.created_at,
                           u.user_code AS reporter_code
                    FROM complaints c
                    JOIN users u ON u.id = c.user_id
                    ORDER BY c.created_at DESC
                    LIMIT 10
                    """
                ).fetchall()
            ]
            urgent_critical = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT c.id, c.complaint_code, c.title, c.category, c.status, c.language,
                           c.priority_level, c.priority_score, c.priority_reason, c.reported_severity,
                           c.ai_severity, c.neighborhood, c.support_count, c.created_at
                    FROM complaints c
                    WHERE c.priority_level = 'Critical'
                      AND c.status NOT IN ('Citizen Confirmed', 'Resolved', 'Admin Resolved', 'Rejected')
                    ORDER BY c.priority_score DESC, c.created_at DESC
                    LIMIT 8
                    """
                ).fetchall()
            ]
            unread_notifs = conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE user_id = ? AND is_read = 0",
                (g.user["id"],),
            ).fetchone()[0]
            unread_critical_notifs = conn.execute(
                "SELECT COUNT(*) FROM notifications WHERE user_id = ? AND is_read = 0 AND notif_type IN ('critical_alert', 'dispute')",
                (g.user["id"],),
            ).fetchone()[0]

        return jsonify({
            "totals": {
                "complaints": total,
                "pending_complaints": pending_comp,
                "pending_strict": pending_strict,
                "in_progress_complaints": in_prog,
                "admin_resolved": admin_res,
                "citizen_confirmed": cit_confirmed,
                "resolved_complaints": total_resolved,
                "disputed_incidents": disputed,
                "reopened_complaints": reopened,
                "reopened_disputed_complaints": reopened_disputed,
                "rejected_complaints": rejected,
                "critical_complaints": critical_cnt,
                "resolution_percentage": resolution_pct,
                "avg_resolution_hours": avg_res_hrs,
                "avg_resolution_days": avg_res_days,
                "resolution_sample_count": res_sample,
                "citizens": citizens,
                "incident_groups": groups,
                "candidate_clusters": cand_clusters,
                "verified_clusters": ver_clusters,
                "rejected_clusters": rej_clusters,
                "geographic_hotspots": geo_hotspots,
                "pending_duplicates": pending_dups,
                "verified_duplicates": approved_dups,
                "rejected_duplicates": rejected_dups,
                "supported_incidents": supported,
                "total_support_joins": total_supports,
                "recurring_issues": recurring,
                "feedback_count": fb_stats["total"] or 0,
                "avg_rating": fb_stats["avg_rating"] or 0.0,
                "confirmed_resolutions": fb_stats["confirmed_count"] or 0,
                "unread_notifications": unread_notifs,
                "unread_critical_notifications": unread_critical_notifs,
            },
            "by_category": by_category,
            "by_status": by_status,
            "by_language": by_language,
            "by_neighborhood": by_neighborhood,
            "trends": trends,
            "monthly_trends": monthly_trends,
            "recent_complaints": recent,
            "urgent_critical": urgent_critical,
        })

    @app.route("/api/admin/analytics")
    @admin_required
    def api_admin_analytics():
        granularity = _clean_text(request.args.get("granularity") or "daily", 20).lower()
        if granularity not in ("daily", "weekly", "monthly", "custom"):
            granularity = "daily"
        start_d, end_d = _parse_date_range()

        clauses = []
        params: list[Any] = []
        if start_d:
            clauses.append("substr(created_at, 1, 10) >= ?")
            params.append(start_d)
        if end_d:
            clauses.append("substr(created_at, 1, 10) <= ?")
            params.append(end_d)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                f"""
                SELECT id, user_id, status, priority_level, category, neighborhood,
                       incident_group_id, created_at, resolved_at, admin_resolved_at
                FROM complaints
                {where_sql}
                ORDER BY created_at ASC
                """,
                params,
            ).fetchall()

            total = len(rows)
            pending = sum(1 for r in rows if r["status"] in ("Submitted", "Under Review", "Verified"))
            in_prog = sum(1 for r in rows if r["status"] in ("Assigned", "In Progress"))
            resolved = sum(1 for r in rows if r["status"] in ("Admin Resolved", "Resolved", "Citizen Confirmed"))
            reopened_disp = sum(1 for r in rows if r["status"] in ("Reopened", "Resolution Disputed"))
            rejected = sum(1 for r in rows if r["status"] == "Rejected")
            critical = sum(1 for r in rows if r["priority_level"] == "Critical")
            unique_cits = len({r["user_id"] for r in rows})
            grouped = sum(1 for r in rows if r["incident_group_id"] is not None)
            res_pct = round((resolved / total) * 100.0, 1) if total > 0 else 0.0
            avg_hrs, res_sample = _compute_avg_resolution_hours(conn, where_sql, params)
            avg_days = round(avg_hrs / 24.0, 1) if avg_hrs > 0 else 0.0

            # Daily buckets
            daily_raw = _bucket_stats_from_rows(rows, lambda r: str(r["created_at"])[:10])
            daily = [{**b, "date": b["key"], "label": _day_label(b["key"]), "type": "date"} for b in daily_raw]

            # Monthly buckets
            monthly_raw = _bucket_stats_from_rows(rows, lambda r: str(r["created_at"])[:7])
            monthly = [{**b, "month": b["key"], "label": _month_label(b["key"]), "type": "month"} for b in monthly_raw]

            # Weekly buckets
            week_meta: dict[str, tuple[str, str]] = {}
            def _wk_key(r: Any) -> str:
                wk, s_d, e_d = _iso_week_bounds(str(r["created_at"]))
                week_meta[wk] = (s_d, e_d)
                return wk
            weekly_raw = _bucket_stats_from_rows(rows, _wk_key)
            weekly = []
            for b in weekly_raw:
                s_d, e_d = week_meta.get(b["key"], (b["key"], b["key"]))
                weekly.append({
                    **b,
                    "week": b["key"],
                    "start_date": s_d,
                    "end_date": e_d,
                    "label": f"{_day_label(s_d)}",
                    "type": "week",
                })

            min_max = conn.execute("SELECT MIN(substr(created_at,1,10)), MAX(substr(created_at,1,10)) FROM complaints").fetchone()

        active_series = monthly if granularity == "monthly" else (weekly if granularity == "weekly" else daily)
        return jsonify({
            "granularity": granularity,
            "start_date": start_d,
            "end_date": end_d,
            "available_range": {"min": min_max[0] or "", "max": min_max[1] or ""},
            "summary": {
                "total_registered": total,
                "resolved": resolved,
                "pending": pending,
                "in_progress": in_prog,
                "reopened_disputed": reopened_disp,
                "rejected": rejected,
                "critical": critical,
                "assigned_to_groups": grouped,
                "unique_citizens": unique_cits,
                "resolution_percentage": res_pct,
                "avg_resolution_hours": avg_hrs,
                "avg_resolution_days": avg_days,
                "resolution_sample_count": res_sample,
            },
            "active_series": active_series,
            "daily": daily,
            "weekly": weekly,
            "monthly": monthly,
        })

    @app.route("/api/admin/analytics/breakdown")
    @admin_required
    def api_admin_analytics_breakdown():
        b_type = _clean_text(request.args.get("type") or "date", 20).lower()
        value = _clean_text(request.args.get("value") or "", 30)
        start_d, end_d = _parse_date_range()

        clauses: list[str] = []
        params: list[Any] = []
        display_label = value

        if b_type == "date" and re.match(r"^\d{4}-\d{2}-\d{2}$", value):
            clauses.append("substr(c.created_at, 1, 10) = ?")
            params.append(value)
            display_label = _day_label(value) + f" ({value})"
        elif b_type == "month" and re.match(r"^\d{4}-\d{2}$", value):
            clauses.append("substr(c.created_at, 1, 7) = ?")
            params.append(value)
            display_label = _month_label(value) + f" ({value})"
        elif b_type == "week" and re.match(r"^\d{4}-\d{2}-\d{2}$", value):
            try:
                s_dt = datetime.strptime(value, "%Y-%m-%d")
                e_dt = s_dt + timedelta(days=6)
                e_val = e_dt.strftime("%Y-%m-%d")
                clauses.append("substr(c.created_at, 1, 10) >= ? AND substr(c.created_at, 1, 10) <= ?")
                params.extend([value, e_val])
                display_label = f"{_day_label(value)} – {_day_label(e_val)}"
            except Exception:
                return jsonify({"error": "Invalid week start date."}), 400
        elif start_d or end_d:
            if start_d:
                clauses.append("substr(c.created_at, 1, 10) >= ?")
                params.append(start_d)
            if end_d:
                clauses.append("substr(c.created_at, 1, 10) <= ?")
                params.append(end_d)
            display_label = f"{start_d or 'Start'} → {end_d or 'Latest'}"
        else:
            return jsonify({"error": "Provide a valid type/value (date YYYY-MM-DD, month YYYY-MM, or week start date)."}), 400

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                f"""
                SELECT c.id, c.complaint_code, c.title, c.category, c.neighborhood, c.status,
                       c.language, c.priority_level, c.priority_score, c.support_count,
                       c.user_id, c.incident_group_id, c.created_at,
                       u.user_code AS reporter_code,
                       ig.group_code
                FROM complaints c
                JOIN users u ON u.id = c.user_id
                LEFT JOIN incident_groups ig ON ig.id = c.incident_group_id
                {where_sql}
                ORDER BY c.priority_score DESC, c.created_at DESC
                """,
                params,
            ).fetchall()

        complaints = [dict(r) for r in rows]
        summary = {
            "label": display_label,
            "type": b_type,
            "value": value,
            "total_registered": len(complaints),
            "citizen_submitted": len(complaints),
            "assigned_to_groups": sum(1 for c in complaints if c["incident_group_id"] is not None),
            "pending": sum(1 for c in complaints if c["status"] in ("Submitted", "Under Review", "Verified")),
            "resolved": sum(1 for c in complaints if c["status"] in ("Admin Resolved", "Resolved", "Citizen Confirmed")),
            "in_progress": sum(1 for c in complaints if c["status"] in ("Assigned", "In Progress")),
            "reopened_disputed": sum(1 for c in complaints if c["status"] in ("Reopened", "Resolution Disputed")),
            "rejected": sum(1 for c in complaints if c["status"] == "Rejected"),
            "critical": sum(1 for c in complaints if c["priority_level"] == "Critical"),
            "unique_citizens": len({c["user_id"] for c in complaints}),
        }
        for c in complaints:
            c.pop("user_id", None)
        return jsonify({"summary": summary, "complaints": complaints})

    @app.route("/api/admin/complaints")
    @admin_required
    def api_admin_complaints():
        category = _clean_text(request.args.get("category"), 80)
        status = _clean_text(request.args.get("status"), 40)
        neighborhood = _clean_text(request.args.get("neighborhood"), 100)
        language = _clean_text(request.args.get("language"), 10)
        priority = _clean_text(request.args.get("priority"), 20)
        search = _clean_text(request.args.get("search"), 120)
        limit = min(200, max(10, _safe_int(request.args.get("limit"), 60)))
        offset = max(0, _safe_int(request.args.get("offset"), 0))

        clauses = []
        params: list[Any] = []
        if category:
            clauses.append("c.category = ?")
            params.append(category)
        if status:
            if status == "Admin Resolved":
                clauses.append("c.status IN ('Admin Resolved', 'Resolved')")
            else:
                clauses.append("c.status = ?")
                params.append(status)
        if neighborhood:
            clauses.append("c.neighborhood = ?")
            params.append(neighborhood)
        if language:
            clauses.append("c.language = ?")
            params.append(language)
        if priority:
            clauses.append("c.priority_level = ?")
            params.append(priority)
        if search:
            like = f"%{search}%"
            clauses.append("(c.complaint_code LIKE ? OR c.title LIKE ? OR c.description LIKE ? OR c.neighborhood LIKE ?)")
            params.extend([like, like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with db_session(DB_PATH) as conn:
            total_matching = conn.execute(
                f"SELECT COUNT(*) FROM complaints c {where_sql}",
                params,
            ).fetchone()[0]
            rows = conn.execute(
                f"""
                SELECT c.id, c.complaint_code, c.title, c.category, c.language, c.status,
                       c.priority_score, c.priority_level, c.neighborhood, c.support_count,
                       c.is_recurring, c.latitude, c.longitude, c.assigned_to, c.created_at,
                       u.full_name AS reporter_name, u.user_code AS reporter_code,
                       ig.group_code,
                       (SELECT COUNT(*) FROM complaint_photos p WHERE p.complaint_id = c.id) AS photo_count
                FROM complaints c
                JOIN users u ON u.id = c.user_id
                LEFT JOIN incident_groups ig ON ig.id = c.incident_group_id
                {where_sql}
                ORDER BY c.priority_score DESC, c.created_at DESC
                LIMIT ? OFFSET ?
                """,
                params + [limit, offset],
            ).fetchall()

        return jsonify({
            "total": total_matching,
            "limit": limit,
            "offset": offset,
            "complaints": [dict(r) for r in rows],
        })

    @app.route("/api/admin/complaints/<int:complaint_id>/status", methods=["POST"])
    @admin_required
    def api_admin_update_status(complaint_id: int):
        is_multipart = request.content_type and "multipart/form-data" in request.content_type.lower()
        data = request.form if is_multipart else (request.get_json(silent=True) or {})
        raw_status = _clean_text(data.get("status"), 40)
        note = _clean_text(data.get("note") or "", 600)
        resolution_notes = _clean_text(data.get("resolution_notes") or "", 600)
        assigned_to = _clean_text(data.get("assigned_to") or "", 120)

        if raw_status not in STATUSES:
            return jsonify({"error": f"Invalid status. Allowed: {', '.join(STATUSES)}"}), 400

        # Two-stage workflow: admin completing work ALWAYS enters 'Admin Resolved' (awaiting confirmation)!
        is_admin_resolve = raw_status in ADMIN_RESOLVED_STATUSES
        new_status = "Admin Resolved" if is_admin_resolve else raw_status

        photo_path = photo_orig = None
        if is_multipart and "after_photo" in request.files and request.files["after_photo"].filename:
            photo_path, photo_orig, err = _save_validated_photo(request.files["after_photo"])
            if err:
                return jsonify({"error": err}), 400
        elif is_multipart and "photo" in request.files and request.files["photo"].filename:
            photo_path, photo_orig, err = _save_validated_photo(request.files["photo"])
            if err:
                return jsonify({"error": err}), 400

        now_iso = utc_now_iso()
        with db_session(DB_PATH) as conn:
            comp = conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
            if not comp:
                return jsonify({"error": "Complaint not found."}), 404

            old_status = comp["status"]
            resolved_at = now_iso if is_admin_resolve else comp["resolved_at"]
            admin_resolved_at = now_iso if is_admin_resolve else comp["admin_resolved_at"]
            resolved_by = g.user["id"] if is_admin_resolve else comp["resolved_by"]
            res_stage = "awaiting_confirmation" if is_admin_resolve else (
                "citizen_confirmed" if new_status == "Citizen Confirmed" else (
                    "disputed" if new_status in ("Resolution Disputed", "Reopened") else comp["resolution_stage"]
                )
            )
            final_res_notes = (resolution_notes or note) if is_admin_resolve else (resolution_notes or comp["resolution_notes"])
            final_assigned = assigned_to if assigned_to else comp["assigned_to"]

            conn.execute(
                """
                UPDATE complaints
                SET status = ?, resolution_notes = ?, resolution_stage = ?, assigned_to = ?,
                    resolved_by = ?, admin_resolved_at = ?, updated_at = ?, resolved_at = ?
                WHERE id = ?
                """,
                (new_status, final_res_notes, res_stage, final_assigned, resolved_by, admin_resolved_at, now_iso, resolved_at, complaint_id),
            )
            if photo_path:
                conn.execute(
                    """
                    INSERT INTO complaint_photos
                    (complaint_id, file_path, original_name, caption, photo_type, uploaded_by, is_synthetic, uploaded_at)
                    VALUES (?, ?, ?, ?, 'after', ?, 0, ?)
                    """,
                    (
                        complaint_id, photo_path, photo_orig or "after.jpg",
                        f"AFTER resolution evidence: {final_res_notes or 'Completed by municipal team'}",
                        g.user["id"], now_iso,
                    ),
                )

            hist_note = note or (
                "Administrator marked work complete — awaiting citizen confirmation."
                if is_admin_resolve else f"Status updated to {new_status} by administrator."
            )
            conn.execute(
                """
                INSERT INTO status_history (complaint_id, old_status, new_status, changed_by, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (complaint_id, old_status, new_status, g.user["id"], hist_note, now_iso),
            )

            # Notify original reporter AND all supporting citizens!
            supporter_rows = conn.execute(
                "SELECT DISTINCT user_id FROM complaint_supports WHERE complaint_id = ?",
                (complaint_id,),
            ).fetchall()
            recipient_ids = {comp["user_id"]} | {r["user_id"] for r in supporter_rows}
            if is_admin_resolve:
                title = "Has this problem actually been solved?"
                msg = f"Administrator marked {comp['complaint_code']} as resolved (awaiting your confirmation). Please confirm YES or report NO."
                if final_res_notes:
                    msg += f" Resolution note: {final_res_notes}"
                notif_type = "verification_request"
            else:
                title = f"Status Update: {new_status}"
                msg = f"{comp['complaint_code']} status updated from {old_status} to {new_status}."
                if note:
                    msg += f" Note: {note}"
                notif_type = "status"

            for rid in recipient_ids:
                _notify_user(conn, rid, complaint_id, title, msg, notif_type)

            updated = dict(conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone())

        return jsonify({
            "ok": True,
            "complaint": updated,
            "notified_users": len(recipient_ids),
            "after_photo_uploaded": bool(photo_path),
        })

    @app.route("/api/admin/complaints/<int:complaint_id>/priority", methods=["POST"])
    @admin_required
    def api_admin_update_priority(complaint_id: int):
        data = request.get_json(silent=True) or {}
        action = _clean_text(data.get("action") or "set", 30).lower()
        target_level = _clean_text(data.get("priority_level") or "", 20).capitalize()
        reason = _clean_text(data.get("reason") or "", 500)

        levels = ["Low", "Medium", "High", "Critical"]
        level_scores = {"Low": 24.0, "Medium": 44.0, "High": 64.0, "Critical": 88.0}

        if len(reason) < 4:
            return jsonify({"error": "Please enter a brief reason (at least 4 characters) for the priority change."}), 400

        now_iso = utc_now_iso()
        with db_session(DB_PATH) as conn:
            comp = conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone()
            if not comp:
                return jsonify({"error": "Complaint not found."}), 404

            old_level = comp["priority_level"] if comp["priority_level"] in levels else "Medium"
            old_score = float(comp["priority_score"] or 44.0)
            old_idx = levels.index(old_level)

            if action == "increase":
                new_idx = min(len(levels) - 1, old_idx + 1)
                new_level = levels[new_idx]
                new_score = max(old_score + 12.0, level_scores[new_level])
                audit_action = "admin_increase"
            elif action == "decrease":
                new_idx = max(0, old_idx - 1)
                new_level = levels[new_idx]
                new_score = min(old_score - 12.0, level_scores[new_level])
                audit_action = "admin_decrease"
            elif action == "confirm_critical":
                new_level = "Critical"
                new_score = max(old_score, 88.0)
                audit_action = "confirm_critical"
            elif action == "set" and target_level in levels:
                new_level = target_level
                new_score = level_scores[new_level]
                audit_action = "manual_change"
            else:
                return jsonify({"error": "Invalid priority action. Use increase, decrease, confirm_critical, or set."}), 400

            new_score = round(min(100.0, max(5.0, new_score)), 1)
            full_reason = f"Admin override ({audit_action.replace('_', ' ')}): {reason}"

            conn.execute(
                """
                UPDATE complaints
                SET priority_level = ?, priority_score = ?, priority_overridden = 1,
                    priority_override_reason = ?, priority_override_by = ?,
                    priority_override_at = ?, priority_reason = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_level, new_score, reason, g.user["id"], now_iso, full_reason, now_iso, complaint_id),
            )
            conn.execute(
                """
                INSERT INTO priority_audit_log
                (complaint_id, old_level, new_level, old_score, new_score, action, reason, changed_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (complaint_id, old_level, new_level, old_score, new_score, audit_action, reason, g.user["id"], now_iso),
            )
            conn.execute(
                """
                INSERT INTO status_history (complaint_id, old_status, new_status, changed_by, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (complaint_id, comp["status"], comp["status"], g.user["id"], f"Priority updated: {old_level} → {new_level}. Reason: {reason}", now_iso),
            )

            if new_level == "Critical":
                _notify_user(
                    conn, comp["user_id"], complaint_id,
                    f"Critical Priority Confirmed: {comp['complaint_code']}",
                    f"Your report has been marked Critical priority for urgent attention. Note: {reason}",
                    "critical_alert",
                )
            updated = dict(conn.execute("SELECT * FROM complaints WHERE id = ?", (complaint_id,)).fetchone())

        return jsonify({
            "ok": True,
            "complaint": updated,
            "old_level": old_level,
            "new_level": new_level,
            "new_score": new_score,
            "action": audit_action,
        })

    # ------------------------------------------------------------------
    # Cluster-Level AI Incident Management (Replaces pairwise queue!)
    # ------------------------------------------------------------------
    @app.route("/api/admin/clusters")
    @admin_required
    def api_admin_clusters():
        status_filter = _clean_text(request.args.get("status") or "all", 30).lower()
        category = _clean_text(request.args.get("category"), 80)
        neighborhood = _clean_text(request.args.get("neighborhood"), 100)
        priority = _clean_text(request.args.get("priority"), 20)
        search = _clean_text(request.args.get("search"), 120)

        clauses = []
        params: list[Any] = []
        if status_filter in ("pending", "verified", "rejected"):
            clauses.append("ig.verification_status = ?")
            params.append(status_filter)
        if category:
            clauses.append("ig.category = ?")
            params.append(category)
        if neighborhood:
            clauses.append("ig.neighborhood = ?")
            params.append(neighborhood)
        if priority:
            clauses.append("ig.priority_level = ?")
            params.append(priority)
        if search:
            like = f"%{search}%"
            clauses.append("(ig.group_code LIKE ? OR ig.title LIKE ? OR ig.neighborhood LIKE ? OR ig.category LIKE ?)")
            params.extend([like, like, like, like])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with db_session(DB_PATH) as conn:
            groups = [
                dict(r)
                for r in conn.execute(
                    f"""
                    SELECT ig.*, ru.full_name AS verified_by_name
                    FROM incident_groups ig
                    LEFT JOIN users ru ON ru.id = ig.verified_by
                    {where_sql}
                    ORDER BY
                        CASE ig.priority_level WHEN 'Critical' THEN 0 WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END,
                        CASE ig.verification_status WHEN 'pending' THEN 0 WHEN 'verified' THEN 1 ELSE 2 END,
                        ig.priority_score DESC, ig.updated_at DESC
                    """,
                    params,
                ).fetchall()
            ]
            for grp in groups:
                # Prefer cluster_members join; fallback to complaints.incident_group_id
                m_rows = conn.execute(
                    """
                    SELECT c.id, c.complaint_code, c.title, c.category,
                           c.language, c.status, c.priority_level, c.neighborhood,
                           c.support_count, c.created_at, cm.similarity_score, cm.membership_status
                    FROM cluster_members cm
                    JOIN complaints c ON c.id = cm.complaint_id
                    WHERE cm.incident_group_id = ?
                    ORDER BY c.created_at ASC
                    """,
                    (grp["id"],),
                ).fetchall()
                if not m_rows:
                    m_rows = conn.execute(
                        """
                        SELECT c.id, c.complaint_code, c.title, c.category,
                               c.language, c.status, c.priority_level, c.neighborhood,
                               c.support_count, c.created_at, 0.72 AS similarity_score, 'candidate' AS membership_status
                        FROM complaints c
                        WHERE c.incident_group_id = ?
                        ORDER BY c.created_at ASC
                        """,
                        (grp["id"],),
                    ).fetchall()
                members = [dict(m) for m in m_rows]
                grp["members"] = members
                grp["member_count"] = len(members)
                grp["total_supporters"] = sum(int(m["support_count"] or 1) for m in members)
        return jsonify({"clusters": groups, "count": len(groups)})

    @app.route("/api/admin/clusters/<int:group_id>")
    @admin_required
    def api_admin_cluster_detail(group_id: int):
        with db_session(DB_PATH) as conn:
            row = conn.execute(
                """
                SELECT ig.*, ru.full_name AS verified_by_name
                FROM incident_groups ig
                LEFT JOIN users ru ON ru.id = ig.verified_by
                WHERE ig.id = ?
                """,
                (group_id,),
            ).fetchone()
            if not row:
                return jsonify({"error": "Incident group not found."}), 404
            grp = dict(row)

            # Collect unique member complaints from cluster_members OR complaints.incident_group_id
            member_rows = conn.execute(
                """
                SELECT DISTINCT c.id, c.complaint_code, c.title, c.description, c.category,
                       c.language, c.status, c.priority_level, c.priority_score,
                       c.neighborhood, c.location_description, c.latitude, c.longitude,
                       c.support_count, c.created_at, c.updated_at, c.user_id,
                       u.user_code AS reporter_code,
                       COALESCE(cm.similarity_score, 0.72) AS similarity_score,
                       COALESCE(cm.membership_status, 'candidate') AS membership_status
                FROM complaints c
                JOIN users u ON u.id = c.user_id
                LEFT JOIN cluster_members cm ON cm.complaint_id = c.id AND cm.incident_group_id = ?
                WHERE cm.incident_group_id = ? OR c.incident_group_id = ?
                ORDER BY c.created_at ASC
                """,
                (group_id, group_id, group_id),
            ).fetchall()
            members = [dict(m) for m in member_rows]
            member_ids = [m["id"] for m in members]
            unique_reporters = len({m["user_id"] for m in members})
            for m in members:
                m.pop("user_id", None)

            photos = []
            status_history = []
            if member_ids:
                ph = ",".join("?" for _ in member_ids)
                photos = [
                    dict(p)
                    for p in conn.execute(
                        f"""
                        SELECT p.*, c.complaint_code, u.full_name AS uploader_name, u.role AS uploader_role
                        FROM complaint_photos p
                        JOIN complaints c ON c.id = p.complaint_id
                        LEFT JOIN users u ON u.id = p.uploaded_by
                        WHERE p.complaint_id IN ({ph})
                        ORDER BY p.uploaded_at DESC
                        """,
                        member_ids,
                    ).fetchall()
                ]
                status_history = [
                    dict(h)
                    for h in conn.execute(
                        f"""
                        SELECT h.*, c.complaint_code, u.full_name AS actor_name, u.role AS actor_role
                        FROM status_history h
                        JOIN complaints c ON c.id = h.complaint_id
                        LEFT JOIN users u ON u.id = h.changed_by
                        WHERE h.complaint_id IN ({ph})
                        ORDER BY h.created_at DESC, h.id DESC
                        LIMIT 40
                        """,
                        member_ids,
                    ).fetchall()
                ]

            audit_log = [
                dict(a)
                for a in conn.execute(
                    """
                    SELECT cal.*, u.full_name AS actor_name
                    FROM cluster_audit_log cal
                    LEFT JOIN users u ON u.id = cal.actor_id
                    WHERE cal.incident_group_id = ?
                    ORDER BY cal.id DESC
                    """,
                    (group_id,),
                ).fetchall()
            ]

            grp["member_count"] = len(members)
            grp["total_supporters"] = sum(int(m["support_count"] or 1) for m in members)
            grp["unique_reporters"] = unique_reporters

        return jsonify({
            "group": grp,
            "members": members,
            "photos": photos,
            "status_history": status_history,
            "audit_log": audit_log,
            "google_maps_url": f"https://www.google.com/maps/search/?api=1&query={grp['latitude']},{grp['longitude']}",
        })

    @app.route("/api/admin/clusters/<int:group_id>/manage", methods=["POST"])
    @admin_required
    def api_admin_cluster_manage(group_id: int):
        data = request.get_json(silent=True) or {}
        new_status = _clean_text(data.get("status") or "", 40)
        new_priority = _clean_text(data.get("priority_level") or "", 20).capitalize()
        note = _clean_text(data.get("note") or "Group metadata updated by administrator.", 400)
        now_iso = utc_now_iso()
        prio_scores = {"Low": 24.0, "Medium": 44.0, "High": 64.0, "Critical": 88.0}

        with db_session(DB_PATH) as conn:
            grp = conn.execute("SELECT * FROM incident_groups WHERE id = ?", (group_id,)).fetchone()
            if not grp:
                return jsonify({"error": "Incident group not found."}), 404
            st_val = new_status if new_status in STATUSES else grp["status"]
            pr_val = new_priority if new_priority in prio_scores else grp["priority_level"]
            pr_score = prio_scores[pr_val] if new_priority in prio_scores else grp["priority_score"]
            conn.execute(
                "UPDATE incident_groups SET status = ?, priority_level = ?, priority_score = ?, updated_at = ? WHERE id = ?",
                (st_val, pr_val, pr_score, now_iso, group_id),
            )
            conn.execute(
                """
                INSERT INTO cluster_audit_log (incident_group_id, action, actor_id, reason, member_codes, created_at)
                VALUES (?, 'updated', ?, ?, '', ?)
                """,
                (group_id, g.user["id"], f"Status: {st_val}, Priority: {pr_val}. {note}", now_iso),
            )
            updated = dict(conn.execute("SELECT * FROM incident_groups WHERE id = ?", (group_id,)).fetchone())
        return jsonify({"ok": True, "group": updated})

    @app.route("/api/admin/clusters/generate", methods=["POST"])
    @admin_required
    def api_admin_clusters_generate():
        data = request.get_json(silent=True) or {}
        threshold = min(0.85, max(0.30, _safe_float(data.get("threshold"), DEFAULT_SIMILARITY_THRESHOLD)))
        geo_radius = min(2000.0, max(150.0, _safe_float(data.get("geo_radius_meters"), DEFAULT_GEO_RADIUS_METERS)))
        with db_session(DB_PATH) as conn:
            result = sync_ai_incident_clusters(
                conn,
                threshold=threshold,
                geo_radius_meters=geo_radius,
                min_cluster_size=2,
                actor_id=g.user["id"],
            )
        return jsonify({"ok": True, **result})

    @app.route("/api/admin/clusters/<int:group_id>/verify", methods=["POST"])
    @admin_required
    def api_admin_cluster_verify(group_id: int):
        data = request.get_json(silent=True) or {}
        note = _clean_text(data.get("note") or "Verified as a single incident cluster by administrator.", 400)
        now_iso = utc_now_iso()

        with db_session(DB_PATH) as conn:
            grp = conn.execute("SELECT * FROM incident_groups WHERE id = ?", (group_id,)).fetchone()
            if not grp:
                return jsonify({"error": "Incident cluster not found."}), 404

            # Collect all member complaints
            m_ids = [
                r["complaint_id"]
                for r in conn.execute("SELECT complaint_id FROM cluster_members WHERE incident_group_id = ?", (group_id,)).fetchall()
            ]
            if not m_ids:
                m_ids = [
                    r["id"]
                    for r in conn.execute("SELECT id FROM complaints WHERE incident_group_id = ?", (group_id,)).fetchall()
                ]
            codes = []
            total_sup = 0
            for cid in m_ids:
                row = conn.execute("SELECT id, complaint_code, user_id, support_count FROM complaints WHERE id = ?", (cid,)).fetchone()
                if not row:
                    continue
                codes.append(row["complaint_code"])
                total_sup += int(row["support_count"] or 1)
                conn.execute(
                    "UPDATE complaints SET incident_group_id = ?, updated_at = ? WHERE id = ?",
                    (group_id, now_iso, cid),
                )
                conn.execute(
                    "UPDATE cluster_members SET membership_status = 'verified' WHERE incident_group_id = ? AND complaint_id = ?",
                    (group_id, cid),
                )
                _notify_user(
                    conn, row["user_id"], cid,
                    f"Incident Grouped: {grp['group_code']}",
                    f"Your complaint {row['complaint_code']} was verified as part of incident cluster {grp['group_code']} ({grp['title']}).",
                    "duplicate",
                )

            conn.execute(
                """
                UPDATE incident_groups
                SET source_type = 'admin_verified', verification_status = 'verified',
                    verified_by = ?, verified_at = ?, support_count = ?, updated_at = ?
                WHERE id = ?
                """,
                (g.user["id"], now_iso, max(1, total_sup), now_iso, group_id),
            )
            conn.execute(
                """
                INSERT INTO cluster_audit_log (incident_group_id, action, actor_id, reason, member_codes, created_at)
                VALUES (?, 'verified', ?, ?, ?, ?)
                """,
                (group_id, g.user["id"], note, ",".join(codes), now_iso),
            )
        return jsonify({"ok": True, "group_id": group_id, "verification_status": "verified", "member_count": len(codes)})

    @app.route("/api/admin/clusters/<int:group_id>/reject", methods=["POST"])
    @admin_required
    def api_admin_cluster_reject(group_id: int):
        data = request.get_json(silent=True) or {}
        reason = _clean_text(data.get("reason") or "", 500)
        if len(reason) < 4:
            return jsonify({"error": "A rejection reason is required before rejecting a candidate cluster."}), 400
        now_iso = utc_now_iso()

        with db_session(DB_PATH) as conn:
            grp = conn.execute("SELECT * FROM incident_groups WHERE id = ?", (group_id,)).fetchone()
            if not grp:
                return jsonify({"error": "Incident cluster not found."}), 404

            m_ids = [
                r["complaint_id"]
                for r in conn.execute("SELECT complaint_id FROM cluster_members WHERE incident_group_id = ?", (group_id,)).fetchall()
            ]
            if not m_ids:
                m_ids = [r["id"] for r in conn.execute("SELECT id FROM complaints WHERE incident_group_id = ?", (group_id,)).fetchall()]
            sig = grp["member_signature"] or ",".join(str(x) for x in sorted(set(m_ids)))
            codes = [
                r["complaint_code"]
                for r in conn.execute(
                    f"SELECT complaint_code FROM complaints WHERE id IN ({','.join('?' for _ in m_ids)})", m_ids
                ).fetchall()
            ] if m_ids else []

            # Mark cluster rejected & store signature so exact grouping is not re-proposed!
            conn.execute(
                """
                UPDATE incident_groups
                SET verification_status = 'rejected', rejection_reason = ?, verified_by = ?,
                    verified_at = ?, member_signature = ?, updated_at = ?
                WHERE id = ?
                """,
                (reason, g.user["id"], now_iso, sig, now_iso, group_id),
            )
            conn.execute(
                "UPDATE cluster_members SET membership_status = 'rejected' WHERE incident_group_id = ?",
                (group_id,),
            )
            # Release members from this rejected candidate group so alternative clusters can form
            if m_ids:
                conn.execute(
                    f"UPDATE complaints SET incident_group_id = NULL, updated_at = ? WHERE incident_group_id = ? AND id IN ({','.join('?' for _ in m_ids)})",
                    [now_iso, group_id] + m_ids,
                )
            conn.execute(
                """
                INSERT INTO cluster_audit_log (incident_group_id, action, actor_id, reason, member_codes, created_at)
                VALUES (?, 'rejected', ?, ?, ?, ?)
                """,
                (group_id, g.user["id"], reason, ",".join(codes), now_iso),
            )
        return jsonify({"ok": True, "group_id": group_id, "verification_status": "rejected", "reason": reason})

    @app.route("/api/admin/evidence")
    @admin_required
    def api_admin_evidence():
        """Before & After side-by-side resolution photo evidence."""
        with db_session(DB_PATH) as conn:
            comp_ids = [
                r[0]
                for r in conn.execute(
                    """
                    SELECT DISTINCT p.complaint_id
                    FROM complaint_photos p
                    ORDER BY p.uploaded_at DESC
                    LIMIT 80
                    """
                ).fetchall()
            ]
            items = []
            for cid in comp_ids:
                c = conn.execute(
                    "SELECT id, complaint_code, title, category, neighborhood, status, resolution_notes, updated_at FROM complaints WHERE id = ?",
                    (cid,),
                ).fetchone()
                if not c:
                    continue
                photos = [
                    dict(p)
                    for p in conn.execute(
                        """
                        SELECT p.*, u.full_name AS uploader_name, u.role AS uploader_role
                        FROM complaint_photos p
                        LEFT JOIN users u ON u.id = p.uploaded_by
                        WHERE p.complaint_id = ?
                        ORDER BY p.uploaded_at DESC
                        """,
                        (cid,),
                    ).fetchall()
                ]
                before = [p for p in photos if (p.get("photo_type") or "before") == "before"]
                after = [p for p in photos if p.get("photo_type") == "after"]
                followup = [p for p in photos if p.get("photo_type") == "citizen_followup"]
                items.append({
                    **dict(c),
                    "before_photos": before,
                    "after_photos": after,
                    "followup_photos": followup,
                    "has_comparison": bool(before and after),
                })
        # Put complaints with real Before+After comparisons first!
        items.sort(key=lambda x: (0 if x["has_comparison"] else (1 if x["after_photos"] else 2), x["id"]))
        return jsonify({
            "items": items,
            "summary": {
                "total_with_photos": len(items),
                "with_after_photo": sum(1 for x in items if x["after_photos"]),
                "with_comparison": sum(1 for x in items if x["has_comparison"]),
            },
        })

    @app.route("/api/admin/import-csv", methods=["POST"])
    @admin_required
    def api_admin_import_csv():
        """Idempotently import a supplied complaints CSV into the existing SQLite DB."""
        if "csv_file" in request.files and request.files["csv_file"].filename:
            f = request.files["csv_file"]
            tmp_path = UPLOADS_DIR / f"import_{uuid.uuid4().hex}.csv"
            f.save(tmp_path)
            try:
                result = import_complaints_csv(tmp_path, DB_PATH)
            finally:
                tmp_path.unlink(missing_ok=True)
            return jsonify({"ok": True, **result})
        return jsonify({"error": "Please upload a CSV file."}), 400

    @app.route("/api/admin/incident-groups")
    @admin_required
    def api_admin_incident_groups():
        with db_session(DB_PATH) as conn:
            groups = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT ig.*,
                           (SELECT COUNT(*) FROM complaints c WHERE c.incident_group_id = ig.id) AS member_count
                    FROM incident_groups ig
                    ORDER BY ig.priority_score DESC, member_count DESC
                    """
                ).fetchall()
            ]
            for grp in groups:
                grp["members"] = [
                    dict(m)
                    for m in conn.execute(
                        """
                        SELECT id, complaint_code, title, language, status, neighborhood, support_count, created_at
                        FROM complaints WHERE incident_group_id = ? ORDER BY created_at ASC
                        """,
                        (grp["id"],),
                    ).fetchall()
                ]
        return jsonify({"groups": groups})

    @app.route("/api/admin/duplicates")
    @admin_required
    def api_admin_duplicates():
        status_filter = _clean_text(request.args.get("status"), 30)
        clauses = []
        params: list[Any] = []
        if status_filter and status_filter != "All":
            clauses.append("ds.status = ?")
            params.append(status_filter)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                f"""
                SELECT ds.*,
                       s.complaint_code AS source_code, s.title AS source_title, s.category AS source_category,
                       s.neighborhood AS source_neighborhood, s.language AS source_language, s.status AS source_status,
                       t.complaint_code AS target_code, t.title AS target_title, t.category AS target_category,
                       t.neighborhood AS target_neighborhood, t.language AS target_language, t.status AS target_status,
                       ig.group_code,
                       ru.full_name AS reviewer_name
                FROM duplicate_suggestions ds
                JOIN complaints s ON s.id = ds.source_complaint_id
                JOIN complaints t ON t.id = ds.target_complaint_id
                LEFT JOIN incident_groups ig ON ig.id = ds.incident_group_id
                LEFT JOIN users ru ON ru.id = ds.reviewed_by
                {where_sql}
                ORDER BY
                    CASE ds.status WHEN 'Pending' THEN 0 ELSE 1 END,
                    ds.combined_score DESC
                LIMIT 120
                """,
                params,
            ).fetchall()
        return jsonify({"suggestions": [dict(r) for r in rows]})

    @app.route("/api/admin/duplicates/<int:dup_id>/review", methods=["POST"])
    @admin_required
    def api_admin_review_duplicate(dup_id: int):
        data = request.get_json(silent=True) or {}
        decision = _clean_text(data.get("decision"), 20).capitalize()
        note = _clean_text(data.get("note") or "", 400)
        if decision not in ("Approve", "Approved", "Reject", "Rejected"):
            return jsonify({"error": "Decision must be 'approve' or 'reject'."}), 400
        new_status = "Approved" if decision.startswith("Approve") else "Rejected"
        now_iso = utc_now_iso()

        with db_session(DB_PATH) as conn:
            ds = conn.execute("SELECT * FROM duplicate_suggestions WHERE id = ?", (dup_id,)).fetchone()
            if not ds:
                return jsonify({"error": "Duplicate suggestion not found."}), 404

            conn.execute(
                """
                UPDATE duplicate_suggestions
                SET status = ?, reviewed_by = ?, reviewed_at = ?, review_note = ?
                WHERE id = ?
                """,
                (new_status, g.user["id"], now_iso, note, dup_id),
            )

            if new_status == "Approved":
                target = conn.execute("SELECT * FROM complaints WHERE id = ?", (ds["target_complaint_id"],)).fetchone()
                source = conn.execute("SELECT * FROM complaints WHERE id = ?", (ds["source_complaint_id"],)).fetchone()
                if target and source:
                    gid = target["incident_group_id"]
                    if not gid:
                        next_g = (conn.execute("SELECT MAX(id) FROM incident_groups").fetchone()[0] or 0) + 1
                        cur = conn.execute(
                            """
                            INSERT INTO incident_groups
                            (group_code, title, summary, category, neighborhood, latitude, longitude,
                             status, priority_score, priority_level, support_count, is_recurring,
                             source_type, is_synthetic, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, 'admin_verified', ?, ?, ?)
                            """,
                            (
                                f"INC-VRF-{next_g:03d}", target["title"], target["description"][:200],
                                target["category"], target["neighborhood"], target["latitude"], target["longitude"],
                                target["status"], target["priority_score"], target["priority_level"],
                                target["is_synthetic"], now_iso, now_iso,
                            ),
                        )
                        gid = cur.lastrowid
                        conn.execute("UPDATE complaints SET incident_group_id = ? WHERE id = ?", (gid, target["id"]))
                    else:
                        conn.execute(
                            "UPDATE incident_groups SET source_type = 'admin_verified', updated_at = ? WHERE id = ?",
                            (now_iso, gid),
                        )
                    conn.execute(
                        "UPDATE complaints SET incident_group_id = ?, updated_at = ? WHERE id = ?",
                        (gid, now_iso, source["id"]),
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO complaint_supports (complaint_id, incident_group_id, user_id, note, created_at)
                        VALUES (?, ?, ?, 'Linked via administrator duplicate verification', ?)
                        """,
                        (target["id"], gid, source["user_id"], now_iso),
                    )
                    new_support = 1 + conn.execute(
                        "SELECT COUNT(*) FROM complaint_supports WHERE complaint_id = ?",
                        (target["id"],),
                    ).fetchone()[0]
                    conn.execute("UPDATE complaints SET support_count = ? WHERE id = ?", (new_support, target["id"]))
                    _notify_user(
                        conn, source["user_id"], source["id"],
                        "Duplicate Incident Confirmed",
                        f"Your report {source['complaint_code']} was verified as part of the same incident as {target['complaint_code']}.",
                        "duplicate",
                    )

        return jsonify({"ok": True, "id": dup_id, "status": new_status})

    @app.route("/api/admin/map")
    @admin_required
    def api_admin_map():
        category = _clean_text(request.args.get("category"), 80)
        status = _clean_text(request.args.get("status"), 40)
        neighborhood = _clean_text(request.args.get("neighborhood"), 100)
        clauses = []
        params: list[Any] = []
        if category:
            clauses.append("category = ?")
            params.append(category)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if neighborhood:
            clauses.append("neighborhood = ?")
            params.append(neighborhood)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                f"""
                SELECT id, complaint_code, title, category, status, neighborhood,
                       latitude, longitude, priority_level, priority_score, support_count,
                       is_recurring, language, incident_group_id, is_synthetic
                FROM complaints
                {where_sql}
                """,
                params,
            ).fetchall()
            group_rows = conn.execute(
                """
                SELECT id, group_code, title, category, neighborhood, latitude, longitude,
                       verification_status, support_count, avg_similarity
                FROM incident_groups
                WHERE verification_status != 'rejected'
                """
            ).fetchall()
            cluster_markers = []
            for g_row in group_rows:
                gd = dict(g_row)
                gd["members"] = [
                    dict(m)
                    for m in conn.execute(
                        "SELECT id, complaint_code, title, status, language FROM complaints WHERE incident_group_id = ?",
                        (gd["id"],),
                    ).fetchall()
                ]
                gd["member_count"] = len(gd["members"])
                if gd["member_count"] > 0:
                    cluster_markers.append(gd)

        markers = []
        nb_counts: Counter[str] = Counter()
        for r in rows:
            d = dict(r)
            d["color"] = CATEGORY_COLORS.get(d["category"], "#64748b")
            markers.append(d)
            nb_counts[d["neighborhood"]] += 1

        return jsonify({
            "center": {"lat": VZM_CENTER_LAT, "lon": VZM_CENTER_LON},
            "count": len(markers),
            "markers": markers,
            "incident_clusters": cluster_markers,
            "neighborhood_counts": [{"neighborhood": k, "count": v} for k, v in nb_counts.most_common()],
            "synthetic_notice": "Map markers use synthetic demonstration coordinates within Vizianagaram, AP.",
        })

    @app.route("/api/admin/clustering")
    @admin_required
    def api_admin_clustering():
        eps_m = min(2000.0, max(100.0, _safe_float(request.args.get("eps_meters"), DEFAULT_DBSCAN_EPS_METERS)))
        min_samples = min(25, max(2, _safe_int(request.args.get("min_samples"), DEFAULT_DBSCAN_MIN_SAMPLES)))
        category = _clean_text(request.args.get("category"), 80)

        with db_session(DB_PATH) as conn:
            if category:
                rows = conn.execute(
                    "SELECT id, complaint_code, title, category, status, neighborhood, latitude, longitude, is_recurring FROM complaints WHERE category = ?",
                    (category,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, complaint_code, title, category, status, neighborhood, latitude, longitude, is_recurring FROM complaints"
                ).fetchall()

        result = run_dbscan_clustering([dict(r) for r in rows], eps_meters=eps_m, min_samples=min_samples)
        result.pop("assignments", None)
        return jsonify(result)

    @app.route("/api/admin/threshold-explorer")
    @admin_required
    def api_admin_threshold_explorer():
        threshold = min(0.90, max(0.25, _safe_float(request.args.get("threshold"), DEFAULT_SIMILARITY_THRESHOLD)))
        geo_radius = min(2500.0, max(100.0, _safe_float(request.args.get("geo_radius_meters"), DEFAULT_GEO_RADIUS_METERS)))
        category = _clean_text(request.args.get("category"), 80)

        with db_session(DB_PATH) as conn:
            if category:
                rows = conn.execute(
                    "SELECT id, complaint_code, title, description, normalized_text, category, language, status, neighborhood, latitude, longitude, support_count FROM complaints WHERE category = ?",
                    (category,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, complaint_code, title, description, normalized_text, category, language, status, neighborhood, latitude, longitude, support_count FROM complaints"
                ).fetchall()

        return jsonify(cluster_by_threshold([dict(r) for r in rows], threshold=threshold, geo_radius_meters=geo_radius))

    @app.route("/api/admin/evaluation")
    @admin_required
    def api_admin_evaluation():
        threshold = min(0.90, max(0.25, _safe_float(request.args.get("threshold"), DEFAULT_SIMILARITY_THRESHOLD)))
        geo_radius = min(2500.0, max(100.0, _safe_float(request.args.get("geo_radius_meters"), DEFAULT_GEO_RADIUS_METERS)))

        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT id, complaint_code, title, description, normalized_text, category, language,
                       neighborhood, latitude, longitude, ground_truth_label
                FROM complaints
                WHERE ground_truth_label IS NOT NULL
                """
            ).fetchall()
        return jsonify(evaluate_duplicate_detection([dict(r) for r in rows], threshold=threshold, geo_radius_meters=geo_radius))

    @app.route("/api/admin/feedback")
    @admin_required
    def api_admin_feedback():
        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT f.*, c.complaint_code, c.title, c.category, c.neighborhood,
                       u.full_name AS citizen_name, u.user_code
                FROM feedback f
                JOIN complaints c ON c.id = f.complaint_id
                JOIN users u ON u.id = f.user_id
                ORDER BY f.created_at DESC
                """
            ).fetchall()
            dist = [
                {"rating": r["rating"], "count": r["cnt"]}
                for r in conn.execute("SELECT rating, COUNT(*) AS cnt FROM feedback GROUP BY rating ORDER BY rating DESC").fetchall()
            ]
            ver_confirmed = conn.execute("SELECT COUNT(*) FROM resolution_verifications WHERE decision = 'confirmed'").fetchone()[0]
            ver_disputed = conn.execute("SELECT COUNT(*) FROM resolution_verifications WHERE decision = 'disputed'").fetchone()[0]
            res_total = conn.execute("SELECT COUNT(*) FROM complaints WHERE status IN ('Admin Resolved', 'Resolved', 'Citizen Confirmed', 'Resolution Disputed')").fetchone()[0]
            awaiting_complaints = conn.execute(
                """
                SELECT COUNT(*) FROM complaints c
                WHERE c.status IN ('Admin Resolved', 'Resolved')
                  AND NOT EXISTS (SELECT 1 FROM resolution_verifications rv WHERE rv.complaint_id = c.id)
                """
            ).fetchone()[0]
            confirmed_complaints = conn.execute(
                "SELECT COUNT(*) FROM complaints WHERE status = 'Citizen Confirmed'"
            ).fetchone()[0]
            disputed_complaints = conn.execute(
                "SELECT COUNT(*) FROM complaints WHERE status = 'Resolution Disputed'"
            ).fetchone()[0]
        items = [dict(r) for r in rows]
        avg = round(sum(x["rating"] for x in items) / len(items), 2) if items else 0.0
        confirmed_pct = round(100.0 * sum(x["resolution_confirmed"] for x in items) / len(items), 1) if items else 0.0
        positive_count = sum(1 for x in items if x["rating"] >= 4)
        negative_count = sum(1 for x in items if x["rating"] <= 3)
        return jsonify({
            "total": len(items),
            "avg_rating": avg,
            "confirmed_percent": confirmed_pct,
            "positive_count": positive_count,
            "negative_count": negative_count,
            "verification_stats": {
                "resolved_incidents": res_total,
                "confirmed": ver_confirmed,
                "disputed": ver_disputed,
                "awaiting": awaiting_complaints,
                "confirmed_incidents": confirmed_complaints,
                "disputed_incidents": disputed_complaints,
            },
            "rating_distribution": dist,
            "items": items,
        })

    @app.route("/api/admin/users")
    @admin_required
    def api_admin_users():
        with db_session(DB_PATH) as conn:
            rows = conn.execute(
                """
                SELECT u.id, u.user_code, u.full_name, u.email, u.phone, u.role, u.neighborhood,
                       u.preferred_language, u.is_synthetic, u.created_at,
                       (SELECT COUNT(*) FROM complaints c WHERE c.user_id = u.id) AS submitted_count,
                       (SELECT COUNT(*) FROM complaint_supports cs WHERE cs.user_id = u.id) AS joined_count
                FROM users u
                ORDER BY CASE u.role WHEN 'admin' THEN 0 ELSE 1 END, u.user_code ASC
                """
            ).fetchall()
        return jsonify({"users": [dict(r) for r in rows]})

    @app.route("/api/admin/export/<kind>")
    @admin_required
    def api_admin_export(kind: str):
        """Download live database datasets cleanly from the Admin dashboard."""
        with db_session(DB_PATH) as conn:
            if kind == "complaints.csv":
                rows = [dict(r) for r in conn.execute("SELECT complaint_code, title, description, category, language, status, priority_score, priority_level, neighborhood, location_description, latitude, longitude, ground_truth_label, is_recurring, support_count, created_at, resolved_at, is_synthetic FROM complaints ORDER BY id").fetchall()]
                buf = io.StringIO()
                if rows:
                    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
                return Response(
                    "\ufeff" + buf.getvalue(),
                    mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=fixora_complaints.csv"},
                )
            if kind == "complaints.json":
                rows = [dict(r) for r in conn.execute("SELECT complaint_code, title, description, category, language, status, priority_score, priority_level, neighborhood, location_description, latitude, longitude, ground_truth_label, is_recurring, support_count, created_at, resolved_at, is_synthetic FROM complaints ORDER BY id").fetchall()]
                return Response(
                    json.dumps(rows, ensure_ascii=False, indent=2),
                    mimetype="application/json; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=fixora_complaints.json"},
                )
            if kind == "users.csv":
                rows = [dict(r) for r in conn.execute("SELECT user_code, full_name, email, phone, role, neighborhood, preferred_language, is_synthetic, created_at FROM users ORDER BY role, user_code").fetchall()]
                buf = io.StringIO()
                if rows:
                    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(rows)
                return Response(
                    "\ufeff" + buf.getvalue(),
                    mimetype="text/csv; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=fixora_demo_users.csv"},
                )
            if kind == "evaluation.json":
                rows = [dict(r) for r in conn.execute("SELECT id, complaint_code, title, description, normalized_text, category, language, neighborhood, latitude, longitude, ground_truth_label FROM complaints WHERE ground_truth_label IS NOT NULL").fetchall()]
                ev = evaluate_duplicate_detection(rows)
                return Response(
                    json.dumps(ev, ensure_ascii=False, indent=2),
                    mimetype="application/json; charset=utf-8",
                    headers={"Content-Disposition": "attachment; filename=fixora_ai_evaluation.json"},
                )
            if kind == "fixora.db":
                return send_file(DB_PATH, as_attachment=True, download_name="fixora.db")
        return jsonify({"error": "Unknown export type."}), 404

    @app.route("/api/admin/demo/reset", methods=["POST"])
    @admin_required
    def api_admin_demo_reset():
        data = request.get_json(silent=True) or {}
        if data.get("confirm") != "RESET":
            return jsonify({"error": "Type 'RESET' to confirm restoring the demonstration database."}), 400
        counts = seed_database(DB_PATH, reset=True)
        return jsonify({"ok": True, "message": "Demonstration database restored cleanly.", "counts": counts})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=DEBUG_MODE)
