"""
CNN-ViT Alzheimer's Disease Detection System - web application.

Run:
  python webapp/app.py            then open http://127.0.0.1:5000

On first run there are no accounts, so the login page offers a one-time
"create administrator" form. The administrator then adds clinician and
researcher accounts from the admin dashboard.
"""

import csv
import io
import json
import os
import secrets
import sys
import uuid
from functools import wraps

from flask import (
    Flask, abort, flash, jsonify, redirect, render_template, request, send_file,
    send_from_directory, session, url_for,
)
from PIL import Image, UnidentifiedImageError
from werkzeug.security import check_password_hash, generate_password_hash

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from config import CLASS_DESCRIPTIONS, CLASS_LABELS, CLASS_NAMES, MODEL_TYPES, RESULTS_DIR  # noqa: E402
from db import close_db, get_db, init_db, now  # noqa: E402
from predictor import Predictor  # noqa: E402

ALLOWED_EXT = {".jpg", ".jpeg", ".png"}
ROLES = ("clinician", "researcher", "admin")


def create_app(predictor=None, instance_dir=None):
    app = Flask(__name__)
    instance_dir = instance_dir or os.path.join(HERE, "instance")
    os.makedirs(instance_dir, exist_ok=True)
    key_file = os.path.join(instance_dir, "secret_key")
    if not os.path.exists(key_file):
        with open(key_file, "w") as fh:
            fh.write(secrets.token_hex(32))
    app.config.update(
        SECRET_KEY=open(key_file).read().strip(),
        DATABASE=os.path.join(instance_dir, "app.db"),
        UPLOAD_DIR=os.path.join(instance_dir, "uploads"),
        MAX_CONTENT_LENGTH=10 * 1024 * 1024,
    )
    os.makedirs(app.config["UPLOAD_DIR"], exist_ok=True)
    init_db(app.config["DATABASE"])
    app.teardown_appcontext(close_db)
    app.predictor = predictor or Predictor()

    # ---------------------------------------------------------------- helpers
    def current_user():
        uid = session.get("user_id")
        if uid is None:
            return None
        return get_db().execute("SELECT * FROM users WHERE id = ? AND active = 1", (uid,)).fetchone()

    def login_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            if current_user() is None:
                return redirect(url_for("login", next=request.path))
            return view(*a, **kw)
        return wrapped

    def admin_required(view):
        @wraps(view)
        def wrapped(*a, **kw):
            user = current_user()
            if user is None:
                return redirect(url_for("login", next=request.path))
            if user["role"] != "admin":
                abort(403)
            return view(*a, **kw)
        return wrapped

    def csrf_token():
        if "csrf" not in session:
            session["csrf"] = secrets.token_hex(16)
        return session["csrf"]

    @app.before_request
    def check_csrf():
        if request.method == "POST":
            sent = request.form.get("csrf") or request.headers.get("X-CSRF-Token")
            if not sent or sent != session.get("csrf"):
                abort(400, "Invalid or missing form token - reload the page and try again.")

    @app.context_processor
    def inject():
        p = app.predictor
        return {
            "user": current_user(),
            "csrf_token": csrf_token,
            "model_ready": p.ready,
            "model_error": p.error,
            "class_labels": CLASS_LABELS,
            "class_names": CLASS_NAMES,
        }

    def user_count():
        return get_db().execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def scan_row_to_dict(row):
        probs = json.loads(row["probabilities"])
        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        return {
            "id": row["id"],
            "patient_id": row["patient_id"],
            "patient_name": row["patient_name"],
            "predicted_class": row["predicted_class"],
            "predicted_label": CLASS_LABELS[row["predicted_class"]],
            "description": CLASS_DESCRIPTIONS[row["predicted_class"]],
            "confidence": row["confidence"],
            "ranked": [
                {"name": n, "label": CLASS_LABELS[n], "probability": p} for n, p in ranked
            ],
            "model_type": row["model_type"],
            "created_at": row["created_at"],
            "image_url": url_for("scan_image", scan_id=row["id"]),
            "report_url": url_for("report", scan_id=row["id"]),
        }

    def snapshot():
        m = app.predictor.metrics()
        if not m:
            return None
        return {
            "accuracy": m["accuracy"],
            "precision": m["precision_macro"],
            "recall": m["recall_macro"],
            "f1": m["f1_macro"],
            "num_test_samples": m["num_test_samples"],
        }

    # ---------------------------------------------------------------- auth
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if user_count() == 0:
            return redirect(url_for("setup"))
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            row = get_db().execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            if row and row["active"] and check_password_hash(row["password_hash"], request.form.get("password", "")):
                session.clear()
                session["user_id"] = row["id"]
                get_db().execute("UPDATE users SET last_login = ? WHERE id = ?", (now(), row["id"]))
                get_db().commit()
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/") else url_for("analyze"))
            flash("Incorrect email or password, or the account is deactivated.")
        return render_template("login.html")

    @app.route("/setup", methods=["GET", "POST"])
    def setup():
        if user_count() > 0:
            return redirect(url_for("login"))
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            pw = request.form.get("password", "")
            if not name or "@" not in email or len(pw) < 8:
                flash("Enter a name, a valid email and a password of at least 8 characters.")
            else:
                db = get_db()
                db.execute(
                    "INSERT INTO users (name, email, role, password_hash, created_at) VALUES (?,?,?,?,?)",
                    (name, email, "admin", generate_password_hash(pw), now()),
                )
                db.commit()
                flash("Administrator account created. Please sign in.")
                return redirect(url_for("login"))
        return render_template("setup.html")

    @app.route("/logout", methods=["POST"])
    def logout():
        session.clear()
        return redirect(url_for("login"))

    # ---------------------------------------------------------------- clinician views
    @app.route("/")
    @login_required
    def analyze():
        return render_template("analyze.html", snapshot=snapshot())

    @app.route("/api/predict", methods=["POST"])
    @login_required
    def api_predict():
        if not app.predictor.ready:
            return jsonify(error=app.predictor.error or "No trained model is deployed."), 503
        f = request.files.get("scan")
        if f is None or not f.filename:
            return jsonify(error="No file uploaded."), 400
        ext = os.path.splitext(f.filename)[1].lower()
        if ext not in ALLOWED_EXT:
            return jsonify(error="Only JPG and PNG images are accepted."), 400
        try:
            img = Image.open(f.stream)
            img.load()
        except (UnidentifiedImageError, OSError):
            return jsonify(error="The file could not be read as an image."), 400

        probs = app.predictor.predict(img)
        top = max(probs, key=probs.get)
        stored = f"{uuid.uuid4().hex}.png"
        img.convert("L").save(os.path.join(app.config["UPLOAD_DIR"], stored))

        db = get_db()
        cur = db.execute(
            """INSERT INTO scans (user_id, patient_id, patient_name, image_file, original_filename,
               predicted_class, confidence, probabilities, model_type, notes, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                current_user()["id"],
                request.form.get("patient_id", "").strip() or None,
                request.form.get("patient_name", "").strip() or None,
                stored, f.filename, top, probs[top], json.dumps(probs),
                app.predictor.model_type, request.form.get("notes", "").strip() or None, now(),
            ),
        )
        db.commit()
        row = db.execute("SELECT * FROM scans WHERE id = ?", (cur.lastrowid,)).fetchone()
        return jsonify(scan=scan_row_to_dict(row), snapshot=snapshot())

    def visible_scan(scan_id):
        row = get_db().execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if row is None:
            abort(404)
        user = current_user()
        if user["role"] != "admin" and row["user_id"] != user["id"]:
            abort(403)
        return row

    @app.route("/scans/<int:scan_id>/image")
    @login_required
    def scan_image(scan_id):
        row = visible_scan(scan_id)
        return send_from_directory(app.config["UPLOAD_DIR"], row["image_file"])

    @app.route("/history")
    @login_required
    def history():
        user = current_user()
        q = request.args.get("q", "").strip()
        sql = """SELECT s.*, u.name AS clinician FROM scans s JOIN users u ON u.id = s.user_id"""
        args, where = [], []
        if user["role"] != "admin":
            where.append("s.user_id = ?")
            args.append(user["id"])
        if q:
            where.append("(s.patient_id LIKE ? OR s.patient_name LIKE ?)")
            args += [f"%{q}%", f"%{q}%"]
        if where:
            sql += " WHERE " + " AND ".join(where)
        rows = get_db().execute(sql + " ORDER BY s.id DESC", args).fetchall()
        return render_template("history.html", rows=rows, q=q)

    @app.route("/report/<int:scan_id>")
    @login_required
    def report(scan_id):
        row = visible_scan(scan_id)
        clinician = get_db().execute("SELECT name FROM users WHERE id = ?", (row["user_id"],)).fetchone()
        return render_template(
            "report.html", scan=scan_row_to_dict(row), clinician=clinician["name"],
            metrics=app.predictor.metrics(row["model_type"]),
            model_name=MODEL_TYPES.get(row["model_type"], row["model_type"]),
        )

    # ---------------------------------------------------------------- admin views
    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        db = get_db()
        stats = {
            "users": db.execute("SELECT COUNT(*) FROM users WHERE active = 1").fetchone()[0],
            "scans": db.execute("SELECT COUNT(*) FROM scans").fetchone()[0],
        }
        figures = [
            (f, t) for f, t in [
                ("figures/confusion_matrix_cnn_vit.png", "Confusion matrix (test set)"),
                ("figures/per_class_metrics_cnn_vit.png", "Per-class precision, recall and F1-score"),
                ("figures/roc_curves_cnn_vit.png", "ROC curves (one-vs-rest)"),
                ("figures/training_curves_cnn_vit.png", "Training curves"),
                ("figures/comparison.png", "Comparison with the existing system"),
            ] if os.path.exists(os.path.join(RESULTS_DIR, f))
        ]
        return render_template(
            "admin_dashboard.html", active="dashboard", metrics=app.predictor.metrics(),
            meta=app.predictor.meta(), model_name=app.predictor.model_name,
            model_file=os.path.relpath(app.predictor.model_file, ROOT),
            model_exists=app.predictor.model_exists(), stats=stats, figures=figures,
        )

    @app.route("/admin/results/<path:filename>")
    @admin_required
    def result_file(filename):
        return send_from_directory(RESULTS_DIR, filename)

    @app.route("/admin/export/metrics.csv")
    @admin_required
    def export_metrics():
        m = app.predictor.metrics()
        if not m:
            abort(404)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["Model", m["model_name"]])
        w.writerow(["Test samples", m["num_test_samples"]])
        w.writerow(["Evaluated at (UTC)", m["evaluated_at"]])
        w.writerow([])
        w.writerow(["Metric", "Value"])
        for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "specificity_macro", "auc_macro"):
            w.writerow([k, f"{m[k]:.4f}"])
        w.writerow([])
        w.writerow(["Class", "Precision", "Recall", "F1", "Specificity", "AUC", "Support"])
        for name, c in m["per_class"].items():
            w.writerow([CLASS_LABELS[name]] + [f"{c[k]:.4f}" for k in ("precision", "recall", "f1", "specificity", "auc")] + [c["support"]])
        w.writerow([])
        w.writerow(["Confusion matrix (rows = true, columns = predicted)"] + [CLASS_LABELS[c] for c in CLASS_NAMES])
        for name, row in zip(CLASS_NAMES, m["confusion_matrix"]):
            w.writerow([CLASS_LABELS[name]] + row)
        return send_file(io.BytesIO(buf.getvalue().encode()), mimetype="text/csv",
                         as_attachment=True, download_name="evaluation_report.csv")

    @app.route("/admin/users", methods=["GET", "POST"])
    @admin_required
    def admin_users():
        db = get_db()
        if request.method == "POST":
            action = request.form.get("action")
            if action == "create":
                name = request.form.get("name", "").strip()
                email = request.form.get("email", "").strip().lower()
                role = request.form.get("role")
                pw = request.form.get("password", "")
                if not name or "@" not in email or role not in ROLES or len(pw) < 8:
                    flash("Enter a name, a valid email, a role and a password of at least 8 characters.")
                elif db.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
                    flash("An account with that email already exists.")
                else:
                    db.execute(
                        "INSERT INTO users (name, email, role, password_hash, created_at) VALUES (?,?,?,?,?)",
                        (name, email, role, generate_password_hash(pw), now()),
                    )
                    db.commit()
                    flash(f"Account created for {name}.")
            elif action in ("deactivate", "activate"):
                uid = int(request.form.get("user_id", 0))
                if uid == current_user()["id"]:
                    flash("You cannot deactivate your own account.")
                else:
                    db.execute("UPDATE users SET active = ? WHERE id = ?", (1 if action == "activate" else 0, uid))
                    db.commit()
            elif action == "reset":
                uid = int(request.form.get("user_id", 0))
                pw = request.form.get("password", "")
                if len(pw) < 8:
                    flash("New password must be at least 8 characters.")
                else:
                    db.execute("UPDATE users SET password_hash = ? WHERE id = ?", (generate_password_hash(pw), uid))
                    db.commit()
                    flash("Password updated.")
            return redirect(url_for("admin_users"))
        users = db.execute(
            """SELECT u.*, (SELECT COUNT(*) FROM scans s WHERE s.user_id = u.id) AS scan_count
               FROM users u ORDER BY u.id"""
        ).fetchall()
        return render_template("admin_users.html", active="users", users=users, roles=ROLES)

    @app.route("/admin/logs")
    @admin_required
    def admin_logs():
        rows = get_db().execute(
            """SELECT s.*, u.name AS clinician FROM scans s JOIN users u ON u.id = s.user_id
               ORDER BY s.id DESC LIMIT 500"""
        ).fetchall()
        return render_template("admin_logs.html", active="logs", rows=rows)

    @app.errorhandler(403)
    def forbidden(_e):
        return render_template("error.html", code=403, message="You do not have access to this page."), 403

    @app.errorhandler(404)
    def not_found(_e):
        return render_template("error.html", code=404, message="Page not found."), 404

    @app.errorhandler(413)
    def too_large(_e):
        return jsonify(error="File is larger than 10 MB."), 413

    @app.template_filter("pct")
    def pct(v, digits=1):
        return "--" if v is None else f"{v * 100:.{digits}f}%"

    return app


if __name__ == "__main__":
    application = create_app()
    print("Model ready:", application.predictor.ready, "|", application.predictor.error or "")
    application.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
