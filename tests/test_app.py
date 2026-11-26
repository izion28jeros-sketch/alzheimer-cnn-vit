"""
Automated tests for the web application and the metric code.

These tests do NOT need TensorFlow or the dataset: they replace the model
with a stand-in predictor so the web flows (setup, login, upload, history,
reports, admin pages, access control) can be checked on any machine.
The stand-in is used only here - the real app always loads the trained model.

Run:  python -m pytest -q tests
"""

import io
import os
import re
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "webapp"))

from config import CLASS_NAMES  # noqa: E402
from metrics_utils import compute_metrics  # noqa: E402


class StandInPredictor:
    model_type = "cnn_vit"
    model_name = "Proposed CNN-ViT (pretrained ResNet50V2 backbone)"
    ready = True
    error = None
    model_file = os.path.join(ROOT, "models", "cnn_vit_alzheimer.keras")

    def model_exists(self):
        return True

    def predict(self, _img):
        return {"NonDemented": 0.1, "VeryMildDemented": 0.7, "MildDemented": 0.15, "ModerateDemented": 0.05}

    def metrics(self, _model_type=None):
        y = np.array([0, 0, 1, 1, 2, 3])
        p = np.eye(4)[[0, 0, 1, 2, 2, 3]] * 0.9 + 0.025
        m = compute_metrics(y, p, CLASS_NAMES)
        m.update(model_name=self.model_name, evaluated_at="test")
        return m

    def meta(self):
        return None


@pytest.fixture()
def client(tmp_path):
    from app import create_app
    app = create_app(predictor=StandInPredictor(), instance_dir=str(tmp_path))
    app.config["TESTING"] = True
    return app.test_client()


def token(resp):
    return re.search(rb'name="csrf" value="([0-9a-f]+)"', resp.data).group(1).decode()


def png_bytes():
    buf = io.BytesIO()
    Image.fromarray((np.random.rand(176, 208) * 255).astype("uint8")).save(buf, "PNG")
    buf.seek(0)
    return buf


def setup_admin(client):
    r = client.get("/setup")
    client.post("/setup", data={"csrf": token(r), "name": "Admin", "email": "admin@test.org", "password": "password123"})
    r = client.get("/login")
    return client.post("/login", data={"csrf": token(r), "email": "admin@test.org", "password": "password123"},
                       follow_redirects=True)


def test_first_run_redirects_to_setup(client):
    assert client.get("/", follow_redirects=True).request.path == "/setup"


def test_full_flow(client):
    r = setup_admin(client)
    assert b"Model loaded and ready" in r.data
    tok = token(r)
    r = client.post("/api/predict", data={"scan": (png_bytes(), "scan.png"), "patient_id": "P-001"},
                    headers={"X-CSRF-Token": tok}, content_type="multipart/form-data")
    assert r.status_code == 200, r.data
    scan = r.get_json()["scan"]
    assert scan["predicted_class"] == "VeryMildDemented"
    assert scan["ranked"][0]["label"] == "Very Mild Demented"
    assert b"P-001" in client.get("/history").data
    assert b"Very Mild Demented" in client.get(scan["report_url"]).data
    assert client.get(scan["image_url"]).status_code == 200
    assert b"Per-class evaluation metrics" in client.get("/admin").data
    assert client.get("/admin/export/metrics.csv").status_code == 200


def test_rejects_bad_upload_and_missing_token(client):
    r = setup_admin(client)
    tok = token(r)
    bad = client.post("/api/predict", data={"scan": (io.BytesIO(b"hello"), "x.txt")},
                      headers={"X-CSRF-Token": tok}, content_type="multipart/form-data")
    assert bad.status_code == 400
    assert client.post("/api/predict", data={}).status_code == 400  # no CSRF token


def test_clinician_cannot_open_admin_or_others_reports(client):
    r = setup_admin(client)
    tok = token(r)
    client.post("/api/predict", data={"scan": (png_bytes(), "a.png")}, headers={"X-CSRF-Token": tok},
                content_type="multipart/form-data")
    r = client.get("/admin/users")
    client.post("/admin/users", data={"csrf": token(r), "action": "create", "name": "Dr Test",
                                      "email": "dr@test.org", "role": "clinician", "password": "password123"})
    client.post("/logout", data={"csrf": tok})
    r = client.get("/login")
    client.post("/login", data={"csrf": token(r), "email": "dr@test.org", "password": "password123"})
    assert client.get("/admin").status_code == 403
    assert client.get("/report/1").status_code == 403


def test_metrics_are_correct():
    y = np.array([0, 0, 1, 1])
    p = np.array([[.9, .1, 0, 0], [.2, .8, 0, 0], [.1, .9, 0, 0], [.1, .9, 0, 0]])
    m = compute_metrics(y, p, CLASS_NAMES)
    assert m["accuracy"] == 0.75
    assert m["confusion_matrix"][0] == [1, 1, 0, 0]
    assert m["per_class"][CLASS_NAMES[0]]["recall"] == 0.5
    assert m["per_class"][CLASS_NAMES[1]]["specificity"] == 0.5
