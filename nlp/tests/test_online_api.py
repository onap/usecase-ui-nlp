#
# Copyright (C) 2026 Deutsche Telekom AG and others. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import pytest

import api_squad_online

TEXT = "I need create a Cloud Leased Line, I need a line from Access two to Cloud one, 20Gbps"
QUESTIONS = ["bandwidth", "access point", "cloud point"]


@pytest.fixture
def roots(tiny_model_dir, tmp_path):
    upload, models = tmp_path / "upload", tmp_path / "models"
    shutil.copytree(tiny_model_dir, models / "default")
    shutil.copytree(tiny_model_dir, upload / "uploaded")
    return upload, models


@pytest.fixture
def app(roots):
    upload, models = roots
    return api_squad_online.create_app(models / "default", [upload, models])


@pytest.fixture
def client(app):
    return app.test_client()


def predict(client, body):
    return client.post("/api/online/predict", json=body)


def test_predict_contract(client):
    response = predict(client, {"title": "predict", "text": TEXT, "questions": QUESTIONS})
    assert response.status_code == 200
    body = json.loads(response.data)
    assert list(body) == QUESTIONS
    assert all(isinstance(v, str) for v in body.values())


def test_predict_title_optional_and_text_truncated_to_800(client, app, monkeypatch):
    seen = {}

    def fake(text, questions):
        seen["text"] = text
        return {q: "" for q in questions}

    monkeypatch.setattr(app.config["MODEL"].current, "predict", fake)
    assert predict(client, {"text": "x" * 1000, "questions": ["Latency"]}).status_code == 200
    assert len(seen["text"]) == 800


def test_predict_non_json_is_400(client):
    assert client.post("/api/online/predict", data="text", content_type="text/plain").status_code == 400


def test_predict_missing_text_reports_keyerror(client):
    assert predict(client, {"questions": QUESTIONS}).get_json() == {
        "Des": "KeyError: 'text'", "Result": "None", "Status": "Error"}


def load(client, path):
    return client.post("/api/online/load", json={"path": str(path)}).get_json()


def test_load_switches_model(client, app, roots):
    upload, _ = roots
    assert load(client, upload / "uploaded") == {"Des": "Model loaded successfully !", "Status": "OK"}
    assert app.config["MODEL"].current.model_dir == (upload / "uploaded").resolve()


def test_load_rejects_savedmodel_and_keeps_serving(client, roots):
    upload, models = roots
    saved = upload / "tf-model" / "1"
    (saved / "variables").mkdir(parents=True)
    (saved / "saved_model.pb").write_bytes(b"\0")
    assert load(client, upload / "tf-model")["Status"] == "Error"
    response = predict(client, {"text": TEXT, "questions": QUESTIONS})
    assert response.status_code == 200 and list(response.get_json()) == QUESTIONS


def test_load_rejects_path_outside_roots(client, roots, tiny_model_dir):
    upload, _ = roots
    outside = upload.parent / "elsewhere"
    shutil.copytree(tiny_model_dir, outside)
    result = load(client, upload / ".." / "elsewhere")
    assert result["Status"] == "Error"


def test_load_without_path_is_error(client):
    assert client.post("/api/online/load", json={"model": "x"}).get_json()["Status"] == "Error"
    assert client.post("/api/online/load", json={}).status_code == 400


def test_concurrent_predict_during_load(client, app, roots):
    upload, _ = roots
    codes = []

    def worker():
        for _ in range(3):
            codes.append(predict(client, {"text": TEXT, "questions": QUESTIONS}).status_code)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    assert load(client, upload / "uploaded")["Status"] == "OK"
    for t in threads:
        t.join()
    assert codes == [200] * 12
    assert app.config["MODEL"].current.model_dir == (upload / "uploaded").resolve()


def test_online_does_not_import_torch(tiny_model_dir):
    scripts = Path(api_squad_online.__file__).parent
    code = ("import sys, api_squad_online; "
            f"api_squad_online.create_app({str(tiny_model_dir)!r}, [{str(tiny_model_dir)!r}]); "
            "print('torch' in sys.modules, 'transformers' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], cwd=scripts, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False False"
