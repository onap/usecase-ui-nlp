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
import io
import zipfile
from urllib.parse import quote

import pytest

import upload


@pytest.fixture
def upload_dir(tmp_path):
    return tmp_path / "upload"


@pytest.fixture
def client(upload_dir):
    return upload.create_app(upload_dir).test_client()


def zip_bytes(**files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    return buf.getvalue()


def post_file(client, name, content):
    return client.post("/uploader", data={"file": (io.BytesIO(content), name)}, content_type="multipart/form-data")


def test_upload_saves_file(client, upload_dir):
    assert post_file(client, "model.zip", b"abc").data == b"ok"
    assert (upload_dir / "model.zip").read_bytes() == b"abc"


def test_upload_rejects_path_in_name(client, upload_dir):
    assert post_file(client, "../../x.zip", b"abc").status_code == 400
    assert not any(upload_dir.iterdir())
    assert not (upload_dir.parent.parent / "x.zip").exists()


@pytest.mark.parametrize("name", ["模型.zip", "model(1).zip", ".hidden.zip", "意图模型v1.zip"])
def test_upload_keeps_name_for_unzip_load_and_delete(client, upload_dir, name):
    stem = name[:-len(".zip")]
    assert post_file(client, name, zip_bytes(**{"model.onnx": "x"})).data == b"ok"
    assert (upload_dir / name).is_file()
    assert client.get(f"/unzipFile/{quote(name)}").data.decode() == str(upload_dir / stem)
    assert (upload_dir / stem / "model.onnx").is_file()
    assert client.get(f"/deleteFile/{quote(name)}").data == b"ok"
    assert not (upload_dir / name).exists() and not (upload_dir / stem).exists()


def test_upload_without_file_is_400(client):
    assert client.post("/uploader", data={}, content_type="multipart/form-data").status_code == 400


def test_unzip_returns_dir_and_extracts(client, upload_dir):
    post_file(client, "m.zip", zip_bytes(**{"model.onnx": "x", "tokenizer.json": "{}"}))
    response = client.get("/unzipFile/m.zip")
    assert response.data.decode().endswith("m")
    assert (upload_dir / "m" / "model.onnx").read_text() == "x"


def test_unzip_replaces_previous_extraction(client, upload_dir):
    post_file(client, "m.zip", zip_bytes(**{"old/model.onnx": "1"}))
    client.get("/unzipFile/m.zip")
    post_file(client, "m.zip", zip_bytes(**{"new/model.onnx": "2"}))
    assert client.get("/unzipFile/m.zip").status_code == 200
    assert [p.name for p in (upload_dir / "m").iterdir()] == ["new"]


def test_unzip_keeps_entries_inside(client, upload_dir):
    post_file(client, "evil.zip", zip_bytes(**{"../../escaped.txt": "x"}))
    client.get("/unzipFile/evil.zip")
    assert not (upload_dir.parent / "escaped.txt").exists()
    assert not (upload_dir.parent.parent / "escaped.txt").exists()


def test_unzip_missing_file(client):
    assert client.get("/unzipFile/none.zip").data == b"error: no such file"


def test_delete_removes_zip_and_dir(client, upload_dir):
    post_file(client, "m.zip", zip_bytes(**{"a.txt": "1"}))
    client.get("/unzipFile/m.zip")
    assert client.get("/deleteFile/m.zip").data == b"ok"
    assert not (upload_dir / "m.zip").exists() and not (upload_dir / "m").exists()


def test_delete_missing(client):
    assert client.get("/deleteFile/none.zip").data == b"error: no such file"


def test_delete_rejects_traversal(client, upload_dir):
    secret = upload_dir.parent / "secret.zip"
    secret.write_bytes(b"keep")
    assert client.get("/deleteFile/..%2Fsecret.zip").data == b"error: no such file"
    assert secret.read_bytes() == b"keep"
