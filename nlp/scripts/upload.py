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
"""Upload service: model zip upload, extraction and removal."""
import shutil
import sys
import zipfile
from pathlib import Path

from flask import Flask, abort, request

import settings


def create_app(upload_dir=None):
    settings.configure_logging()
    app = Flask(__name__)
    upload_dir = Path(upload_dir or settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)

    def local(file_name):
        """The file in upload_dir named exactly ``file_name``, or None for names that would leave it.

        Names are kept as sent, not sanitised, because usecase-ui/server addresses the
        extracted model later by the same name.
        """
        name = Path(file_name or "").name
        if name != file_name or name in ("", ".", "..") or "\\" in name or "\0" in name:
            return None
        return upload_dir / name

    def extracted(archive):
        return archive.with_suffix("") if archive.suffix == ".zip" else Path(f"{archive}.d")

    @app.route("/uploader", methods=["POST"])
    def uploader():
        f = request.files.get("file")
        target = f and local(f.filename)
        if target is None:
            abort(400)
        f.save(target)
        return "ok"

    @app.route("/unzipFile/<path:fileName>", methods=["GET"])
    def unzip_file(fileName):
        archive = local(fileName)
        if archive is None or not archive.is_file():
            return "error: no such file"
        target = extracted(archive)
        shutil.rmtree(target, ignore_errors=True)
        target.mkdir()
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(target)
        return str(target)

    @app.route("/deleteFile/<path:fileName>", methods=["GET"])
    def delete_file(fileName):
        archive = local(fileName)
        if archive is None or not archive.is_file():
            return "error: no such file"
        archive.unlink()
        shutil.rmtree(extracted(archive), ignore_errors=True)
        return "ok"

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(sys.argv[1]) if len(sys.argv) > 1 else 33013)
