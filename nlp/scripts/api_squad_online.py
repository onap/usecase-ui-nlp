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
"""Online service: field extraction (/api/online/predict) and model activation (/api/online/load)."""
import json
import logging
import sys
import threading
from pathlib import Path

from flask import Flask, abort, jsonify, request

import settings
from model_format import ModelFormatError, resolve_model_dir
from qa_model import QAModel

log = logging.getLogger(__name__)


class ModelHolder:

    def __init__(self, model_dir, allowed_roots, num_threads):
        self._roots = [Path(r).resolve() for r in allowed_roots]
        self._num_threads = num_threads
        self._lock = threading.Lock()
        self.current = QAModel(resolve_model_dir(Path(model_dir).resolve()), num_threads)

    def load(self, path):
        path = Path(path).resolve()
        if not any(path.is_relative_to(root) for root in self._roots):
            raise ModelFormatError(f"{path} is outside the model directories")
        with self._lock:
            self.current = QAModel(resolve_model_dir(path), self._num_threads)
        log.info("loaded model %s", self.current.model_dir)


def error(description):
    return jsonify({"Des": description, "Result": "None", "Status": "Error"})


def create_app(model_dir=None, allowed_roots=None, num_threads=None):
    settings.configure_logging()
    app = Flask(__name__)
    holder = ModelHolder(model_dir or settings.DEFAULT_MODEL_DIR,
                         allowed_roots or [settings.UPLOAD_DIR, settings.MODELS_DIR],
                         num_threads or settings.NUM_THREADS)
    app.config["MODEL"] = holder

    @app.route("/api/online/predict", methods=["POST"])
    def predict():
        body = request.get_json(silent=True)
        if not body:
            abort(400)
        try:
            text = body["text"][:settings.MAX_TEXT_CHARS]
            result = holder.current.predict(text, body["questions"])
            return app.response_class(json.dumps(result), mimetype="application/json")
        except KeyError as e:
            return error("KeyError: {}".format(str(e)))
        except Exception as e:
            log.exception("predict failed")
            return error(str(e))

    @app.route("/api/online/load", methods=["POST"])
    def load():
        body = request.get_json(silent=True)
        if not body:
            abort(400)
        try:
            holder.load(body["path"])
            return jsonify({"Des": "Model loaded successfully !", "Status": "OK"})
        except Exception as e:
            log.warning("load of %s failed: %s", body.get("path"), e)
            return jsonify({"Des": "Model loaded failed : {}".format(e), "Status": "Error"})

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(sys.argv[1]), threaded=True)
