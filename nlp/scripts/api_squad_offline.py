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
"""Offline service: background fine-tuning (/api/offline/train) and its status (/api/offline/status)."""
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from flask import Flask, abort, jsonify, request

import settings
from training import fine_tune, load_training_file

log = logging.getLogger(__name__)


def create_app(base_model=None, workers=4, train=None):
    settings.configure_logging()
    app = Flask(__name__)
    base_model = base_model or settings.BASE_MODEL
    pool = ThreadPoolExecutor(max_workers=workers)
    lock = threading.Lock()
    tasks = {}
    active = set()

    def default_train(train_file, questions, output_dir, export_dir, batch_size, learning_rate, epochs):
        examples = load_training_file(train_file, questions)
        log.info("training on %d examples from %s", len(examples), train_file)
        fine_tune(examples, base_model, output_dir, export_dir, epochs=float(epochs), batch_size=int(batch_size),
                  learning_rate=float(learning_rate), num_threads=settings.NUM_THREADS)
        return "success"

    train = train or default_train

    @app.route("/api/offline/train", methods=["POST"])
    def submit():
        body = request.get_json(silent=True)
        if not body or "task_id" not in body:
            abort(400)
        try:
            kwargs = {"train_file": body["FLAGS_train_file"], "questions": body["questions"],
                      "output_dir": body["FLAGS_output_dir"], "export_dir": body["FLAGS_export_dir"],
                      "batch_size": body.get("FLAGS_train_batch_size", 16),
                      "learning_rate": body.get("FLAGS_learning_rate", 5e-5),
                      "epochs": body.get("FLAGS_num_train_epochs", 3.0)}
        except KeyError as e:
            return jsonify({"Des": "KeyError: {}".format(str(e)), "Result": "None", "Status": "Error"})
        with lock:
            active.difference_update({f for f in active if f.done()})
            if len(active) >= workers:
                return jsonify({"Des": "Task list is full. Can not submit new task! ",
                                "Result": "Failed to submit the training task ", "Status": "ERROR"})
            task = pool.submit(train, **kwargs)
            active.add(task)
            tasks[body["task_id"]] = task
        return jsonify({"message": "Task submitted successfully", "status": "0"})

    @app.route("/api/offline/status", methods=["POST"])
    def status():
        with lock:
            task = tasks.get((request.get_json(silent=True, force=True) or {}).get("task_id"))
        if task is None:
            return jsonify({"Des": "The task was not found", "Status": "ERROR"})
        if not task.done():
            return jsonify({"Des": "RUNNING", "Status": "OK"})
        try:
            if task.result() == "success":
                return jsonify({"Des": "DONE", "Status": "OK"})
            return jsonify({"Des": "Program execution error. Please check the execution log ", "Status": "ERROR"})
        except Exception as e:
            log.error("training task failed: %s", e)
            return jsonify({"Des": str(e), "Status": "ERROR"})

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(sys.argv[1]), threaded=True)
