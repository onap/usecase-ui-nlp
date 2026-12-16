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
import threading
import time

import pytest

import api_squad_offline

REQUIRED = {"FLAGS_train_file": "/data/t.xlsx", "FLAGS_output_dir": "/data/out", "FLAGS_export_dir": "/data/export",
            "questions": ["Latency"]}


class FakeTrain:

    def __init__(self, result="success"):
        self.calls = []
        self.release = threading.Event()
        self.result = result

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        self.release.wait(5)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def make_client(train):
    return api_squad_offline.create_app(base_model="base", train=train).test_client()


def train(client, task_id, **extra):
    return client.post("/api/offline/train", json={"task_id": task_id, **REQUIRED, **extra}).get_json()


def status(client, task_id):
    return client.post("/api/offline/status", json={"task_id": task_id}).get_json()


def wait_done(client, task_id):
    for _ in range(100):
        body = status(client, task_id)
        if body["Des"] != "RUNNING":
            return body
        time.sleep(0.05)
    pytest.fail("task did not finish")


def test_train_submits_and_status_reaches_done():
    fake = FakeTrain()
    client = make_client(fake)
    assert train(client, "t1") == {"message": "Task submitted successfully", "status": "0"}
    assert status(client, "t1") == {"Des": "RUNNING", "Status": "OK"}
    fake.release.set()
    assert wait_done(client, "t1") == {"Des": "DONE", "Status": "OK"}
    assert fake.calls == [{"train_file": "/data/t.xlsx", "questions": ["Latency"], "output_dir": "/data/out",
                           "export_dir": "/data/export", "batch_size": 16, "learning_rate": 5e-5, "epochs": 3.0}]


def test_train_overrides_hyperparameters():
    fake = FakeTrain()
    fake.release.set()
    client = make_client(fake)
    train(client, "t1", FLAGS_train_batch_size=8, FLAGS_learning_rate=1e-4, FLAGS_num_train_epochs=1.5,
          FLAGS_max_answer_length=30, FLAGS_version_2_with_negative=True)
    wait_done(client, "t1")
    assert (fake.calls[0]["batch_size"], fake.calls[0]["learning_rate"], fake.calls[0]["epochs"]) == (8, 1e-4, 1.5)


def test_train_without_task_id_is_400():
    client = make_client(FakeTrain())
    assert client.post("/api/offline/train", json=REQUIRED).status_code == 400


def test_train_missing_required_key_reports_keyerror():
    client = make_client(FakeTrain())
    body = {"task_id": "t1", **REQUIRED}
    del body["FLAGS_export_dir"]
    assert client.post("/api/offline/train", json=body).get_json() == {
        "Des": "KeyError: 'FLAGS_export_dir'", "Result": "None", "Status": "Error"}


def test_queue_full():
    fake = FakeTrain()
    client = make_client(fake)
    for i in range(4):
        assert train(client, f"t{i}")["status"] == "0"
    assert train(client, "t4") == {"Des": "Task list is full. Can not submit new task! ",
                                   "Result": "Failed to submit the training task ", "Status": "ERROR"}
    fake.release.set()
    for i in range(4):
        wait_done(client, f"t{i}")
    assert train(client, "t5")["status"] == "0"


def test_status_unknown_task():
    assert status(make_client(FakeTrain()), "nope") == {"Des": "The task was not found", "Status": "ERROR"}


def test_status_task_raising():
    fake = FakeTrain(RuntimeError("boom"))
    fake.release.set()
    client = make_client(fake)
    train(client, "t1")
    assert wait_done(client, "t1") == {"Des": "boom", "Status": "ERROR"}


def test_status_task_not_successful():
    fake = FakeTrain("failed")
    fake.release.set()
    client = make_client(fake)
    train(client, "t1")
    assert wait_done(client, "t1") == {"Des": "Program execution error. Please check the execution log ",
                                       "Status": "ERROR"}


def test_default_train_runs_fine_tune(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(api_squad_offline, "load_training_file", lambda path, questions: ["example"])

    def fake_fine_tune(examples, base_model, output_dir, export_dir, **kwargs):
        seen.update(examples=examples, base_model=base_model, export_dir=export_dir, **kwargs)

    monkeypatch.setattr(api_squad_offline, "fine_tune", fake_fine_tune)
    client = make_client(None)
    train(client, "t1")
    assert wait_done(client, "t1") == {"Des": "DONE", "Status": "OK"}
    assert seen["examples"] == ["example"] and seen["base_model"] == "base" and seen["epochs"] == 3.0


def test_concurrent_submits_respect_the_limit():
    fake = FakeTrain()
    client = make_client(fake)
    results = []
    threads = [threading.Thread(target=lambda i=i: results.append(train(client, f"c{i}"))) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sum(r.get("status") == "0" for r in results) == 4
    fake.release.set()


def test_resubmitting_a_running_task_id_does_not_exceed_the_limit():
    fake = FakeTrain()
    client = make_client(fake)
    for i in range(4):
        train(client, "same")
    assert train(client, "other")["Status"] == "ERROR"
    fake.release.set()


def test_finished_task_status_survives_later_submits():
    fake = FakeTrain()
    fake.release.set()
    client = make_client(fake)
    train(client, "first")
    wait_done(client, "first")
    for i in range(4):
        train(client, f"t{i}")
    assert status(client, "first") == {"Des": "DONE", "Status": "OK"}
