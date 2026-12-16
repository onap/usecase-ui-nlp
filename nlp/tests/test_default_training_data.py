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

import build_default_model
from default_training_data import generate
from training import load_training_file

# Exactly what usecase-ui/server (IntentConstant) and intent-analysis (CLLDeliveryActuationModule) send.
CALLER_QUESTIONS = {
    "Communication Service Name", "Max Number of UEs", "Data Rate Downlink", "Latency", "Data Rate Uplink",
    "Resource Sharing Level", "Mobility", "Area",
    "bandwidth", "access point", "cloud point",
    "expectationName", "Name", "Value",
}


def qas(data):
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                yield paragraph["context"], qa


def test_generate_is_deterministic():
    assert generate(50, seed=3) == generate(50, seed=3)
    assert generate(50, seed=3) != generate(50, seed=4)


def test_generated_answers_are_exact_spans():
    for context, qa in qas(generate(200)):
        for answer in qa["answers"]:
            assert context[answer["answer_start"]:answer["answer_start"] + len(answer["text"])] == answer["text"]
        assert qa["is_impossible"] == (not qa["answers"])


def test_generated_covers_all_field_sets():
    data = generate(200)
    assert {qa["question"] for _, qa in qas(data)} == CALLER_QUESTIONS
    assert any(qa["is_impossible"] for _, qa in qas(data))


def test_generated_file_loads_as_training_data(tmp_path):
    path = tmp_path / "train.json"
    path.write_text(json.dumps(generate(20)))
    assert len(load_training_file(path, [])) == sum(1 for _ in qas(generate(20)))


def test_build_default_model_keeps_base_model_and_fine_tunes_from_it(monkeypatch, tmp_path):
    seen = {}

    def fake_fetch(model_id, target, revision):
        seen["fetched"] = (model_id, target, revision)

    def fake_fine_tune(examples, base_model, output_dir, export_dir, **kwargs):
        seen.update(n=len(examples), base_model=base_model, export_dir=export_dir, **kwargs)

    monkeypatch.setattr(build_default_model, "fetch_base_model", fake_fetch)
    monkeypatch.setattr(build_default_model, "fine_tune", fake_fine_tune)
    build_default_model.main(base_dir=tmp_path / "base", export_dir=tmp_path / "default", paragraphs=10)
    assert seen["fetched"] == ("deepset/minilm-uncased-squad2", tmp_path / "base",
                               "934656cdda79824eabf503ed56e15c01ddbdbe3f")
    assert seen["base_model"] == str(tmp_path / "base")
    assert seen["n"] > 10 and seen["export_dir"] == tmp_path / "default" and seen["epochs"] == 2


def test_fetch_base_model_saves_a_loadable_copy(tiny_base_dir, tmp_path):
    from transformers import AutoModelForQuestionAnswering

    build_default_model.fetch_base_model(str(tiny_base_dir), tmp_path / "base")
    assert AutoModelForQuestionAnswering.from_pretrained(tmp_path / "base").config.hidden_size == 32


def test_training_defaults_to_the_bundled_base_model():
    import settings

    assert settings.BASE_MODEL == str(settings.MODELS_DIR / "base")
