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

import pytest
from openpyxl import Workbook

from model_format import resolve_model_dir
from qa_model import QAModel
from training import Example, encode_examples, fine_tune, load_training_file


def xlsx(path, header, *rows):
    wb = Workbook()
    ws = wb.active
    ws.append(header)
    for row in rows:
        ws.append(row)
    wb.save(path)
    return path


def test_xlsx_rows_become_examples(tmp_path):
    text = "latency 10ms in Haidian"
    path = xlsx(tmp_path / "t.xlsx", ["text", "Latency", "Area"], [text, "10ms", None])
    assert load_training_file(path, ["Latency", "Area"]) == [
        Example("Latency", text, "10ms", 8),
        Example("Area", text, None, None),
    ]


def test_xlsx_numeric_cell_is_text(tmp_path):
    path = xlsx(tmp_path / "t.xlsx", ["text", "Max Number of UEs"], ["500 users", 500])
    assert load_training_file(path, ["Max Number of UEs"]) == [Example("Max Number of UEs", "500 users", "500", 0)]


def test_xlsx_answer_not_in_text_is_skipped(tmp_path):
    path = xlsx(tmp_path / "t.xlsx", ["text", "Latency", "Area"], ["latency 10ms", "20ms", None])
    assert load_training_file(path, ["Latency", "Area"]) == [Example("Area", "latency 10ms", None, None)]


def test_squad_json_loaded_and_filtered_by_questions(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"data": [{"paragraphs": [{"context": "from Access one to Cloud two", "qas": [
        {"question": "access point", "answers": [{"text": "Access one", "answer_start": 5}], "is_impossible": False},
        {"question": "bandwidth", "answers": [], "is_impossible": True},
    ]}]}]}))
    assert load_training_file(path, ["access point"]) == [
        Example("access point", "from Access one to Cloud two", "Access one", 5)]
    assert [e.answer for e in load_training_file(path, [])] == ["Access one", None]


def test_unsupported_extension_raises(tmp_path):
    (tmp_path / "t.xls").write_bytes(b"\0")
    with pytest.raises(ValueError, match="xlsx"):
        load_training_file(tmp_path / "t.xls", ["Latency"])


def test_fine_tune_exports_loadable_model(tiny_base_dir, tmp_path):
    examples = [Example("Latency", "latency 10ms in Haidian", "10ms", 8),
                Example("Area", "latency 10ms in Haidian", "Haidian", 16),
                Example("Area", "latency 5ms", None, None)]
    out = fine_tune(examples, str(tiny_base_dir), tmp_path / "out", tmp_path / "export", max_steps=2, batch_size=2)
    assert resolve_model_dir(out) == tmp_path / "export"
    assert list(QAModel(out).predict("latency 7ms in Haidian", ["Latency", "Area"])) == ["Latency", "Area"]


def test_xlsx_answer_matched_on_word_boundary(tmp_path):
    path = xlsx(tmp_path / "t.xlsx", ["text", "Latency"], ["for 15 users, 5 ms", "5"])
    assert load_training_file(path, ["Latency"]) == [Example("Latency", "for 15 users, 5 ms", "5", 14)]


def labelled_spans(tokenizer, examples):
    inputs, starts, ends, owners = encode_examples(tokenizer, examples)
    spans = []
    for row, (s, e) in enumerate(zip(starts.tolist(), ends.tolist())):
        if s:
            spans.append((owners[row], tokenizer.decode(inputs["input_ids"][row][s:e + 1]).replace(" ", "")))
    return spans, owners


def test_labels_answer_beyond_first_window(tiny_base_dir):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_base_dir)
    context = "x " * 300 + "area haidian"
    spans, owners = labelled_spans(tokenizer, [Example("Area", context, "haidian", context.index("haidian"))])
    assert len(owners) > 1
    assert spans == [(0, "haidian")]


def test_labels_sub_word_answer_and_absent_answer(tiny_base_dir):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny_base_dir)
    spans, owners = labelled_spans(tokenizer, [Example("Latency", "latency 10ms", "10ms", 8),
                                               Example("Area", "latency 10ms", None, None)])
    assert spans == [(0, "10ms")]
    assert owners == [0, 1]
