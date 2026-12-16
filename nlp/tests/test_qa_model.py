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
import shutil

import numpy as np
import onnx
import pytest

from model_format import MODEL_FILE, TOKENIZER_FILE, ModelFormatError, resolve_model_dir
from qa_model import QAModel, best_span

TEXT = "Create a slice for 500 users with latency 10ms in the area Haidian."

# token:            CLS  q    SEP  c0      c1      c2      c3       SEP
OFFSETS = np.array([[0, 0], [0, 7], [0, 0], [0, 6], [7, 9], [10, 15], [16, 20], [0, 0]])
CONTEXT = np.array([False, False, False, True, True, True, True, False])


def logits(**peaks):
    out = np.zeros(len(OFFSETS))
    for idx, value in peaks.items():
        out[int(idx[1:])] = value
    return out


def test_best_span_picks_highest_valid_span():
    start = logits(t1=50, t3=-100, t4=5, t5=1)
    end = logits(t0=50, t3=40, t5=4)
    assert best_span(start, end, OFFSETS, CONTEXT, 30) == (9.0, 7, 15)


def test_best_span_respects_max_answer_tokens():
    start = logits(t3=10, t5=2)
    end = logits(t6=10, t5=1)
    score, char_start, char_end = best_span(start, end, OFFSETS, CONTEXT, 2)
    assert (char_start, char_end) == (10, 20)
    assert score == 12.0


def test_best_span_none_when_no_context_tokens():
    assert best_span(logits(), logits(), OFFSETS, np.zeros(len(OFFSETS), dtype=bool), 30) is None


def test_resolve_model_dir_direct(tiny_model_dir):
    assert resolve_model_dir(tiny_model_dir) == tiny_model_dir


def test_resolve_single_subdir(tiny_model_dir, tmp_path):
    shutil.copytree(tiny_model_dir, tmp_path / "zip-top-folder")
    (tmp_path / "__MACOSX").mkdir()
    assert resolve_model_dir(tmp_path) == tmp_path / "zip-top-folder"


def test_resolve_rejects_savedmodel(tmp_path):
    (tmp_path / "saved_model.pb").write_bytes(b"\0")
    (tmp_path / "variables").mkdir()
    with pytest.raises(ModelFormatError):
        resolve_model_dir(tmp_path)


def test_resolve_rejects_missing_dir(tmp_path):
    with pytest.raises(ModelFormatError):
        resolve_model_dir(tmp_path / "nope")


def test_predict_returns_every_question_in_order(tiny_model_dir):
    questions = ["Latency", "Area", "Max Number of UEs"]
    result = QAModel(tiny_model_dir).predict(TEXT, questions)
    assert list(result) == questions
    assert all(isinstance(v, str) and v in TEXT for v in result.values())


def test_predict_empty_questions(tiny_model_dir):
    assert QAModel(tiny_model_dir).predict(TEXT, []) == {}


def test_predict_long_text_uses_windows(tiny_model_dir):
    text = ("latency 10ms, " * 60)[:800]
    model = QAModel(tiny_model_dir)
    assert model._tokenizer.encode("Latency", text).overflowing
    assert model.predict(text, ["Latency"])["Latency"] in text


def test_export_writes_int8_onnx_and_tokenizer(tiny_model_dir):
    assert (tiny_model_dir / TOKENIZER_FILE).is_file()
    ops = {node.op_type for node in onnx.load(str(tiny_model_dir / MODEL_FILE)).graph.node}
    assert ops & {"MatMulInteger", "DynamicQuantizeLinear"}


def onnx_with_outputs(model_dir, outputs):
    from onnx import TensorProto, helper

    graph = helper.make_graph(
        [helper.make_node("Cast", ["input_ids"], [outputs[0]], to=TensorProto.FLOAT)]
        + [helper.make_node("Identity", [outputs[0]], [o]) for o in outputs[1:]],
        "fake", [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["b", "s"])],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, ["b", "s"]) for o in outputs])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(model_dir / MODEL_FILE))


def test_model_without_qa_outputs_is_rejected(tiny_model_dir, tmp_path):
    shutil.copy(tiny_model_dir / TOKENIZER_FILE, tmp_path / TOKENIZER_FILE)
    onnx_with_outputs(tmp_path, ["logits"])
    with pytest.raises(ModelFormatError, match="start_logits"):
        QAModel(tmp_path)


def test_model_failing_a_test_prediction_is_rejected(tiny_model_dir, tmp_path):
    shutil.copy(tiny_model_dir / TOKENIZER_FILE, tmp_path / TOKENIZER_FILE)
    (tmp_path / MODEL_FILE).write_bytes(b"not an onnx model")
    with pytest.raises(ModelFormatError):
        QAModel(tmp_path)


def scripted_logits(model, monkeypatch, picks):
    """Make _run return logits that put start/end peaks on given tokens: picks[window] = (s, e) or None."""
    def run(windows):
        width = max(len(w) for w in windows)
        start, end = np.zeros((len(windows), width)), np.zeros((len(windows), width))
        for i, pick in enumerate(picks(windows)):
            if pick is None:
                start[i, 0] = end[i, 0] = 10
            else:
                start[i, pick[0]], end[i, pick[1]] = 5, 5
                start[i, 0] = end[i, 0] = -10
        return start, end
    monkeypatch.setattr(model, "_run", run)


def token_of(window, char_start):
    return next(t for t, (seq, off) in enumerate(zip(window.sequence_ids, window.offsets))
                if seq == 1 and off[0] == char_start)


def test_predict_returns_scripted_span_and_empty_for_null(tiny_model_dir, monkeypatch):
    model = QAModel(tiny_model_dir)
    at = TEXT.index("10ms")
    scripted_logits(model, monkeypatch, lambda ws: [(token_of(ws[0], at), token_of(ws[0], at + 3)), None])
    assert model.predict(TEXT, ["Latency", "Area"]) == {"Latency": "10ms", "Area": ""}


def test_predict_finds_answer_in_a_later_window(tiny_model_dir, monkeypatch):
    model = QAModel(tiny_model_dir)
    text = ("latency 10ms, " * 60)[:780] + "Haidian"
    at = text.index("Haidian")

    def picks(windows):
        assert len(windows) > 1
        return [(token_of(w, at), token_of(w, at + 6)) if any(o[0] == at for o in w.offsets) else None
                for w in windows]

    scripted_logits(model, monkeypatch, picks)
    assert model.predict(text, ["Area"]) == {"Area": "Haidian"}
