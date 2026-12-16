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
"""Extractive question answering on an ONNX model; imports neither torch nor transformers."""
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from model_format import INPUT_NAMES, MODEL_FILE, TOKENIZER_FILE, ModelFormatError
from settings import DOC_STRIDE, MAX_ANSWER_TOKENS, MAX_SEQ_LEN

N_BEST = 20
OUTPUT_NAMES = ("start_logits", "end_logits")


def best_span(start_logits, end_logits, offsets, context_mask, max_answer_tokens):
    """Best (score, char_start, char_end) over context tokens, or None if there are none."""
    candidates = np.flatnonzero(context_mask)
    if candidates.size == 0:
        return None
    starts = candidates[np.argsort(start_logits[candidates])[::-1][:N_BEST]]
    ends = candidates[np.argsort(end_logits[candidates])[::-1][:N_BEST]]
    best = None
    for s in starts:
        for e in ends:
            if e < s or e - s + 1 > max_answer_tokens:
                continue
            score = float(start_logits[s] + end_logits[e])
            if best is None or score > best[0]:
                best = (score, int(offsets[s][0]), int(offsets[e][1]))
    return best


class QAModel:

    def __init__(self, model_dir, num_threads=1):
        """Load and sanity-check a model directory; raises ModelFormatError if it cannot answer questions."""
        self.model_dir = Path(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = 1
        try:
            self._session = ort.InferenceSession(str(self.model_dir / MODEL_FILE), options,
                                                 providers=["CPUExecutionProvider"])
            self._tokenizer = Tokenizer.from_file(str(self.model_dir / TOKENIZER_FILE))
        except Exception as e:
            raise ModelFormatError(f"cannot load {self.model_dir}: {e}") from e
        self._inputs = {i.name for i in self._session.get_inputs()}
        outputs = {o.name for o in self._session.get_outputs()}
        if not set(OUTPUT_NAMES) <= outputs or "input_ids" not in self._inputs or not self._inputs <= set(INPUT_NAMES):
            raise ModelFormatError(f"{self.model_dir} is not a question-answering model: needs inputs from "
                                   f"{INPUT_NAMES} and outputs {OUTPUT_NAMES}, has {sorted(self._inputs)} -> "
                                   f"{sorted(outputs)}")
        self._tokenizer.no_padding()
        self._tokenizer.enable_truncation(MAX_SEQ_LEN, stride=DOC_STRIDE, strategy="only_second")
        self._pad_id = next((i for i in (self._tokenizer.token_to_id(t) for t in ("[PAD]", "<pad>"))
                             if i is not None), 0)
        try:
            self.predict("test", ["test"])
        except Exception as e:
            raise ModelFormatError(f"{self.model_dir} failed a test prediction: {e}") from e

    def predict(self, text, questions):
        """Answer every question from ``text``; an empty string means the text does not say."""
        if not questions:
            return {}
        windows, owner = [], []
        for qi, encoding in enumerate(self._tokenizer.encode_batch([(q, text) for q in questions])):
            for window in [encoding] + encoding.overflowing:
                windows.append(window)
                owner.append(qi)
        start, end = self._run(windows)

        best = [None] * len(questions)
        null = [np.inf] * len(questions)
        for i, window in enumerate(windows):
            qi = owner[i]
            null[qi] = min(null[qi], float(start[i, 0] + end[i, 0]))
            context = np.array([s == 1 for s in window.sequence_ids] + [False] * (start.shape[1] - len(window)))
            span = best_span(start[i], end[i], window.offsets, context, MAX_ANSWER_TOKENS)
            if span and (best[qi] is None or span[0] > best[qi][0]):
                best[qi] = span
        return {q: "" if best[qi] is None or null[qi] > best[qi][0] else text[best[qi][1]:best[qi][2]]
                for qi, q in enumerate(questions)}

    def _run(self, windows):
        width = max(len(w) for w in windows)

        def matrix(rows, fill):
            return np.array([r + [fill] * (width - len(r)) for r in rows], dtype=np.int64)

        feed = {"input_ids": matrix([w.ids for w in windows], self._pad_id),
                "attention_mask": matrix([w.attention_mask for w in windows], 0),
                "token_type_ids": matrix([w.type_ids for w in windows], 0)}
        start, end = self._session.run(list(OUTPUT_NAMES),
                                       {k: v for k, v in feed.items() if k in self._inputs})
        return start, end
