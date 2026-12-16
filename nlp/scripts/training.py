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
"""Fine-tuning of an extractive question-answering model on CPU."""
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

from model_format import export_model_dir
from settings import DOC_STRIDE, MAX_SEQ_LEN

log = logging.getLogger(__name__)


@dataclass
class Example:
    question: str
    context: str
    answer: str | None
    answer_start: int | None


def load_training_file(path, questions):
    """Read training examples from an .xlsx sheet (``text`` + one column per question) or SQuAD v2 .json."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        return _load_xlsx(path, questions)
    if suffix == ".json":
        return _load_squad(path, questions)
    raise ValueError(f"unsupported training file {path.name}: expected .xlsx or .json")


def _cell_text(value):
    if value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    value = str(value).strip()
    return value or None


def _example(question, context, answer, answer_start=None):
    if answer is None:
        return Example(question, context, None, None)
    if answer_start is None or context[answer_start:answer_start + len(answer)] != answer:
        whole_word = re.search(r"(?<!\w){}(?!\w)".format(re.escape(answer)), context)
        answer_start = whole_word.start() if whole_word else context.find(answer)
    if answer_start < 0:
        log.warning("skipping %r: answer %r not found in %r", question, answer, context)
        return None
    return Example(question, context, answer, answer_start)


def _load_xlsx(path, questions):
    from openpyxl import load_workbook

    rows = load_workbook(path, read_only=True, data_only=True).active.iter_rows(values_only=True)
    header = [_cell_text(h) for h in next(rows)]
    missing = [c for c in ["text", *questions] if c not in header]
    if missing:
        raise ValueError(f"{path.name} has no column(s) {missing}")
    examples = []
    for row in rows:
        cells = dict(zip(header, row))
        context = _cell_text(cells["text"])
        if context is None:
            continue
        for question in questions:
            example = _example(question, context, _cell_text(cells[question]))
            if example:
                examples.append(example)
    return examples


def _load_squad(path, questions):
    wanted = set(questions)
    examples = []
    for article in json.loads(path.read_text())["data"]:
        for paragraph in article["paragraphs"]:
            for qa in paragraph["qas"]:
                if wanted and qa["question"] not in wanted:
                    continue
                answer = None if qa.get("is_impossible") or not qa.get("answers") else qa["answers"][0]
                example = _example(qa["question"], paragraph["context"],
                                   answer and answer["text"], answer and answer.get("answer_start"))
                if example:
                    examples.append(example)
    return examples


def _token_positions(encoding, row, example):
    """Token start/end of the answer in one window; (0, 0) points at [CLS] when the window lacks it."""
    if example.answer is None:
        return 0, 0
    char_start, char_end = example.answer_start, example.answer_start + len(example.answer)
    sequence_ids = encoding.sequence_ids(row)
    start = end = 0
    for token, (o0, o1) in enumerate(encoding["offset_mapping"][row].tolist()):
        if sequence_ids[token] != 1:
            continue
        if start == 0 and o0 <= char_start < o1:
            start = token
        if o0 < char_end <= o1:
            end = token
    return (start, end) if start and end >= start else (0, 0)


def encode_examples(tokenizer, examples):
    """Tokenise into overlapping windows, as inference does; returns inputs, start/end labels and owner index."""
    import torch

    encoding = tokenizer([e.question for e in examples], [e.context for e in examples], truncation="only_second",
                         max_length=MAX_SEQ_LEN, stride=DOC_STRIDE, return_overflowing_tokens=True,
                         padding="max_length", return_offsets_mapping=True, return_tensors="pt")
    owners = encoding["overflow_to_sample_mapping"].tolist()
    positions = [_token_positions(encoding, row, examples[owner]) for row, owner in enumerate(owners)]
    inputs = {k: v for k, v in encoding.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
    return inputs, torch.tensor([p[0] for p in positions]), torch.tensor([p[1] for p in positions]), owners


def fine_tune(examples, base_model, output_dir, export_dir, *, epochs=3.0, batch_size=16, learning_rate=5e-5,
              num_threads=1, seed=0, max_steps=None):
    """Fine-tune ``base_model`` on ``examples`` and export the result into ``export_dir``."""
    import torch
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

    if not examples:
        raise ValueError("no training examples")
    torch.set_num_threads(num_threads)
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForQuestionAnswering.from_pretrained(base_model)

    inputs, start_positions, end_positions, _ = encode_examples(tokenizer, examples)
    rows = len(start_positions)
    steps = max_steps or max(1, int(rows / batch_size * epochs))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    began = time.time()
    for step in range(steps):
        idx = torch.randint(0, rows, (batch_size,), generator=generator)
        width = int(inputs["attention_mask"][idx].sum(1).max())
        batch = {k: v[idx, :width] for k, v in inputs.items()}
        loss = model(**batch, start_positions=start_positions[idx], end_positions=end_positions[idx]).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        if step % 20 == 0 or step == steps - 1:
            log.info("step %d/%d loss %.3f %.0fs", step + 1, steps, loss.item(), time.time() - began)

    output_dir = Path(output_dir)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    return export_model_dir(model, tokenizer, export_dir)
