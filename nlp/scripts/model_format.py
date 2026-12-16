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
"""On-disk model format shared by training, the image build and the online service."""
import tempfile
from pathlib import Path

MODEL_FILE = "model.onnx"
TOKENIZER_FILE = "tokenizer.json"
INPUT_NAMES = ("input_ids", "attention_mask", "token_type_ids")


class ModelFormatError(ValueError):
    pass


def _is_model_dir(path):
    return (path / MODEL_FILE).is_file() and (path / TOKENIZER_FILE).is_file()


def resolve_model_dir(path):
    """Return the directory holding the model files: ``path`` itself or its only sub-directory."""
    path = Path(path)
    if not path.is_dir():
        raise ModelFormatError(f"{path} is not a directory")
    if _is_model_dir(path):
        return path
    subdirs = [p for p in path.iterdir() if p.is_dir() and not p.name.startswith(("__MACOSX", "."))]
    if len(subdirs) == 1 and _is_model_dir(subdirs[0]):
        return subdirs[0]
    raise ModelFormatError(f"{path} does not contain {MODEL_FILE} and {TOKENIZER_FILE}")


def export_model_dir(model, tokenizer, export_dir):
    """Export a transformers question-answering model as dynamic-int8 ONNX plus its tokenizer."""
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from torch.export import Dim

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    sample = tokenizer(["question", "question"], ["short context", "a somewhat longer context text"],
                       padding=True, return_tensors="pt")
    names = [n for n in INPUT_NAMES if n in sample]
    batch, seq = Dim("batch"), Dim("seq")
    with tempfile.TemporaryDirectory() as tmp:
        fp32 = Path(tmp) / MODEL_FILE
        with torch.no_grad():
            program = torch.onnx.export(model, (), kwargs={n: sample[n] for n in names},
                                        dynamic_shapes={n: {0: batch, 1: seq} for n in names},
                                        input_names=names, output_names=["start_logits", "end_logits"],
                                        dynamo=True, verbose=False)
        program.save(str(fp32))
        quantize_dynamic(fp32, export_dir / MODEL_FILE, weight_type=QuantType.QInt8, per_channel=True)
    tokenizer.backend_tokenizer.save(str(export_dir / TOKENIZER_FILE))
    return export_dir
