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
import string

import pytest

from model_format import export_model_dir

SPECIAL = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
WORDS = ["latency", "area", "in", "the", "users", "access", "cloud", "one", "two", "bandwidth", "point"]


@pytest.fixture(scope="session")
def tiny_base_dir(tmp_path_factory):
    """A randomly initialised 2-layer BERT whose word-piece vocab can spell any ASCII text."""
    import torch
    from transformers import BertConfig, BertForQuestionAnswering, BertTokenizerFast

    chars = list(string.ascii_lowercase + string.digits + string.punctuation)
    vocab = SPECIAL + WORDS + chars + ["##" + c for c in chars]
    d = tmp_path_factory.mktemp("tiny-base")
    (d / "vocab.txt").write_text("\n".join(vocab) + "\n")
    tokenizer = BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    torch.manual_seed(0)
    model = BertForQuestionAnswering(BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2,
                                                num_attention_heads=2, intermediate_size=64,
                                                max_position_embeddings=512))
    model.save_pretrained(d)
    tokenizer.save_pretrained(d)
    return d


@pytest.fixture(scope="session")
def tiny_model_dir(tiny_base_dir, tmp_path_factory):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    return export_model_dir(AutoModelForQuestionAnswering.from_pretrained(tiny_base_dir),
                            AutoTokenizer.from_pretrained(tiny_base_dir),
                            tmp_path_factory.mktemp("tiny-model"))
