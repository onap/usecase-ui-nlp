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
import logging
import os
from pathlib import Path

# usecase-ui/server activates models by sending "<BASE_DIR>/upload/<name>" (IntentConstant.NLPLOADPATH).
BASE_DIR = Path(os.environ.get("NLP_BASE_DIR", "/home/uuihome/uui/bert-master"))
UPLOAD_DIR = BASE_DIR / "upload"
MODELS_DIR = Path(os.environ.get("NLP_MODELS_DIR", "/home/uuihome/uui/models"))
DEFAULT_MODEL_DIR = MODELS_DIR / "default"

# Downloaded into BASE_MODEL_DIR at image build, so training needs no network access.
BASE_MODEL_ID = "deepset/minilm-uncased-squad2"
BASE_MODEL_REVISION = "934656cdda79824eabf503ed56e15c01ddbdbe3f"
BASE_MODEL_DIR = MODELS_DIR / "base"
BASE_MODEL = os.environ.get("NLP_BASE_MODEL", str(BASE_MODEL_DIR))

MAX_TEXT_CHARS = 800
MAX_SEQ_LEN = 256
DOC_STRIDE = 128
MAX_ANSWER_TOKENS = 30
NUM_THREADS = int(os.environ.get("NLP_NUM_THREADS", "1"))


def configure_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
