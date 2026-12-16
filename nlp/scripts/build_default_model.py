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
"""Image build step: store the base model in the image and fine-tune the default model from it."""
import json
import logging
import os
import tempfile
from pathlib import Path

import settings
from default_training_data import generate
from training import fine_tune, load_training_file


def fetch_base_model(model_id, target, revision=None):
    from transformers import AutoModelForQuestionAnswering, AutoTokenizer

    AutoModelForQuestionAnswering.from_pretrained(model_id, revision=revision).save_pretrained(target)
    AutoTokenizer.from_pretrained(model_id, revision=revision).save_pretrained(target)


def main(base_dir=None, export_dir=None, paragraphs=400):
    base_dir = Path(base_dir or settings.BASE_MODEL_DIR)
    fetch_base_model(settings.BASE_MODEL_ID, base_dir, settings.BASE_MODEL_REVISION)
    with tempfile.TemporaryDirectory() as tmp:
        train_file = Path(tmp) / "train.json"
        train_file.write_text(json.dumps(generate(paragraphs)))
        fine_tune(load_training_file(train_file, []), str(base_dir), Path(tmp) / "checkpoint",
                  export_dir or settings.DEFAULT_MODEL_DIR, epochs=2, num_threads=os.cpu_count() or 1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
