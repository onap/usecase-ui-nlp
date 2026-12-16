# Copyright 2017 CTC, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#         http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Micro service of NLP.

Extracts intent fields (service name, bandwidth, access point, ...) from free text for
usecase-ui/server and usecase-ui/intent-analysis. Each field is asked as a question of an
extractive question-answering model; an empty answer means the text does not mention it.

## Code structure

- `nlp/scripts/`: the service (copied flat into the image under `/home/uuihome/uui/bert-master`)
  - `api_squad_online.py`: port 33011, `POST /api/online/predict`, `POST /api/online/load`
  - `api_squad_offline.py`: port 33012, `POST /api/offline/train`, `POST /api/offline/status`
  - `upload.py`: port 33013, `POST /uploader`, `GET /unzipFile/<file>`, `GET /deleteFile/<file>`
  - `qa_model.py`: ONNX Runtime inference; `training.py`: PyTorch fine-tuning and ONNX export
  - `default_training_data.py`, `build_default_model.py`: the default model built into the image
- `nlp/tests/`: unit tests, run with `cd nlp && tox`
- `standalone/`: Docker image `onap/usecase-ui-nlp` (`mvn clean install -Pdocker`)

## Models

A model is a directory holding `model.onnx` (int8 quantised) and `tokenizer.json`, or a zip of
one. `/api/online/load` accepts such a directory, or a directory whose only sub-directory is one,
below `upload/` or `/home/uuihome/uui/models`. The image ships a default model in
`/home/uuihome/uui/models/default` and serves it at start-up.

`/api/offline/train` fine-tunes the base model on a training file and writes a model directory to
`FLAGS_export_dir`. Training files are either `.xlsx` (column `text` plus one column per question
holding the answer as it appears in the text, empty if absent) or SQuAD v2 `.json`. Training needs
about 1.3 GB of memory.

The base model is [deepset/minilm-uncased-squad2](https://huggingface.co/deepset/minilm-uncased-squad2)
by deepset, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); the image
build downloads it and fine-tunes it on generated data.
