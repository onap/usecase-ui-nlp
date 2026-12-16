#!/bin/bash
#
# Copyright 2016-2017 ZTE Corporation.
# Copyright 2021 Orange.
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

cd /home/uuihome/uui/bert-master/ || exit

mkdir -p upload

# One worker per service: the active model and the training task table live in process memory.
GUNICORN=(gunicorn --workers 1 --threads 4 --timeout 120 --no-control-socket)

pids=()
"${GUNICORN[@]}" --bind 0.0.0.0:33011 "api_squad_online:create_app()" & pids+=($!)
"${GUNICORN[@]}" --bind 0.0.0.0:33012 "api_squad_offline:create_app()" & pids+=($!)
"${GUNICORN[@]}" --bind 0.0.0.0:33013 "upload:create_app()" & pids+=($!)

# The probes only check one port, so the container has to exit when any service dies.
trap 'kill -TERM "${pids[@]}" 2>/dev/null' TERM INT
wait -n
status=$?
kill -TERM "${pids[@]}" 2>/dev/null
wait
exit $status
