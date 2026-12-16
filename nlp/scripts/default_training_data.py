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
"""Synthetic SQuAD v2 training data for the field sets usecase-ui/server and intent-analysis ask for.

The question strings must stay identical to the callers' (server IntentConstant.QUESTIONS_*,
intent-analysis CLLDeliveryActuationModule), and the values to what the server's field parsers accept.
"""
import random

QUESTIONS_5GS = ["Communication Service Name", "Max Number of UEs", "Data Rate Downlink", "Latency",
                 "Data Rate Uplink", "Resource Sharing Level", "Mobility", "Area"]
QUESTIONS_CCVPN = ["bandwidth", "access point", "cloud point"]
QUESTIONS_CLL = ["expectationName", "Name", "Value"]

NAMES = ["Smart Harbour", "City Sensors", "Metro Ticketing", "Farm IoT", "Wind Park", "Stadium Cam",
         "Police Radio", "Fleet Tracking", "Cinema Stream", "Hotel Guest", "Mining Ops", "Lab Network",
         "VR Classroom", "Parcel Robots", "Water Meters", "Clinic Connect", "Rail Signals", "Expo Hall",
         "Truck Platoon", "Theme Park", "Library Net", "Court House", "Crane Control", "Dock Scanner"]
# Keys of the server's coverage-area map (IntentServiceImpl.formatValueForCoverageArea).
AREAS = ["Wanshoulu", "Zhongguancun", "Haidian", "Xisanqi", "Chengbei", "Chengnan", "Tiantongyuan North",
         "Tiantongyuan South", "Guang'anmenwai", "Xuanwumen", "West Changan", "Financial Street",
         "Lujiazui", "Zhoujiadu", "Tangqiao", "Nanquanlu", "Jiangning Lu", "Jing'an Temple",
         "Ningjing West Road"]
MOBILITY = ["stationary", "Nomadic", "spatially restricted", "fully mobility"]
SHARING = ["shared", "non-shared"]
UE_NOUNS = ["users", "UEs", "devices", "terminals", "subscribers", "sensors"]

CLAUSES_5GS = {
    "Communication Service Name": ["a slice named {v}", "the service {v}", "service name {v}",
                                   "communication service {v}", "{v} slice"],
    "Max Number of UEs": ["{v} " + n for n in UE_NOUNS] + ["at most {v} UEs", "max UEs {v}"],
    "Data Rate Downlink": ["{v} downlink", "downlink rate {v}", "down {v}", "DL {v}"],
    "Data Rate Uplink": ["{v} uplink", "uplink rate {v}", "up {v}", "UL {v}"],
    "Latency": ["latency of {v}", "{v} latency", "latency {v}", "delay {v}"],
    "Resource Sharing Level": ["{v} resources", "sharing level {v}", "{v}"],
    "Mobility": ["{v} mobility", "mobility {v}", "{v} terminals"],
    "Area": ["in {v}", "covering {v}", "area {v}", "located at {v}"],
}
OPENERS_5GS = ["Please create {}.", "I need {}.", "Deploy {}.", "Requesting {}.", "Our team wants {}.", "Make {}."]
CLAUSES_CCVPN = {"bandwidth": ["{v}", "bandwidth of {v}", "rate {v}", "at {v}"],
                 "access point": ["from {v}", "source {v}", "starting at {v}"],
                 "cloud point": ["to {v}", "towards {v}", "destination {v}"]}
OPENERS_CCVPN = ["Set up a cloud leased line {}.", "Need a CCVPN line {}.", "Create cloud connectivity {}.",
                 "Please order a line {}."]


def _paragraph(text, questions, gold):
    qas = []
    for q in questions:
        v = gold.get(q)
        if v is None:
            qas.append({"question": q, "answers": [], "is_impossible": True})
        else:
            qas.append({"question": q, "answers": [{"text": v, "answer_start": text.index(v)}],
                        "is_impossible": False})
    return {"context": text, "qas": qas}


def _rate(rnd):
    return rnd.choice([f"{rnd.choice([5, 15, 40, 75, 120, 250, 350, 450, 700, 950])}Mbps",
                       f"{rnd.choice([1, 2, 3, 5, 8])}Gbps"])


def _latency(rnd):
    return rnd.choice([f"{rnd.choice([2, 3, 4, 7, 9, 18, 35, 45, 60])}ms", "low", "default"])


def _slicing(rnd):
    values = {"Communication Service Name": rnd.choice(NAMES), "Max Number of UEs": str(rnd.randint(2, 9000)),
              "Data Rate Downlink": _rate(rnd), "Data Rate Uplink": _rate(rnd), "Latency": _latency(rnd),
              "Resource Sharing Level": rnd.choice(SHARING), "Mobility": rnd.choice(MOBILITY),
              "Area": rnd.choice(AREAS)}
    keep = ["Communication Service Name"] + [k for k in QUESTIONS_5GS[1:] if rnd.random() < 0.75]
    order = keep[:1] + rnd.sample(keep[1:], len(keep) - 1)
    clauses = [rnd.choice(CLAUSES_5GS[k]).format(v=values[k]) for k in order]
    text = rnd.choice(OPENERS_5GS).format(", ".join(clauses))
    gold = {k: values[k] for k in keep}
    if any(text.count(v) != 1 for v in gold.values()):
        return None
    return _paragraph(text, QUESTIONS_5GS, gold)


def _ccvpn(rnd):
    values = {"bandwidth": _rate(rnd), "access point": f"Access {rnd.choice(['one', 'two', 'three'])}",
              "cloud point": f"Cloud {rnd.choice(['one', 'two'])}"}
    keep = [k for k in QUESTIONS_CCVPN if rnd.random() < 0.85] or ["cloud point"]
    clauses = [rnd.choice(CLAUSES_CCVPN[k]).format(v=values[k]) for k in rnd.sample(keep, len(keep))]
    return _paragraph(rnd.choice(OPENERS_CCVPN).format(" ".join(clauses)), QUESTIONS_CCVPN,
                      {k: values[k] for k in keep})


def _cll(rnd):
    name = rnd.choice(["bandwidth", "accessPointName", "cloudPointName"])
    value = {"bandwidth": str(rnd.choice([100, 500, 2000, 5000, 10000])),
             "accessPointName": f"tranportEp_src_ID_11{rnd.randint(1, 3)}_{rnd.randint(1, 2)}",
             "cloudPointName": f"tranportEp_dst_ID_21{rnd.randint(2, 3)}_1"}[name]
    expectation = "cloud leased line Delivery Expectation"
    text = f"expectationName is {expectation}, firstName is {name},firstValue is {value}"
    return _paragraph(text, QUESTIONS_CLL, {"expectationName": expectation, "Name": name, "Value": value})


def generate(n=400, seed=7):
    """``n`` paragraphs, roughly 60 % slicing, 32 % CCVPN and 8 % intent-analysis CLL."""
    rnd = random.Random(seed)
    paragraphs = []
    while len(paragraphs) < n:
        r = rnd.random()
        paragraph = _slicing(rnd) if r < 0.6 else _ccvpn(rnd) if r < 0.92 else _cll(rnd)
        if paragraph:
            paragraphs.append(paragraph)
    return {"version": "v2.0", "data": [{"title": "uui", "paragraphs": paragraphs}]}
