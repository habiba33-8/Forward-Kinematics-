"""
Build the standalone interactive visualisation (franka_interactive.html).

The page is self-contained: three.js, the stylesheet, the application code and
the dataset extract are all inlined, so it opens offline from a single file.
It has five tabs: playback, and one for each forward-kinematics route.

Run:  python3 build_interactive.py
"""

from __future__ import annotations

import json
import os

import numpy as np

from franka_model import DH, FLANGE_OFFSET, TOOL_OFFSET, TOOL_YAW, Q_MIN, Q_MAX
from dataset_analysis import load_demos

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WEB = os.path.join(ROOT, "web")
OUT = os.path.join(ROOT, "franka_interactive.html")

def build_payload() -> dict:
    demos = load_demos()
    out = {
        "meta": {
            "robot": "Franka Emika Panda",
            "dataset": "Ekshan267/franka-place-cube-in-box-mimic-dataset",
            "dt": 2.0 / 60.0,
        },
        "dh": [[float(a), float(b), float(c)] for a, b, c in DH],
        "flange": FLANGE_OFFSET,
        "tool": TOOL_OFFSET,
        "yaw": TOOL_YAW,
        "qmin": Q_MIN.tolist(),
        "qmax": Q_MAX.tolist(),
        "demos": [],
    }
    for name, d in demos.items():
        out["demos"].append({
            "name": name,
            "q": np.round(d["joint_pos"], 4).tolist(),
            "eef": np.round(d["eef_pos"], 4).tolist(),
            "cube": np.round(d["cube_pos"], 4).tolist(),
            "box": np.round(d["box_pos"], 4).tolist(),
        })
    return out


def main():
    payload = build_payload()
    three = open(os.path.join(WEB, "three.min.js")).read()
    css = open(os.path.join(WEB, "style.css")).read()
    app = open(os.path.join(WEB, "app.js")).read()
    html = open(os.path.join(WEB, "index.html")).read()

    data_js = json.dumps(payload, separators=(",", ":"))
    html = html.replace("__CSS__", css)
    html = html.replace("__THREE__", three)
    html = html.replace("__DATA__", data_js)
    html = html.replace("__APP__", app)

    with open(OUT, "w") as f:
        f.write(html)
    print(f"wrote {OUT}  ({os.path.getsize(OUT)/1e6:.2f} MB, "
          f"{len(payload['demos'])} demos)")


if __name__ == "__main__":
    main()
