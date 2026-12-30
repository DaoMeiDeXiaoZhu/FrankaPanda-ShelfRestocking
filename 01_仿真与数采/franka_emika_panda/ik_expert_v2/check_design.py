"""Bounded dry run of the IK prototype. No cameras, recordings or dataset writer."""
import os
import argparse
import json
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.update(MUJOCO_GL="disable", PANDA_DRINK_MODEL="v2", CUDA_VISIBLE_DEVICES="")
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"02_训练与评估/panda_contact_v2"))
import mujoco as mj
from live_inference import Scene
from expert import DryExpert

# Fixed examples from the prior geometry study, now treated as development
# fixtures. Never open the sampling quota file. There is no bulk mode.
CASES = {
    "palm_a": ("holdout", 142), "palm_b": ("holdout", 157),
    "stock": ("validation", 211), "cross": ("validation", 234),
    "mixed": ("validation", 333), "six": ("validation", 39),
    "can": ("holdout", 91), "redbull": ("holdout", 62),
    "cap": ("validation", 27), "bottle": ("validation",15),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help="Specific fixed design cases. Default is all ten.")
    args = parser.parse_args()
    selected = args.names or list(CASES)
    if not set(selected).issubset(CASES) or len(set(selected)) != len(selected):
        parser.error("Choose distinct examples from "+", ".join(CASES))
    with patch.object(mj, "Renderer", return_value=None):
        scene = Scene(img_size=256, record_every=12)
    assert scene.renderer is None and scene.scene_xml == "supermarket_panda_v2.xml"
    for name in selected:
        suite, index = CASES[name]
        loc = ROOT/"04_训练结果"/"六商品模型精度_20261230"/(suite+"_v2")/"plan.json"
        case = json.loads(loc.read_text())["items"][index]
        info = scene.prepare(tuple(case["combo"]),case["lying"],case["seed"])
        if info is None:
            raise RuntimeError(f"Cannot reconstruct fixture {name}")
        result = DryExpert(scene,info).run()
        print(json.dumps(dict(case=name,**result),ensure_ascii=False,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
