"""Produce the prediction CSV (image_id,predicted_scene) for a folder of images.
Example: python source/predict.py --images data/holdout/images --out results/predictions.csv
Any config value can be overridden, e.g. --method orb --ratio 0.8 --min_inliers 40"""
import argparse, os
from config import DEFAULTS
from pipeline import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True); ap.add_argument("--out", default="results/predictions.csv")
    tobool = lambda s: str(s).lower() in ("1", "true", "yes")
    for k, v in DEFAULTS.items(): ap.add_argument(f"--{k}", type=tobool if isinstance(v, bool) else type(v), default=v)
    a = vars(ap.parse_args()); images, out = a.pop("images"), a.pop("out")
    pred, pairs, *_ = run(images, **a)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pred.to_csv(out, index=False); pairs.to_csv(out.replace(".csv", "_pairs.csv"), index=False)
    print(pred.predicted_scene.value_counts().to_string()); print("saved", out)
