"""Course metrics: ARI on true scene images, and precision/recall/F1 of the OUTLIER decision.
Example: python source/evaluate.py --pred results/predictions.csv --manifest data/dev/manifest.csv"""
import argparse
import pandas as pd
from sklearn.metrics import adjusted_rand_score, precision_recall_fscore_support

def is_out(s): return s.astype(str).str.upper().isin(["OUTLIER", "-1"])

def evaluate(pred, manifest):
    df = manifest.merge(pred, on="image_id", how="left")
    assert df.predicted_scene.notna().all(), "prediction missing for some images"
    assert pred.image_id.is_unique, "duplicate image ids"
    gt_out, pr_out = is_out(df.scene), is_out(df.predicted_scene)
    p, r, f, _ = precision_recall_fscore_support(gt_out, pr_out, average="binary", zero_division=0)
    sc = df[~gt_out]  # ARI on true scene images; predicted outliers each count as their own cluster
    lab = [x if not o else f"out_{i}" for i, (x, o) in enumerate(zip(sc.predicted_scene, is_out(sc.predicted_scene)))]
    ari = adjusted_rand_score(sc.scene, lab)
    return dict(ARI=round(ari, 4), outlier_precision=round(p, 4), outlier_recall=round(r, 4), outlier_F1=round(f, 4),
                n_images=len(df), n_pred_scenes=df.predicted_scene[~pr_out].nunique())

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pred", required=True); ap.add_argument("--manifest", required=True)
    a = ap.parse_args()
    for k, v in evaluate(pd.read_csv(a.pred), pd.read_csv(a.manifest)).items(): print(f"{k}: {v}")
