"""Controlled experiments (one factor at a time) + research track: image blur.
Example: python source/experiments.py --images data/dev/images --manifest data/dev/manifest.csv --out results
Writes CSV tables and plots to results/experiment_tables/."""
import argparse, os, time
import pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from config import DEFAULTS
from pipeline import list_images, extract_all, match_all, predict_from_pairs
from evaluate import evaluate

def pair_stats(pairs, M):
    s = M.set_index("image_id").scene; a, b = pairs.img1.map(s), pairs.img2.map(s)
    same = (a == b) & (a != "OUTLIER")
    return dict(mean_inliers_same=round(pairs.inliers[same].mean(), 1), mean_inliers_diff=round(pairs.inliers[~same].mean(), 1))

def run_cfg(folder, names, M, cfg, feats=None, cache=None):
    t = time.time()
    if feats is None: feats = extract_all(folder, names, cfg)
    pairs = match_all(feats, names, cfg, cache)
    pred, G = predict_from_pairs(pairs, names, cfg)
    r = evaluate(pred, M); r.update(pair_stats(pairs, M))
    r.update(mean_keypoints=round(sum(f["n_kp"] for f in feats.values()) / len(feats), 1), seconds=round(time.time() - t, 1))
    return r, feats, pairs

def sweep(folder, names, M, base, factor, values, feats=None, cache=None, refeat=False):
    rows = []
    for v in values:
        cfg = {**base, factor: v}
        r, f, _ = run_cfg(folder, names, M, cfg, None if refeat else feats, None if refeat else cache)
        rows.append({factor: v, **r}); print(factor, v, r)
    return pd.DataFrame(rows)

def plot(df, x, ys, path, title):
    plt.figure(figsize=(6, 4))
    for y in ys: plt.plot(df[x].astype(str), df[y], "o-", label=y)
    plt.xlabel(x); plt.title(title); plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="all", help="all | params | track")
    a = ap.parse_args(); T = f"{a.out}/experiment_tables"; os.makedirs(T, exist_ok=True)
    M = pd.read_csv(a.manifest); names = list_images(a.images); base = dict(DEFAULTS)

    if a.only in ("all", "params"):
        # E0 baseline: SIFT vs ORB with identical downstream settings
        rows = []
        for meth in ("sift", "orb"):
            for cl in ("cc", "louvain"):
                r, *_ = run_cfg(a.images, names, M, {**base, "method": meth, "clustering": cl})
                rows.append(dict(method=meth, clustering=cl, **r)); print(meth, cl, r)
        pd.DataFrame(rows).to_csv(f"{T}/E0_sift_vs_orb.csv", index=False)
        # shared SIFT features + raw kNN cache so each sweep changes exactly one factor
        base = {**base, "clustering": "cc"}  # sweeps E1-E4 isolate one factor on the baseline clustering
        feats = extract_all(a.images, names, base); cache = {}
        for name, factor, vals in (("E1_ratio", "ratio", [0.6, 0.7, 0.75, 0.8, 0.9]),
                                   ("E2_min_inliers", "min_inliers", [10, 15, 20, 25, 30, 40, 60]),
                                   ("E3_ransac_thresh", "ransac_thresh", [0.5, 1.0, 2.0, 4.0, 8.0]),
                                   ("E4_model", "model", ["F", "H"])):
            df = sweep(a.images, names, M, base, factor, vals, feats, cache); df.to_csv(f"{T}/{name}.csv", index=False)
            plot(df, factor, ["ARI", "outlier_F1"], f"{T}/{name}.png", f"{name}: effect of {factor}")
        lb = {**base, "clustering": "louvain"}
        for name, factor, vals in (("E5_outlier_rule", "outlier_min_inliers", [12, 14, 16, 18, 20, 25, 30]),
                                   ("E6_louvain_resolution", "resolution", [0.5, 0.7, 1.0, 1.5])):
            df = sweep(a.images, names, M, lb, factor, vals, feats, cache); df.to_csv(f"{T}/{name}.csv", index=False)
            plot(df, factor, ["ARI", "outlier_F1"], f"{T}/{name}.png", f"{name}: effect of {factor}")

    if a.only in ("all", "track"):
        # Research track 3 (image blur): controlled Gaussian and motion blur on every image
        rows = []
        for meth in ("sift", "orb"):
            for kind, factor, vals in (("gaussian", "blur_sigma", [0.0, 1.5, 3.0, 5.0]), ("motion", "motion_blur", [9, 21])):
                for v in vals:
                    r, *_ = run_cfg(a.images, names, M, {**base, "method": meth, factor: v})
                    rows.append(dict(method=meth, blur=kind, level=v, **r)); print(meth, kind, v, r)
        df = pd.DataFrame(rows); df.to_csv(f"{T}/TRACK_blur.csv", index=False)
        fig, ax = plt.subplots(1, 3, figsize=(15, 4))
        g = df[df.blur == "gaussian"]
        for meth in ("sift", "orb"):
            d = g[g.method == meth]
            for k, y in enumerate(["mean_keypoints", "mean_inliers_same", "ARI"]):
                ax[k].plot(d.level, d[y], "o-", label=meth.upper()); ax[k].set_xlabel("Gaussian sigma"); ax[k].set_title(y); ax[k].legend(); ax[k].grid(alpha=.3)
        plt.tight_layout(); plt.savefig(f"{T}/TRACK_blur.png", dpi=110); plt.close()
