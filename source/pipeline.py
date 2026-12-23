"""End-to-end pipeline: features -> ratio-test matching -> RANSAC -> graph -> scenes/outliers."""
import os, itertools, time
import numpy as np, pandas as pd
from features import load_gray, extract
from matching import knn, ratio_filter, to_points, mutual_filter
from geometry import verify
from graph import build_graph, cluster, cluster_louvain
from config import DEFAULTS

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

def list_images(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXT))

def extract_all(folder, names, cfg):
    feats = {}
    for n in names:
        img = load_gray(os.path.join(folder, n), cfg["max_side"], cfg["blur_sigma"], cfg["motion_blur"])
        kps, pts, desc = extract(img, cfg["method"], cfg["n_features"], cfg["rootsift"])
        feats[n] = dict(pts=pts, desc=desc, n_kp=len(pts))
    return feats

def match_all(feats, names, cfg, raw_cache=None):
    """Returns per-pair stats. raw_cache lets experiments reuse the expensive kNN step."""
    from concurrent.futures import ThreadPoolExecutor
    def one(key):
        i, j = key
        if raw_cache is not None and key in raw_cache: raw = raw_cache[key]
        else:
            raw = knn(feats[i]["desc"], feats[j]["desc"], cfg["method"], cfg["matcher"])
            if cfg["mutual"]: raw = mutual_filter(raw, knn(feats[j]["desc"], feats[i]["desc"], cfg["method"], cfg["matcher"]))
            if raw_cache is not None: raw_cache[key] = raw
        good = ratio_filter(raw, cfg["ratio"])
        a, b = to_points(good, feats[i]["pts"], feats[j]["pts"])
        mask, _ = verify(a, b, cfg["model"], cfg["ransac_thresh"], method=cfg["ransac"])
        return dict(img1=i, img2=j, raw=len(raw), filtered=len(good), inliers=int(mask.sum()),
                    inlier_ratio=float(mask.mean()) if len(mask) else 0.0)
    with ThreadPoolExecutor(cfg["workers"]) as ex:
        rows = list(ex.map(one, itertools.combinations(names, 2)))
    return pd.DataFrame(rows)

def predict_from_pairs(pairs, names, cfg):
    pin = {(r.img1, r.img2): r.inliers for r in pairs.itertuples()}
    if cfg["clustering"] == "louvain":
        labels, G = cluster_louvain(names, pin, cfg["outlier_min_inliers"], cfg["noise_floor"],
                                    cfg["resolution"], cfg["min_cluster"], cfg["seed"])
    else:
        G = build_graph(names, pin, cfg["min_inliers"])
        labels = cluster(G, cfg["min_degree"], cfg["min_cluster"])
    return pd.DataFrame(dict(image_id=names, predicted_scene=[labels[n] for n in names])), G

def run(folder, **over):
    cfg = {**DEFAULTS, **over}; t = time.time()
    names = list_images(folder)
    feats = extract_all(folder, names, cfg)
    pairs = match_all(feats, names, cfg)
    pred, G = predict_from_pairs(pairs, names, cfg)
    print(f"[{cfg['method']}] {len(names)} images, {len(pairs)} pairs, "
          f"{G.number_of_edges()} edges, {time.time()-t:.1f}s")
    return pred, pairs, feats, G, cfg
