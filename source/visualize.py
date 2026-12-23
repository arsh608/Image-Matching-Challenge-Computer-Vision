"""Figures required by the brief: keypoints, raw vs ratio-filtered matches, RANSAC inliers/outliers,
H vs F comparison, similarity graph and cluster assignments.
Example: python source/visualize.py --images data/dev/images --manifest data/dev/manifest.csv --out results"""
import argparse, os, itertools
import cv2, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, networkx as nx
from features import load_gray, extract
from matching import knn, ratio_filter, to_points
from geometry import verify
from config import DEFAULTS

def draw_kp(img, pts, title, path):
    plt.figure(figsize=(6, 4.5)); plt.imshow(img, cmap="gray"); plt.scatter(pts[:, 0], pts[:, 1], s=2, c="lime")
    plt.title(title); plt.axis("off"); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()

def draw_matches(i1, i2, a, b, mask, title, path, max_n=300):
    h = max(i1.shape[0], i2.shape[0]); canvas = np.zeros((h, i1.shape[1] + i2.shape[1]), np.uint8)
    canvas[:i1.shape[0], :i1.shape[1]] = i1; canvas[:i2.shape[0], i1.shape[1]:] = i2
    plt.figure(figsize=(11, 4.5)); plt.imshow(canvas, cmap="gray")
    idx = np.random.default_rng(0).permutation(len(a))[:max_n]
    for k in idx:
        c = "lime" if mask is None or mask[k] else "red"
        plt.plot([a[k, 0], b[k, 0] + i1.shape[1]], [a[k, 1], b[k, 1]], c, lw=0.5)
    plt.title(title); plt.axis("off"); plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()

def pick_pairs(pairs, manifest):
    """Representative pairs from a pipeline run: best and worst same-scene pair (success / failure),
    strongest different-scene pair and strongest scene-outlier pair (possible false positives)."""
    s = manifest.set_index("image_id").scene; p = pairs.copy()
    p["s1"], p["s2"] = p.img1.map(s), p.img2.map(s)
    same = p[(p.s1 == p.s2) & (p.s1 != "OUTLIER")]; diff = p[(p.s1 != p.s2) & (p.s1 != "OUTLIER") & (p.s2 != "OUTLIER")]
    outl = p[(p.s1 == "OUTLIER") ^ (p.s2 == "OUTLIER")]
    g = lambda d: tuple(d.iloc[0][["img1", "img2"]])
    return dict(success_same_scene=g(same.sort_values("inliers", ascending=False)),
                failure_same_scene=g(same.sort_values("inliers")),
                different_scene=g(diff.sort_values("inliers", ascending=False)),
                outlier=g(outl.sort_values("inliers", ascending=False)))

def pair_figures(folder, manifest, out, cfg, pairs):
    os.makedirs(f"{out}/matching_examples", exist_ok=True)
    rows = []
    for tag, (x, y) in pick_pairs(pairs, manifest).items():
        I = {n: load_gray(os.path.join(folder, n), cfg["max_side"]) for n in (x, y)}
        for meth in ("sift", "orb"):
            F = {n: extract(I[n], meth, cfg["n_features"], cfg["rootsift"]) for n in (x, y)}
            if tag == "success_same_scene":
                for n in (x, y): draw_kp(I[n], F[n][1], f"{meth.upper()}: {len(F[n][1])} keypoints ({n})",
                                         f"{out}/matching_examples/keypoints_{meth}_{os.path.splitext(n)[0]}.png")
            raw = knn(F[x][2], F[y][2], meth, cfg["matcher"]); good = ratio_filter(raw, cfg["ratio"])
            ra, rb = to_points([p[0] for p in raw], F[x][1], F[y][1]); a, b = to_points(good, F[x][1], F[y][1])
            draw_matches(I[x], I[y], ra, rb, None, f"{meth.upper()} raw matches: {len(raw)}",
                         f"{out}/matching_examples/{tag}_{meth}_1raw.png")
            draw_matches(I[x], I[y], a, b, None, f"{meth.upper()} after ratio test ({cfg['ratio']}): {len(good)}",
                         f"{out}/matching_examples/{tag}_{meth}_2ratio.png")
            for model in ("F", "H"):
                mask, _ = verify(a, b, model, cfg["ransac_thresh"])
                draw_matches(I[x], I[y], a, b, mask, f"{meth.upper()} RANSAC-{model}: {int(mask.sum())} inliers (green) / "
                             f"{int((~mask).sum())} outliers (red)", f"{out}/matching_examples/{tag}_{meth}_3ransac{model}.png")
                rows.append(dict(case=tag, pair=f"{x}-{y}", method=meth, raw=len(raw), ratio_kept=len(good),
                                 model=model, inliers=int(mask.sum()), inlier_ratio=round(float(mask.mean()) if len(mask) else 0, 3)))
    pd.DataFrame(rows).to_csv(f"{out}/experiment_tables/pair_examples_H_vs_F.csv", index=False)

def graph_figure(G, pred, manifest, path):
    gt = manifest.set_index("image_id").scene; pr = pred.set_index("image_id").predicted_scene
    cols = {s: plt.cm.tab10(k) for k, s in enumerate(sorted(gt.unique()))}
    pos = nx.spring_layout(G, seed=1, weight="weight", k=0.35)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    for a_, lab, t in ((ax[0], gt, "ground-truth scenes"), (ax[1], pr, "predicted clusters")):
        keys = sorted(lab.unique()); cm = {s: plt.cm.tab10(k) for k, s in enumerate(keys)}
        nx.draw_networkx_edges(G, pos, ax=a_, alpha=0.2)
        nx.draw_networkx_nodes(G, pos, ax=a_, node_size=60, node_color=[cm[lab[n]] for n in G.nodes])
        for s in keys: a_.scatter([], [], color=cm[s], label=s)
        a_.legend(fontsize=7); a_.set_title(f"Similarity graph coloured by {t}"); a_.axis("off")
    plt.tight_layout(); plt.savefig(path, dpi=110); plt.close()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", default="results")
    a = ap.parse_args(); os.makedirs(f"{a.out}/experiment_tables", exist_ok=True); os.makedirs(f"{a.out}/clustering_graph", exist_ok=True)
    M = pd.read_csv(a.manifest)
    from pipeline import run
    pred, pairs, feats, G, cfg = run(a.images)
    pair_figures(a.images, M, a.out, DEFAULTS, pairs)
    pred.to_csv(f"{a.out}/clustering_graph/cluster_assignments.csv", index=False)
    # display graph: every image is a node; edges = pairs with >= outlier_min_inliers verified inliers
    GD = nx.Graph(); GD.add_nodes_from(pred.image_id)
    for r in pairs.itertuples():
        if r.inliers >= cfg["outlier_min_inliers"]: GD.add_edge(r.img1, r.img2, weight=r.inliers)
    graph_figure(GD, pred, M, f"{a.out}/clustering_graph/similarity_graph.png")
    pairs.to_csv(f"{a.out}/clustering_graph/pair_inliers.csv", index=False)
    print("figures saved to", a.out)
