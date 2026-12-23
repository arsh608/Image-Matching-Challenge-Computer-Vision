"""Sparse 3D reconstruction of one scene with COLMAP (via pycolmap).
Stages: SIFT feature extraction -> exhaustive matching + geometric verification ->
incremental SfM (initial pair, image registration by PnP, triangulation, bundle adjustment).
Example: python source/reconstruct.py --images data/dev/images --manifest data/dev/manifest.csv --scene scene_3 --out results/reconstruction"""
import argparse, os, shutil, json
import numpy as np, pandas as pd, pycolmap, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

def centre(img):
    try: return np.asarray(img.projection_center())
    except AttributeError:
        T = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
        R = T.rotation.matrix(); return -R.T @ T.translation

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--scene", default="scene_3"); ap.add_argument("--out", default="results/reconstruction")
    ap.add_argument("--use_predicted", default="", help="optional predictions CSV: reconstruct a predicted cluster instead")
    a = ap.parse_args()
    if a.use_predicted:
        P = pd.read_csv(a.use_predicted); sel = P[P.predicted_scene == a.scene].image_id.tolist()
    else:
        M = pd.read_csv(a.manifest); sel = M[M.scene == a.scene].image_id.tolist()
    work = os.path.abspath(a.out); img_dir = os.path.join(work, "images")
    shutil.rmtree(work, ignore_errors=True); os.makedirs(img_dir)
    for n in sel: shutil.copy(os.path.join(a.images, n), img_dir)
    db = os.path.join(work, "database.db"); sparse = os.path.join(work, "sparse"); os.makedirs(sparse)
    pycolmap.extract_features(db, img_dir)
    pycolmap.match_exhaustive(db)
    recs = pycolmap.incremental_mapping(db, img_dir, sparse)
    if not recs: raise SystemExit("reconstruction failed")
    rec = max(recs.values(), key=lambda r: r.num_reg_images())
    rec.write(sparse); rec.export_PLY(os.path.join(work, "sparse_points.ply"))
    errs = [p.error for p in rec.points3D.values()]; tl = [p.track.length() for p in rec.points3D.values()]
    stats = dict(scene=a.scene, input_images=len(sel), registered_images=rec.num_reg_images(),
                 registration_rate=round(rec.num_reg_images() / len(sel), 3), points3D=rec.num_points3D(),
                 mean_reprojection_error_px=round(float(np.mean(errs)), 3), median_reprojection_error_px=round(float(np.median(errs)), 3),
                 mean_track_length=round(float(np.mean(tl)), 2), num_models=len(recs))
    json.dump(stats, open(os.path.join(work, "reconstruction_summary.json"), "w"), indent=2); print(stats)
    xyz = np.array([p.xyz for p in rec.points3D.values()]); C = np.array([centre(im) for im in rec.images.values()])
    lo, hi = np.percentile(xyz, 2, 0), np.percentile(xyz, 98, 0); keep = np.all((xyz > lo) & (xyz < hi), 1)
    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(121, projection="3d"); ax.scatter(*xyz[keep].T, s=0.3, c="gray"); ax.scatter(*C.T, c="red", s=25, label="cameras")
    ax.set_title(f"{a.scene}: {stats['points3D']} points, {stats['registered_images']}/{len(sel)} cameras"); ax.legend()
    ax2 = fig.add_subplot(122); ax2.hist(errs, bins=50, range=(0, 4)); ax2.set_xlabel("reprojection error (px)"); ax2.set_title(f"mean {stats['mean_reprojection_error_px']} px")
    plt.tight_layout(); plt.savefig(os.path.join(work, "reconstruction.png"), dpi=110); plt.close()
    shutil.rmtree(img_dir)  # images are already in the dataset folder
