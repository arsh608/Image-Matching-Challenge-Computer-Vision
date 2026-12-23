"""Build the CampusVision development and holdout sets from the Kaggle IMC 2025 training data.

Images get neutral names (img_0001.png ...); labels live only in the manifest CSV.
Usage: python source/prepare_dataset.py --labels ../data/imc/train_labels.csv --out data
Requires the Kaggle CLI (`pip install kaggle`) with an API token configured.
"""
import argparse, os, shutil, subprocess, sys, tempfile
import pandas as pd

# (kaggle dataset, kaggle scene, our scene label, number of images, is_outlier)
DEV = [("imc2023_haiper", "bike", "scene_1", 15, False),
       ("imc2023_haiper", "chairs", "scene_2", 16, False),
       ("imc2023_haiper", "fountain", "scene_3", 20, False),
       ("imc2023_heritage", "outliers", "OUTLIER", 14, True)]
HOLDOUT = [("imc2023_theather_imc2024_church", "church", "scene_A", 15, False),
           ("imc2023_theather_imc2024_church", "kyiv-puppet-theater", "scene_B", 15, False),
           ("imc2024_lizard_pond", "lizard", "scene_C", 15, False),
           ("imc2024_lizard_pond", "outliers", "OUTLIER", 12, True)]
COMP = "image-matching-challenge-2025-ongoing"

_API = None
def fetch(dataset, image, dst):
    global _API
    if _API is None:
        from kaggle.api.kaggle_api_extended import KaggleApi
        _API = KaggleApi(); _API.authenticate()
    tmp = tempfile.mkdtemp()
    _API.competition_download_file(COMP, f"train/{dataset}/{image}", path=tmp, quiet=True)
    f = [os.path.join(r, x) for r, _, fs in os.walk(tmp) for x in fs][0]
    if f.endswith(".zip"):
        import zipfile; zipfile.ZipFile(f).extractall(tmp); os.remove(f)
        f = [os.path.join(r, x) for r, _, fs in os.walk(tmp) for x in fs][0]
    shutil.move(f, dst); shutil.rmtree(tmp, ignore_errors=True)

def overlap_sample(sel, n, seed=0):
    """Pick n images that view the scene from nearby positions/directions (like walking around one
    building), so that neighbouring photos share visual content as the brief requires. Uses the
    ground-truth poses only to BUILD the dataset; the pipeline never sees them."""
    import numpy as np
    R = np.stack([np.array(list(map(float, r.split(";")))).reshape(3, 3) for r in sel.rotation_matrix])
    t = np.stack([np.array(list(map(float, x.split(";")))) for x in sel.translation_vector])
    C = -np.einsum("nji,nj->ni", R, t); D = R[:, 2, :]          # camera centres and viewing directions
    scale = np.median(np.linalg.norm(C - np.median(C, 0), axis=1)) + 1e-9
    seed_i = np.random.default_rng(seed).integers(len(sel))
    d = np.linalg.norm(C - C[seed_i], axis=1) / scale + (1 - D @ D[seed_i])
    return sel.iloc[np.argsort(d)[:n]]

def build(spec, labels, out, name, seed=0, overlap=False):
    img_dir = os.path.join(out, name, "images"); os.makedirs(img_dir, exist_ok=True)
    rows, k, jobs = [], 1, []
    for ds, sc, lab, n, outl in spec:
        sel = labels[(labels.dataset == ds) & (labels.scene == sc)]
        if overlap and not outl and sel.rotation_matrix.notna().all(): sel = overlap_sample(sel, n, seed)
        else: sel = sel.sample(frac=1, random_state=seed).head(n)
        for r in sel.itertuples():
            iid = f"img_{k:04d}{os.path.splitext(r.image)[1]}"; k += 1
            dst = os.path.join(img_dir, iid)
            if not os.path.exists(dst): jobs.append((ds, r.image, dst))
            rows.append(dict(image_id=iid, scene=lab, is_outlier=int(outl),
                             source=f"IMC2025 train/{ds}/{r.image}",
                             capture_notes=f"Kaggle IMC2025 '{ds}/{sc}'", transformation="none"))
    from concurrent.futures import ThreadPoolExecutor
    if jobs: fetch(*jobs[0]); jobs = jobs[1:]  # authenticate once before threading
    with ThreadPoolExecutor(8) as ex: list(ex.map(lambda j: fetch(*j), jobs))
    m = pd.DataFrame(rows).sample(frac=1, random_state=seed)  # shuffle: order carries no label
    m.to_csv(os.path.join(out, name, "manifest.csv"), index=False)
    print(name, len(m), "images ->", img_dir)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--labels", required=True); ap.add_argument("--out", default="data")
    a = ap.parse_args(); L = pd.read_csv(a.labels)
    build(DEV, L, a.out, "dev")
    build(HOLDOUT, L, a.out, "holdout", overlap=True)  # landmark scenes have 65-100 photos spread widely
