# IMC 2025 - our pipeline with FlexGlue (Lindenberger et al. 2026) replacing LightGlue: ALIKED keypoints,
# FlexGlue sparse matching + covisibility-based pair rejection (visual disambiguation), then COLMAP.
#
# Previous version: Geometry-Aware Scene Partitioning (GASP) on top of ALIKED + LightGlue + COLMAP.
#
# Observation (from the B1 run log): B1's DINOv2 threshold shortlist matches ~78% of all pairs on PhotoTourism
# datasets, LightGlue returns >=25 spurious matches between *different* landmarks, and COLMAP glues all
# landmarks of a dataset into ONE model (e.g. pt_brandenburg_british_buckingham: 224/225 images, 1 cluster).
# The metric then caps clustering precision at ~1/3 and the merged poses are wrong.
#
# Our changes:
#   (1) kNN shortlist   : each image is matched only to its K most similar images (DINOv2) -> ~4x fewer pairs
#   (2) inlier gating   : an image pair links two images in SfM only if it has >= T geometrically verified
#                         inliers (COLMAP min_num_matches), so weak cross-scene bridges are cut and COLMAP
#                         reconstructs each scene as its own model (= our clusters)
#   (3) metric-aware PP : models with <= 4 images are sent to 'outliers' (they cannot score mAA, metric
#                         subtracts 3 cameras, but they can lower clustering precision)
#
# Train mode runs all ablation variants on shared features/matches and scores each with the official metric.

import os, sys, glob, subprocess, gc, shutil, sqlite3
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from time import time
from copy import deepcopy

IS_TRAIN = False
DATASETS = ["ETs", "stairs", "imc2023_haiper", "imc2023_theather_imc2024_church",
            "imc2024_dioscuri_baalshamin", "fbk_vineyard", "pt_brandenburg_british_buckingham"] if IS_TRAIN else None
FINAL = "c5"           # variant written to /kaggle/working/submission.csv
# variant -> (min FlexGlue covisibility score of a pair, COLMAP min_num_matches)
# paper (Lindenberger et al. 2026, Table 5 / Sec. 4.1): 10k keypoints, pair threshold t=0.9, decay 0.9, default COLMAP
ALL_VARIANTS = {"c9": (0.9, None), "c7": (0.7, None), "c5": (0.5, None), "c9_t50": (0.9, 50)}
FG_RESIZE = (640, 640)          # paper Table 2: higher resolution -> consistent gains
KP_TYPE = "superpoint"           # paper Table 9: SuperPoint 66.6 vs DaD 65.7 on IMC2025
REFINE = True                     # RoMa v2 refiner (paper Table 1/7)
FG_MIN_COVIS, FG_DECAY = 0.5, 0.9   # early exit below the lowest variant threshold
KNN = KNN0 = 30
BUDGET_S, HARD_S, SEC_PER_IMG = 7.0 * 3600, 7.75 * 3600, 20.0   # time guard (measured ~17 s/img at KNN 30)
DONE = set()
NUM_KP, RESIZE, MIN_MATCHES = 10000, 1024, 15
SIM_TH, MIN_PAIRS, EXH_IF_LESS = 0.3, 20, 20     # B1 shortlist (kept identical for the b1 variant)
TINY_MODEL = 4
B1_MAX_IMAGES = 100        # exact-B1 variant only on small datasets (B1 needs ~0.3 s/pair; dense on big sets)

def _find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]

PKG_DIR = _find("/kaggle/input/**/imc2024-packages-lightglue-rerun-kornia")
subprocess.run(f"pip install --no-index {PKG_DIR}/* --no-deps -q", shell=True, check=False)
os.makedirs("/root/.cache/torch/hub/checkpoints", exist_ok=True)
LG_W = _find("/kaggle/input/**/aliked_lightglue.pth")
for src, dst in [(_find("/kaggle/input/**/aliked-n16.pth"), "aliked-n16.pth"), (LG_W, "aliked_lightglue.pth"),
                 (LG_W, "aliked_lightglue_v0-1_arxiv-pth")]:
    shutil.copy(src, f"/root/.cache/torch/hub/checkpoints/{dst}")
DINO_DIR = os.path.dirname(_find("/kaggle/input/**/dinov2/**/base/**/config.json"))
FG_W = _find("/kaggle/input/**/flexglue.pth")
for f in ["romav2.0.1.pt", "superpoint_v1.pth"]:
    shutil.copy(os.path.join(os.path.dirname(FG_W), f), f"/root/.cache/torch/hub/checkpoints/{f}")
subprocess.run(f"pip install --no-index --no-deps {os.path.dirname(FG_W)}/*.whl -q", shell=True, check=True)

import numpy as np, h5py, pandas as pd, torch, torch.nn.functional as F
import kornia as K, kornia.feature as KF
from lightglue import ALIKED, SuperPoint
from flexglue import FlexGlue
from transformers import AutoImageProcessor, AutoModel
import pycolmap
sys.path.append(os.path.dirname(_find("/kaggle/input/**/imc25-utils/metric.py")))
from database import *
from h5_to_db import *
import metric

DATA_DIR = os.path.dirname(_find("/kaggle/input/**/train_thresholds.csv"))
device = K.utils.get_cuda_device_if_available(0)
print("data:", DATA_DIR, "| pycolmap", pycolmap.__version__, "|", device, flush=True)


def load_torch_image(fname, device=torch.device("cpu")):
    return K.io.load_image(fname, K.io.ImageLoadType.RGB32, device=device)[None, ...]

_dino = None
def dino_dist(fnames):
    global _dino
    if _dino is None:
        _dino = (AutoImageProcessor.from_pretrained(DINO_DIR), AutoModel.from_pretrained(DINO_DIR).eval().to(device))
    proc, model = _dino
    out = []
    for f in fnames:
        with torch.inference_mode():
            o = model(**proc(images=load_torch_image(f), return_tensors="pt", do_rescale=False).to(device))
            out.append(F.normalize(o.last_hidden_state[:, 1:].max(dim=1)[0], dim=1, p=2).cpu())
    d = torch.cat(out)
    return torch.cdist(d, d).numpy()

def pairs_b1(dm):
    n = len(dm)
    if n <= EXH_IF_LESS:
        return {(i, j) for i in range(n) for j in range(i + 1, n)}
    pairs = set()
    for i in range(n - 1):
        to = np.arange(n)[dm[i] <= SIM_TH]
        if len(to) < MIN_PAIRS:
            to = np.argsort(dm[i])[:MIN_PAIRS]
        pairs.update(tuple(sorted((i, int(j)))) for j in to if j != i)
    return pairs

def pairs_knn(dm):
    n = len(dm)
    if n <= EXH_IF_LESS:
        return {(i, j) for i in range(n) for j in range(i + 1, n)}
    pairs = set()
    for i in range(n):
        for j in np.argsort(dm[i])[1:KNN + 1]:
            pairs.add(tuple(sorted((i, int(j)))))
    return pairs


_fg = None
def extract_and_match(images, pairs):
    """ALIKED keypoints + FlexGlue sparse (mutual NN) matches; returns kp, matches, covisibility per pair."""
    global _fg
    if _fg is None:
        _fg = FlexGlue(weights=FG_W, describe_resize=FG_RESIZE, refine=REFINE, refine_resize=FG_RESIZE).eval().to(device)
    ext = (SuperPoint(max_num_keypoints=NUM_KP, detection_threshold=0.0005, resize=RESIZE) if KP_TYPE == "superpoint" else
           ALIKED(max_num_keypoints=NUM_KP, detection_threshold=0.01, resize=RESIZE)).eval().to(device, torch.float32)
    kp, feats = {}, {}
    for p in images:
        k = os.path.basename(p)
        img = load_torch_image(p, device=device)
        with torch.inference_mode():
            f = ext.extract(img)
            kp[k] = f["keypoints"].reshape(-1, 2).cpu().numpy()
            d = _fg.descriptor({"image": img}, resize=FG_RESIZE)
        # FlexGlue uses the corner origin (pixel centre at +0.5)
        feats[k] = {**d, "keypoints": torch.from_numpy(kp[k] + 0.5)[None].to(device)}
        if REFINE:
            feats[k]["image"] = img.cpu()
    del ext
    mt, cov = {}, {}
    for i, j in sorted(pairs):
        k1, k2 = os.path.basename(images[i]), os.path.basename(images[j])
        with torch.inference_mode():
            f1, f2 = feats[k1], feats[k2]
            if REFINE:
                f1, f2 = {**f1, "image": f1["image"].to(device)}, {**f2, "image": f2["image"].to(device)}
            pr = _fg.match(f1, f2, sparse=True, min_covisibility=FG_MIN_COVIS, early_stop_decay=FG_DECAY)
        m0 = pr["matches0"][0]
        v = m0 > -1
        idx = torch.stack([torch.where(v)[0], m0[v]], -1).cpu().numpy()
        cov[(i, j)] = float(pr["covisibility_score"].reshape(-1)[0])
        if len(idx) >= MIN_MATCHES:
            mt[(i, j)] = idx
    del feats; torch.cuda.empty_cache()
    return kp, mt, cov

def build_db(folder, images_dir, images, kp, mt, pairs):
    os.makedirs(folder, exist_ok=True)
    with h5py.File(f"{folder}/keypoints.h5", "w") as f:
        for k, v in kp.items():
            f[k] = v
    with h5py.File(f"{folder}/matches.h5", "w") as f:
        for (i, j), v in mt.items():
            if (i, j) in pairs:
                f.require_group(os.path.basename(images[i])).create_dataset(os.path.basename(images[j]), data=v)
    db_path = f"{folder}/colmap.db"
    db = COLMAPDatabase.connect(db_path); db.create_tables()
    f2id = add_keypoints(db, folder, images_dir, "", "simple-pinhole", False)
    add_matches(db, folder, f2id); db.commit(); db.close()
    pycolmap.match_exhaustive(db_path)     # geometric verification of the imported pairs
    return db_path

def inlier_stats(db_path):
    con = sqlite3.connect(db_path)
    rows = [r[0] for r in con.execute("SELECT rows FROM two_view_geometries WHERE rows > 0")]
    con.close()
    return np.array(rows) if rows else np.zeros(1)

def run_mapping(db_path, images_dir, out, min_inliers):
    os.makedirs(out, exist_ok=True)
    o = pycolmap.IncrementalPipelineOptions()
    o.min_model_size = 3
    o.max_num_models = 25
    if min_inliers is not None:
        o.min_num_matches = min_inliers      # inlier gating of the correspondence graph
    maps = pycolmap.incremental_mapping(database_path=db_path, image_path=images_dir, output_path=out, options=o)
    res = {}
    for mi, m in maps.items():
        for _, im in m.images.items():
            res[im.name] = (mi, deepcopy(im.cam_from_world.rotation.matrix()), deepcopy(im.cam_from_world.translation))
    return res

def postprocess(res):
    sizes = {}
    for v in res.values():
        sizes[v[0]] = sizes.get(v[0], 0) + 1
    return {k: v for k, v in res.items() if sizes[v[0]] > TINY_MODEL}

def summary(res):
    sizes = {}
    for v in res.values():
        sizes[v[0]] = sizes.get(v[0], 0) + 1
    return f"{len(res)} reg / {len(sizes)} models {sorted(sizes.values(), reverse=True)[:6]}"


csv_in = os.path.join(DATA_DIR, "train_labels.csv" if IS_TRAIN else "sample_submission.csv")
rows = pd.read_csv(csv_in)
MAP_VARIANTS = ALL_VARIANTS if IS_TRAIN else {FINAL.replace("_pp", ""): ALL_VARIANTS[FINAL.replace("_pp", "")]}
VARIANTS = list(MAP_VARIANTS) + [v + "_pp" for v in MAP_VARIANTS]
results = {v: {} for v in VARIANTS}
WORK = "/kaggle/working/result"
T0 = time()
for dataset, grp in rows.groupby("dataset", sort=False):
    if DATASETS and dataset not in DATASETS:
        continue
    images_dir = os.path.join(DATA_DIR, "train" if IS_TRAIN else "test", dataset)
    images = [os.path.join(images_dir, f) for f in grp.image]
    el = time() - T0
    if el > HARD_S:
        DONE.add(dataset)
        print(f"### [{el:.0f}s] {dataset}: SKIPPED (time guard)", flush=True); continue
    rem = sum(len(g) for d, g in rows.groupby("dataset", sort=False) if d not in results[FINAL.replace("_pp", "")] and d not in DONE)
    KNN = int(np.clip(KNN0 * (BUDGET_S - el) / max(rem * SEC_PER_IMG, 1), 5, KNN0))   # adapt pairs to time left
    DONE.add(dataset)
    wd = os.path.join(WORK, dataset)
    t0 = time(); log = [f"knn {KNN}"]
    try:
        dm = dino_dist(images) if len(images) > EXH_IF_LESS else np.zeros((len(images),) * 2)
        allp = pairs_knn(dm)
        t = time(); kp, mt, cov = extract_and_match(images, allp); log.append(f"match {len(allp)} pairs {time()-t:.0f}s")
        cv = np.array(list(cov.values()) or [0.0])
        log.append(f"covis p10/p50/p90={np.percentile(cv,10):.2f}/{np.percentile(cv,50):.2f}/{np.percentile(cv,90):.2f}")
        dbs = {}
        for c in sorted({c for c, _ in MAP_VARIANTS.values()}):
            pr = {p for p in allp if cov.get(p, 0) >= c}
            t = time(); dbs[c] = build_db(f"{wd}/c{c}", images_dir, images, kp, mt, pr)
            inl = inlier_stats(dbs[c])
            log.append(f"[c{c}] {len(pr)} pairs, inliers p10/p50/p90={np.percentile(inl,10):.0f}/"
                       f"{np.percentile(inl,50):.0f}/{np.percentile(inl,90):.0f} verify {time()-t:.0f}s")
        t = time()
        with ProcessPoolExecutor(max_workers=len(MAP_VARIANTS), mp_context=mp.get_context("fork")) as ex:
            futs = {v: ex.submit(run_mapping, dbs[c], images_dir, f"{wd}/rec_{v}", thr) for v, (c, thr) in MAP_VARIANTS.items()}
            for v, fu in futs.items():
                r = fu.result()
                results[v][dataset] = r; results[v + "_pp"][dataset] = postprocess(r)
                log.append(f"[{v}] {summary(r)}")
        log.append(f"mapping(parallel) {time()-t:.0f}s")
        print(f"### [{time()-T0:.0f}s] {dataset} ({len(images)} imgs) | " + " | ".join(log) + f" | total {time()-t0:.0f}s", flush=True)
    except Exception as e:
        print(f"### [{time()-T0:.0f}s] {dataset}: FAILED {e!r}", flush=True)
    shutil.rmtree(wd, ignore_errors=True)
    gc.collect(); torch.cuda.empty_cache()
print(f"Total time {time()-T0:.0f}s", flush=True)

a2s = lambda a: ";".join(f"{x:.09f}" for x in a)
def write_csv(variant, path):
    with open(path, "w") as f:
        f.write(("" if IS_TRAIN else "image_id,") + "dataset,scene,image,rotation_matrix,translation_vector\n")
        for _, r in rows.iterrows():
            if IS_TRAIN and DATASETS and r.dataset not in DATASETS:
                continue
            v = results[variant].get(r.dataset, {}).get(r.image)
            c, R, T = ("outliers", ";".join(["nan"] * 9), ";".join(["nan"] * 3)) if v is None else \
                      (f"cluster{v[0]}", a2s(v[1].flatten()), a2s(v[2]))
            f.write(("" if IS_TRAIN else f"{r.image_id},") + f"{r.dataset},{c},{r.image},{R},{T}\n")

os.makedirs("/kaggle/working/variants", exist_ok=True)
for v in VARIANTS:
    write_csv(v, f"/kaggle/working/variants/{v}.csv")
shutil.copy(f"/kaggle/working/variants/{FINAL if FINAL in VARIANTS else VARIANTS[-1]}.csv", "/kaggle/working/submission.csv")

if IS_TRAIN:
    gt = os.path.join(DATA_DIR, "train_labels.csv")
    if DATASETS:
        g = pd.read_csv(gt); g[g.dataset.isin(DATASETS)].to_csv("/kaggle/working/gt_subset.csv", index=False)
        gt = "/kaggle/working/gt_subset.csv"
    table = []
    for v in [x for x in VARIANTS if not x.startswith("b1")]:
        print(f"\n===== {v} =====", flush=True)
        try:
            final, _ = metric.score(gt_csv=gt, user_csv=f"/kaggle/working/variants/{v}.csv",
                                    thresholds_csv=os.path.join(DATA_DIR, "train_thresholds.csv"),
                                    mask_csv=None, inl_cf=0, strict_cf=-1, verbose=True)
            table.append((v, final[0]))
        except Exception as e:
            print("scoring failed", e)
    print("\n===== ABLATION (train subset) =====")
    for v, s in table:
        print(f"{v:14s} {s:6.2f}")
