# Image Matching Challenge: Scene Clustering and 3D Reconstruction

Given a folder of unordered, unlabelled photos, work out which ones show the same scene, reject the ones that belong to none, and recover the camera positions in 3D.

This repository contains two solutions to that problem, built on data from the [Kaggle Image Matching Challenge 2025](https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing):

| | Approach | Hardware | Result |
|---|---|---|---|
| **1. Classical pipeline** ([`source/`](source)) | SIFT/ORB, RANSAC, similarity graph, Louvain clustering, COLMAP | Laptop CPU | ARI 0.75, outlier F1 0.93 on our development set |
| **2. Deep pipeline** ([`kaggle/`](kaggle)) | DINOv2, ALIKED, FlexGlue, COLMAP | Kaggle T4 GPU | **69.42** on the Kaggle leaderboard |

![RANSAC inlier matches between two photos of the same scene](results/matching_examples/success_same_scene_sift_3ransacF.png)

*Matches that survive RANSAC between two photos of the same scene.*

## Contents

- [Classical pipeline](#1-classical-pipeline)
- [Deep pipeline for Kaggle](#2-deep-pipeline-for-kaggle)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Team](#team) and [references](#references)

## 1. Classical pipeline

```mermaid
flowchart LR
    A[Unordered photos] --> B[RootSIFT or ORB<br/>keypoints]
    B --> C[kNN matching +<br/>ratio test]
    C --> D[RANSAC<br/>F or H]
    D --> E[Similarity graph<br/>edge = inlier count]
    E --> F[Outlier rule +<br/>Louvain clustering]
    F --> G[COLMAP<br/>3D reconstruction]
```

The step that mattered most was turning the graph into clusters. Unrelated photos still share about 10 matches by chance, and one such link is enough for connected components to merge two scenes. So we:

- subtract a noise floor of 12 inliers from every edge;
- mark an image as an outlier if its best match has fewer than 16 inliers;
- use Louvain communities instead of connected components.

### Results

| Configuration | Dev ARI | Dev outlier F1 | Holdout ARI | Holdout outlier F1 |
|---|---|---|---|---|
| Baseline: SIFT + connected components | 0.592 | 0.651 | 0.195 | 0.632 |
| **Final: RootSIFT + outlier rule + Louvain** | **0.752** | **0.933** | **0.273** | 0.615 |

ARI (Adjusted Rand Index) measures how well the predicted clusters match the true scenes; 1 is perfect and 0 is chance level. The holdout set is much harder, for the reasons given under [Limitations](#limitations).

![Similarity graph, true scenes on the left and predicted clusters on the right](results/clustering_graph/similarity_graph.png)

*Development set: true scenes (left) and predicted clusters (right). Colours are assigned separately in each plot. The one densely linked scene was split in two.*

**3D reconstruction** of the fountain scene registered 20 of 20 photos and produced 5,165 points, with a mean reprojection error of 0.61 px.

![Sparse 3D reconstruction and reprojection error histogram](results/reconstruction/reconstruction.png)

**Effect of blur.** Mild Gaussian blur (sigma 1.5) slightly helped SIFT. At sigma 5, SIFT lost 84% of its keypoints and clustering collapsed.

![Effect of blur on clustering](results/experiment_tables/TRACK_blur.png)

All parameter sweeps are in [`results/experiment_tables/`](results/experiment_tables).

### Run it

Tested with Python 3.13 on Windows 11. No GPU is needed.

```bash
git clone https://github.com/arsh608/Image-Matching-Challenge-Computer-Vision.git
cd Image-Matching-Challenge-Computer-Vision
pip install -r requirements.txt
```

**On your own photos:**

```bash
python source/predict.py --images path/to/photos --out predictions.csv
```

The output has one row per image: `image_id,predicted_scene`, with `OUTLIER` for rejected images.

**To reproduce our results**, first rebuild the dataset. The competition images are not included here. You need a [Kaggle API token](https://www.kaggle.com/docs/api), and you must have joined the competition to download its data.

```bash
kaggle competitions download image-matching-challenge-2025-ongoing -f train_labels.csv
python source/prepare_dataset.py --labels train_labels.csv --out data
```

If Kaggle delivers `train_labels.csv` as a zip file, unzip it first. Then run:

```bash
# predict and score
python source/predict.py  --images data/dev/images --out results/dev_predictions.csv
python source/evaluate.py --pred results/dev_predictions.csv --manifest data/dev/manifest.csv

# figures, parameter sweeps and 3D reconstruction
python source/visualize.py   --images data/dev/images --manifest data/dev/manifest.csv --out results
python source/experiments.py --images data/dev/images --manifest data/dev/manifest.csv --out results
python source/reconstruct.py --images data/dev/images --manifest data/dev/manifest.csv --scene scene_3 --out results/reconstruction
```

Every default in [`source/config.py`](source/config.py) can be changed on the command line, for example:

```bash
python source/predict.py --images data/dev/images --method orb --ratio 0.8 --out orb.csv
```

### Dataset

| Split | Scenes | Outliers | Total |
|---|---|---|---|
| `dev` | bike (15), chairs (16), fountain (20) | 14 | 65 |
| `holdout` | church (15), Kyiv puppet theatre (15), lizard (15) | 12 | 57 |

Images are renamed to neutral names such as `img_0001.png`. The scene labels exist only in the manifest files, and the pipeline never reads them when predicting.

## 2. Deep pipeline for Kaggle

The Kaggle challenge scores both clustering and camera pose accuracy on a hidden test set, with a 9-hour limit per run.

```mermaid
flowchart LR
    A[Photos] --> B[DINOv2<br/>nearest 60 images]
    B --> C[ALIKED<br/>10k keypoints]
    C --> D[FlexGlue<br/>matches + covisibility]
    D --> E{Covisibility<br/>at least 0.9?}
    E -- yes --> F[COLMAP<br/>clusters + poses]
    E -- no --> G[Drop pair]
```

[FlexGlue](https://github.com/cvg/FlexGlue) predicts how likely two images are to show the same place, as well as matching them. Dropping unlikely pairs before COLMAP stops similar-looking landmarks from being merged into one model.

### Leaderboard results

| Submission | Score | Code |
|---|---|---|
| **FlexGlue + ALIKED, up to 60 neighbours** | **69.42** | [`kaggle/flexglue`](kaggle/flexglue) |
| FlexGlue + ALIKED, up to 30 neighbours | 65.92 | same script, `KNN0 = 30` |
| FlexGlue + SuperPoint + RoMa v2 refinement, 640 px | 61.68 | [`kaggle/flexglue_superpoint`](kaggle/flexglue_superpoint) |
| FlexGlue + ALIKED, up to 100 neighbours | 57.29 | same script, `KNN0 = 100` |
| 1st-place solution, reproduced from ns6464's public notebook | 54.04 | not included |
| 1st-place solution + our inlier gating | 53.89 | not included |
| ALIKED + LightGlue + our inlier gating | 27.21 | [`kaggle/lightglue_baseline`](kaggle/lightglue_baseline) |

- **More neighbours helped, up to a point.** Going from 30 to 60 added 3.5 points. The drop at 100 is probably our time guard skipping the last datasets to stay under 9 hours, but Kaggle does not show logs for the hidden run, so we could not confirm it.
- **Time guard.** The scripts compare fewer neighbours when time is short, so the neighbour counts above are upper limits.
- **The SuperPoint run is not a like-for-like comparison.** It also used a lower covisibility threshold (0.5) and fewer neighbours, because it is slower.

### Run it on Kaggle

Each folder holds a script and its `kernel-metadata.json`. Change the `id` fields, and the `flexglue-pack` entry under `kernel_sources`, to your own Kaggle username. Then:

```bash
# 1. pack the FlexGlue code and weights for offline use; wait for it to finish
kaggle kernels push -p kaggle/flexglue_pack
# 2. run the pipeline
kaggle kernels push -p kaggle/flexglue --accelerator NvidiaTeslaT4
```

Set `IS_TRAIN = True` in the script to score several settings on seven training datasets instead of writing a submission.

## Repository layout

```
source/                    classical pipeline
  config.py                default parameters
  features.py              SIFT / ORB extraction, controlled blur
  matching.py              kNN matching and ratio test
  geometry.py              RANSAC verification
  graph.py                 similarity graph, clustering, outlier rule
  pipeline.py              end-to-end pipeline
  predict.py               writes the prediction CSV
  evaluate.py              ARI and outlier precision / recall / F1
  visualize.py             matching and graph figures
  experiments.py           parameter sweeps and blur study
  reconstruct.py           COLMAP reconstruction
  prepare_dataset.py       rebuilds the dataset from Kaggle
kaggle/                    deep pipeline
  flexglue/                best submission (69.42)
  flexglue_superpoint/     SuperPoint + RoMa v2 variant
  flexglue_pack/           packs FlexGlue for offline use
  lightglue_baseline/      earlier LightGlue pipeline
data/                      manifests only; images are not included
results/                   predictions, figures, tables, point cloud
```

## Limitations

- **Wide baselines:** photos from opposite sides of an object share almost no visible surface, so they are linked only through the photos in between.
- **Low texture:** many holdout lizard photos have only 300 to 500 keypoints, and 11 of the 15 were rejected as outliers.
- **Repeated patterns:** the theatre's identical windows produce ambiguous matches.
- **Fixed thresholds:** the noise floor was tuned on the development set and depends on image size and keypoint count.

## Team

Computer Vision course project, FAST-NUCES Karachi:

- Arsh Al Aman (lead)
- Rao Ghulam Mohi Uddin
- Sheikh Naveed Azeemi

## References

- [Image Matching Challenge 2025](https://www.kaggle.com/competitions/image-matching-challenge-2025-ongoing): data and evaluation. Photos shown in the figures come from this dataset.
- [FlexGlue](https://github.com/cvg/FlexGlue), [LightGlue](https://github.com/cvg/LightGlue), [ALIKED](https://github.com/Shiaoming/ALIKED), [DINOv2](https://github.com/facebookresearch/dinov2), [RoMa v2](https://github.com/Parskatt/RoMaV2)
- [COLMAP](https://colmap.github.io/), [OpenCV](https://opencv.org/), [NetworkX](https://networkx.org/), [scikit-learn](https://scikit-learn.org/)
