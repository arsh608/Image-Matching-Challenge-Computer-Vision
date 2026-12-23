"""Default configuration. Every value can be overridden from the command line."""
DEFAULTS = dict(
    method="sift",        # local features: "sift" or "orb"
    rootsift=True,        # RootSIFT descriptor normalisation (SIFT only)
    n_features=2000,      # max keypoints per image
    max_side=1024,        # images are resized so the longer side is at most this (speed)
    matcher="bf",         # "bf" (BFMatcher, exact) or "flann" (approximate KD-tree / LSH)
    mutual=False,         # mutual nearest-neighbour check ("both" in Jin et al. 2021)
    ratio=0.75,           # Lowe's ratio-test threshold
    model="F",            # geometric model for verification: "F" (fundamental) or "H" (homography)
    ransac="ransac",      # "ransac" (classic) or "magsac" (MAGSAC++, Jin et al. 2021 recommend)
    ransac_thresh=2.0,    # RANSAC reprojection / epipolar threshold in pixels
    clustering="louvain",  # "cc" = connected components (baseline) or "louvain" (improved)
    min_inliers=30,       # cc: an edge is added between two images if they share >= this many inliers
    min_degree=1,         # images with fewer verified links are OUTLIER
    min_cluster=3,        # clusters smaller than this are OUTLIER
    outlier_min_inliers=16,  # louvain: OUTLIER if best match to any image has fewer inliers
    noise_floor=12,       # louvain: chance-level inlier count subtracted from edge weights
    resolution=0.7,       # louvain: community resolution (higher -> more, smaller scenes)
    blur_sigma=0.0,       # Gaussian blur applied before extraction (research track: image blur)
    motion_blur=0,        # horizontal motion-blur kernel length in px (0 = off)
    workers=8,            # parallel threads for pair matching
    seed=0,
)
