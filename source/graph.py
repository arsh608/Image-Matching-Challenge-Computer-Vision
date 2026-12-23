"""Image-similarity graph, scene clustering (connected components) and outlier rule."""
import networkx as nx

def build_graph(names, pair_inliers, min_inliers=30):
    """Nodes = images; edge (i, j) if verified inliers >= min_inliers; weight = inlier count."""
    G = nx.Graph(); G.add_nodes_from(names)
    for (i, j), n in pair_inliers.items():
        if n >= min_inliers: G.add_edge(i, j, weight=n)
    return G

def cluster(G, min_degree=1, min_cluster=3):
    """Connected components -> scenes. Rule for OUTLIER: degree < min_degree
    (no reliable link to any image) or the image's component has < min_cluster images."""
    labels, k = {}, 0
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    for comp in comps:
        good = [v for v in comp if G.degree(v) >= min_degree]
        if len(good) < min_cluster:
            for v in comp: labels[v] = "OUTLIER"
            continue
        k += 1
        for v in comp: labels[v] = f"scene_{k}" if G.degree(v) >= min_degree else "OUTLIER"
    return labels

def cluster_louvain(names, pair_inliers, outlier_min_inliers=16, noise_floor=12, resolution=0.7, min_cluster=3, seed=0):
    """Improved clustering (our practical improvement over plain connected components).
    1) Outlier rule: an image whose best verified match to ANY other image has < outlier_min_inliers
       inliers does not reliably match any scene -> OUTLIER.
    2) Remaining images: weighted graph with weight = inliers - noise_floor (random image pairs give
       ~10 RANSAC inliers by chance, so only the excess above that floor is evidence), then Louvain
       community detection. Unlike connected components, a single false edge cannot merge two scenes.
    3) Communities smaller than min_cluster -> OUTLIER."""
    best = {n: 0 for n in names}
    for (i, j), n in pair_inliers.items(): best[i] = max(best[i], n); best[j] = max(best[j], n)
    keep = [n for n in names if best[n] >= outlier_min_inliers]
    G = nx.Graph(); G.add_nodes_from(keep)
    for (i, j), n in pair_inliers.items():
        if i in G and j in G and n > noise_floor: G.add_edge(i, j, weight=n - noise_floor)
    labels, k = {n: "OUTLIER" for n in names}, 0
    for c in sorted(nx.community.louvain_communities(G, weight="weight", resolution=resolution, seed=seed), key=len, reverse=True):
        if len(c) >= min_cluster:
            k += 1
            for v in c: labels[v] = f"scene_{k}"
    return labels, G
