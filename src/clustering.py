"""
Machine Learning Assignment 2: Clustering of ECG heartbeat signals
Dataset : shayanfazeli/heartbeat (Kaggle) -> data/mitbih_train.csv
          Each row = 187 ECG samples + 1 label column (0-4)
Labels  : 0=N (Normal), 1=S (Supraventricular), 2=V (Ventricular),
          3=F (Fusion), 4=Q (Unknown)

Run from the project root:
    python src/clustering.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    davies_bouldin_score,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ======================================================================
# Configuration
# ======================================================================
RANDOM_STATE = 42
SAMPLE_SIZE = 10_000
N_CLUSTERS = 5
K_RANGE = range(2, 11)
SILHOUETTE_SAMPLE = 5_000
PCA_COMPONENTS = 10
DBSCAN_MIN_SAMPLES = 10
SHOW_PLOTS = True

CLASSES = [0, 1, 2, 3, 4]
CLASS_NAMES = {0: "N", 1: "S", 2: "V", 3: "F", 4: "Q"}

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "mitbih_train.csv"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


# ======================================================================
# 1. 
# ======================================================================
def load_data(path, sample_size=None, seed=RANDOM_STATE):
    print(f"Loading {path.name} ...")
    df = pd.read_csv(path, header=None)
    print(f"Raw shape: {df.shape}")

    X = df.iloc[:, :-1].to_numpy(dtype=float)
    y = df.iloc[:, -1].to_numpy().astype(int)

    if sample_size is not None and sample_size < len(y):
        X, _, y, _ = train_test_split(
            X, y, train_size=sample_size, stratify=y, random_state=seed
        )
        print(f"Using stratified sample of {len(y)} rows")
    return X, y


def preprocess(X):
    # Fill missing values with the column mean (this dataset normally has none)
    n_missing = int(np.isnan(X).sum())
    if n_missing:
        X = np.where(np.isnan(X), np.nanmean(X, axis=0), X)
    print(f"Missing values filled: {n_missing}")

    # Standardize: distance-based clustering is sensitive to feature scale
    X_scaled = StandardScaler().fit_transform(X)
    return X, X_scaled


# ======================================================================
# 2. 
# ======================================================================
def save_fig(filename):
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  saved -> {path.relative_to(ROOT)}")


def map_clusters_to_labels(cluster_labels, y_true):
    """Match each cluster to the true class that fits it best (Hungarian algorithm).
    Unmatched clusters and noise (-1) receive label -1, which counts as wrong."""
    clusters = np.unique(cluster_labels[cluster_labels != -1])
    if len(clusters) == 0:
        return np.full(len(y_true), -1)

    contingency = np.zeros((len(clusters), len(CLASSES)), dtype=int)
    for i, c in enumerate(clusters):
        for j, k in enumerate(CLASSES):
            contingency[i, j] = np.sum((cluster_labels == c) & (y_true == k))

    rows, cols = linear_sum_assignment(-contingency)  # maximize total matches
    mapping = {clusters[r]: CLASSES[c] for r, c in zip(rows, cols)}
    return np.array([mapping.get(c, -1) for c in cluster_labels])


def purity_score(cluster_labels, y_true):
    """Share of points that belong to the majority true class of their cluster."""
    mask = cluster_labels != -1
    if mask.sum() == 0:
        return np.nan
    total = 0
    for c in np.unique(cluster_labels[mask]):
        counts = np.bincount(y_true[cluster_labels == c], minlength=len(CLASSES))
        total += counts.max()
    return total / mask.sum()


def evaluate(name, X_space, labels, y_true):
    """X_space is the feature space the algorithm clustered in."""
    valid = labels != -1
    n_clusters = len(np.unique(labels[valid]))
    noise_pct = 100 * np.mean(~valid)

    # Internal metrics: do not use labels, computed on non-noise points only
    if n_clusters >= 2:
        sil = silhouette_score(
            X_space[valid], labels[valid],
            sample_size=min(SILHOUETTE_SAMPLE, valid.sum()),
            random_state=RANDOM_STATE,
        )
        dbi = davies_bouldin_score(X_space[valid], labels[valid])
    else:
        sil = dbi = np.nan

    # External metrics: compare with the true labels
    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels)
    pur = purity_score(labels, y_true)

    y_pred = map_clusters_to_labels(labels, y_true)
    acc = accuracy_score(y_true, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, average="macro", zero_division=0
    )

    row = {
        "Method": name,
        "Clusters": n_clusters,
        "Noise %": round(noise_pct, 2),
        "Silhouette": sil,
        "Davies-Bouldin": dbi,
        "Purity": pur,
        "ARI": ari,
        "NMI": nmi,
        "Accuracy": acc,
        "Precision (macro)": prec,
        "Recall (macro)": rec,
        "F1 (macro)": f1,
    }
    return row, y_pred


def choose_eps(X, min_samples):
    """Estimate DBSCAN's eps from the knee of the sorted k-distance curve."""
    nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
    distances, _ = nn.kneighbors(X)
    kdist = np.sort(distances[:, -1])

    # Knee = point farthest below the straight line joining the curve's endpoints
    x = np.linspace(0, 1, len(kdist))
    yn = (kdist - kdist[0]) / (kdist[-1] - kdist[0] + 1e-12)
    eps = kdist[np.argmax(x - yn)]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(kdist)
    ax.axhline(eps, color="red", linestyle="--", label=f"chosen eps = {eps:.3f}")
    ax.set(
        title=f"k-distance graph (k = {min_samples})",
        xlabel="Points (sorted)",
        ylabel=f"Distance to {min_samples}-th neighbor",
    )
    ax.legend()
    save_fig("02_dbscan_kdistance.png")
    return eps


def scatter_groups(ax, X2, labels, title, name_of):
    for lab in np.unique(labels):
        m = labels == lab
        if lab == -1:
            ax.scatter(X2[m, 0], X2[m, 1], s=6, alpha=0.6, marker="x",
                       color="black", label=name_of(lab))
        else:
            ax.scatter(X2[m, 0], X2[m, 1], s=6, alpha=0.6, label=name_of(lab))
    ax.set(title=title, xlabel="PC1", ylabel="PC2")
    ax.legend(markerscale=3, fontsize=8)


# ======================================================================
# 3. 
# ======================================================================
def elbow_analysis(X_scaled):
    ks = list(K_RANGE)
    inertias, sils = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(
            X_scaled, labels,
            sample_size=min(SILHOUETTE_SAMPLE, len(labels)),
            random_state=RANDOM_STATE,
        ))
        print(f"  k={k:2d}  inertia={km.inertia_:12,.0f}  silhouette={sils[-1]:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(ks, inertias, "o-")
    ax[0].set(title="Elbow Method (Inertia)", xlabel="k", ylabel="Inertia")
    ax[1].plot(ks, sils, "o-", color="tab:orange")
    ax[1].set(title="Silhouette Score vs k", xlabel="k", ylabel="Silhouette")
    save_fig("01_elbow_silhouette.png")


def run_kmeans(X_scaled):
    km = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=RANDOM_STATE)
    return km.fit_predict(X_scaled)


def run_dbscan(X_scaled):
    X_pca = PCA(n_components=PCA_COMPONENTS, random_state=RANDOM_STATE).fit_transform(X_scaled)
    eps = choose_eps(X_pca, DBSCAN_MIN_SAMPLES)
    print(f"  DBSCAN eps={eps:.4f}, min_samples={DBSCAN_MIN_SAMPLES}")
    labels = DBSCAN(eps=eps, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(X_pca)
    return labels, X_pca


def plot_pca(X_scaled, y_true, labels_km, labels_db):
    X2 = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(X_scaled)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    scatter_groups(axes[0], X2, y_true, "True labels (PCA 2D)",
                   lambda v: CLASS_NAMES[v])
    scatter_groups(axes[1], X2, labels_km, "K-Means clusters (PCA 2D)",
                   lambda v: f"cluster {v}")
    scatter_groups(axes[2], X2, labels_db, "DBSCAN clusters (PCA 2D)",
                   lambda v: "noise" if v == -1 else f"cluster {v}")
    save_fig("03_pca_comparison.png")


def plot_confusion(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        cm, display_labels=[CLASS_NAMES[c] for c in CLASSES]
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    save_fig("04_confusion_kmeans.png")


def plot_waveforms(X_clean, labels, title, filename):
    clusters = [c for c in np.unique(labels) if c != -1]
    if not clusters:
        return
    fig, axes = plt.subplots(1, len(clusters), figsize=(4 * len(clusters), 3.5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, clusters):
        sig = X_clean[labels == c]
        mean, std = sig.mean(axis=0), sig.std(axis=0)
        t = np.arange(len(mean))
        ax.plot(t, mean, color="tab:blue")
        ax.fill_between(t, mean - std, mean + std, alpha=0.25)
        ax.set(title=f"cluster {c} (n={len(sig)})", xlabel="sample")
    axes[0].set_ylabel("amplitude")
    fig.suptitle(title)
    save_fig(filename)


# ======================================================================
# 4. Main
# ======================================================================
def main():
    print("\n=== 1. Load and preprocess data ===")
    X_raw, y = load_data(DATA_PATH, SAMPLE_SIZE)
    for c in CLASSES:
        print(f"  class {c} ({CLASS_NAMES[c]}): {np.sum(y == c)}")
    X_clean, X_scaled = preprocess(X_raw)

    print("\n=== 2. Elbow analysis (K-Means) ===")
    elbow_analysis(X_scaled)

    print("\n=== 3. Clustering ===")
    labels_km = run_kmeans(X_scaled)
    print(f"  K-Means done: {N_CLUSTERS} clusters")
    labels_db, X_pca = run_dbscan(X_scaled)
    n_db = len(np.unique(labels_db[labels_db != -1]))
    print(f"  DBSCAN done: {n_db} clusters, noise = {np.sum(labels_db == -1)} points")

    print("\n=== 4. Evaluation ===")
    row_km, pred_km = evaluate("K-Means", X_scaled, labels_km, y)
    row_db, pred_db = evaluate("DBSCAN", X_pca, labels_db, y)
    results = pd.DataFrame([row_km, row_db]).set_index("Method")
    print(results.round(4).T.to_string())
    results.round(4).to_csv(FIG_DIR / "results_summary.csv")
    print(f"  saved -> {(FIG_DIR / 'results_summary.csv').relative_to(ROOT)}")

    print("\n=== 5. Figures ===")
    plot_pca(X_scaled, y, labels_km, labels_db)
    plot_confusion(y, pred_km, "K-Means confusion matrix (mapped to true labels)")
    plot_waveforms(X_clean, labels_km,
                   "Mean ECG waveform per K-Means cluster",
                   "05_kmeans_waveforms.png")

    if SHOW_PLOTS:
        plt.show()

    print(f"\nDone. All outputs are in {FIG_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()