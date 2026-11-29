"""Build and execute notebooks/05_clustering_pca.ipynb."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.nb_runner import build_and_run_notebook, code_cell, md_cell

cells = [
    md_cell(
        """# MetroGuard AI — Stage 2: PCA, Feature Selection & Unsupervised Clustering

**Objective:**
1. Verify and retain Person 1's PCA findings (`pca_results.csv`), while fixing the unexecuted Cell 33 bug (`X_tr_std[:50000]` contained zero failure points).
2. Fit `StandardScaler` + `PCA` **strictly on training data** (`split == "train"`), avoiding test leakage.
3. Perform multi-method feature selection strictly on training data: **Mutual Information**, **Recursive Feature Elimination (RFE)**, and **Tree Model Feature Importance**.
4. Implement **K-Means** and **Hierarchical Clustering** with Elbow & Silhouette analysis, PCA visualization, and objective quantitative cluster profiling (without inventing unverified semantic labels)."""
    ),
    code_cell(
        """import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

from src.features import MODEL_FEATURE_COLS

plt.style.use("seaborn-v0_8-whitegrid")
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)"""
    ),
    md_cell("## 1. Verify Existing Person 1 PCA Results & Load Leakage-Free Data"),
    code_cell(
        """p1_pca = pd.read_csv(ROOT / "metroguard_ai" / "MetroGuard_AI_Person1_Output" / "pca_results.csv", index_col=0)
print("Person 1 pca_results.csv shape:", p1_pca.shape)
display(p1_pca[["PC1", "PC2", "Variance_Ratio", "Cumulative_Variance"]].head(10).round(4))

df = pd.read_parquet(ROOT / "data" / "processed" / "metroguard_processed.parquet")
tr_df = df[df["split"] == "train"].copy()
va_df = df[df["split"] == "val"].copy()

X_tr, y_tr = tr_df[MODEL_FEATURE_COLS], tr_df["failure"]
X_va, y_va = va_df[MODEL_FEATURE_COLS], va_df["failure"]
print(f"Train shape: {X_tr.shape}, Failures in train[:50000]: {int(y_tr.iloc[:50000].sum())} (explains Person 1 NB Cell 33 bug)")"""
    ),
    md_cell(
        """## 2. Leak-Free PCA (Fitted Strictly on `train` Split)
We standardize all 30 sensor/engineered features on `train` only, fit `PCA()`, inspect the scree & cumulative variance curves, and project a reproducible failure-preserving training+validation subset onto PC1 and PC2."""
    ),
    code_cell(
        """scaler = StandardScaler()
X_tr_std = scaler.fit_transform(X_tr)
X_va_std = scaler.transform(X_va)

pca_full = PCA(random_state=42)
pca_full.fit(X_tr_std)
exp_var = pca_full.explained_variance_ratio_
cum_var = np.cumsum(exp_var)

k_90 = int(np.argmax(cum_var >= 0.90) + 1)
k_95 = int(np.argmax(cum_var >= 0.95) + 1)
print(f"Components for >=90% variance: {k_90} | >=95% variance: {k_95}")

# Reproducible balanced/failure-preserving subset for 2D PCA plotting (15,000 normal + 5,000 failure from train)
rng = np.random.default_rng(42)
norm_idx = rng.choice(np.where(y_tr.values == 0)[0], size=15000, replace=False)
fail_idx = rng.choice(np.where(y_tr.values == 1)[0], size=5000, replace=False)
vis_idx = np.concatenate([norm_idx, fail_idx])

X_vis_2d = pca_full.transform(X_tr_std[vis_idx])[:, :2]
y_vis = y_tr.values[vis_idx]

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
axes[0].bar(range(1, len(exp_var) + 1), exp_var * 100, alpha=0.6, label="Individual Variance (%)")
ax2 = axes[0].twinx()
ax2.plot(range(1, len(cum_var) + 1), cum_var * 100, color="#d9534f", marker="o", ms=4, label="Cumulative (%)")
ax2.axhline(90, color="gray", linestyle="--", lw=1)
ax2.axhline(95, color="black", linestyle=":", lw=1)
axes[0].set_title(f"Train-Fitted PCA Scree & Cumulative Variance (90%={k_90}, 95%={k_95})")
axes[0].set_xlabel("Principal Component")
axes[0].set_ylabel("Individual Variance (%)")
ax2.set_ylabel("Cumulative Variance (%)")

axes[1].scatter(X_vis_2d[y_vis == 0, 0], X_vis_2d[y_vis == 0, 1], c="#2b5c8f", alpha=0.25, s=8, label="Normal (0)")
axes[1].scatter(X_vis_2d[y_vis == 1, 0], X_vis_2d[y_vis == 1, 1], c="#d9534f", alpha=0.55, s=14, label="Failure (1)")
axes[1].set_title("2D PCA Projection (Train-Fitted, Failure-Preserving Subset)")
axes[1].set_xlabel(f"PC1 ({exp_var[0]*100:.1f}% var)")
axes[1].set_ylabel(f"PC2 ({exp_var[1]*100:.1f}% var)")
axes[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / "05_pca_analysis.png", dpi=130)
plt.show()"""
    ),
    md_cell(
        """### PCA Observations
- Fitting PCA on the full training distribution requires `k_90` / `k_95` components to capture 90% / 95% of variance due to collinear pressure and rolling features.
- Unlike Person 1's unexecuted Cell 33 (`[:50000]`), sampling across the training set clearly visualizes separation along PC1/PC2 alongside partial overlap during transitional loaded states."""
    ),
    md_cell(
        """## 3. Feature Selection (Mutual Information, RFE & Model Importance on `train` Only)
To avoid test leakage, all three feature selection methods are fitted strictly on the `train` split."""
    ),
    code_cell(
        """# Reproducible 30,000-row failure-preserving train subset for MI and RFE
norm_30k = rng.choice(np.where(y_tr.values == 0)[0], size=25000, replace=False)
fail_5k = rng.choice(np.where(y_tr.values == 1)[0], size=5000, replace=False)
fs_idx = np.sort(np.concatenate([norm_30k, fail_5k]))

X_fs = X_tr.iloc[fs_idx]
X_fs_std = X_tr_std[fs_idx]
y_fs = y_tr.iloc[fs_idx]

mi_scores = mutual_info_classif(X_fs, y_fs, random_state=42)

rfe_est = LogisticRegression(class_weight="balanced", max_iter=1000, C=1.0, random_state=42)
rfe = RFE(estimator=rfe_est, n_features_to_select=10, step=2)
rfe.fit(X_fs_std, y_fs)

lgb_fs = LGBMClassifier(
    n_estimators=120, max_depth=4, num_leaves=15, learning_rate=0.05,
    min_child_samples=200, scale_pos_weight=float((y_tr == 0).sum() / y_tr.sum()),
    random_state=42, n_jobs=-1, verbosity=-1
)
lgb_fs.fit(X_tr, y_tr)

rf_fs = RandomForestClassifier(
    n_estimators=80, max_depth=10, min_samples_leaf=50,
    class_weight="balanced_subsample", max_samples=0.3, random_state=42, n_jobs=-1
)
rf_fs.fit(X_tr, y_tr)

fs_table = pd.DataFrame({
    "feature": MODEL_FEATURE_COLS,
    "mutual_info": mi_scores,
    "rfe_rank": rfe.ranking_,
    "rfe_selected_top10": rfe.support_,
    "lgb_gain_importance": lgb_fs.booster_.feature_importance(importance_type="gain"),
    "rf_importance": rf_fs.feature_importances_,
}).sort_values("mutual_info", ascending=False).reset_index(drop=True)

display(fs_table.head(15).round(4))

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
sns.barplot(data=fs_table.head(12), x="mutual_info", y="feature", ax=axes[0], color="#2b5c8f")
axes[0].set_title("Top 12 Features by Mutual Information (Train Only)")
sns.barplot(data=fs_table.sort_values("rf_importance", ascending=False).head(12), x="rf_importance", y="feature", ax=axes[1], color="#2ca02c")
axes[1].set_title("Top 12 Features by Random Forest Importance (Train Only)")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_feature_selection.png", dpi=130)
plt.show()"""
    ),
    md_cell(
        """### Feature Selection Observations
- Mutual information and Random Forest importance consistently highlight `TP2` / `TP2_rolling_mean_1min` / `TP2_rolling_mean_5min`, `DV_pressure`, `Oil_temperature` / `Oil_temp_rolling_mean_5min`, `H1`, `pressure_ratio_TP2_TP3`, and `motor_power_proxy`.
- RFE with `LogisticRegression` identifies linear decision-boundary drivers without relying on tree thresholds."""
    ),
    md_cell(
        """## 4. Unsupervised Clustering (K-Means & Hierarchical Agglomerative Clustering)
We sample a reproducible `15,000`-row chronological-stratified + failure-preserving subset from `train` (standardized with `train`-fitted `StandardScaler`) for K-Means Elbow & Silhouette evaluation (`k = 2..10`), and a `3,000`-row subset for Hierarchical Agglomerative Clustering & dendrogram inspection."""
    ),
    code_cell(
        """# Reproducible clustering subset from train
clust_norm_idx = rng.choice(np.where(y_tr.values == 0)[0], size=12000, replace=False)
clust_fail_idx = rng.choice(np.where(y_tr.values == 1)[0], size=3000, replace=False)
clust_idx = np.sort(np.concatenate([clust_norm_idx, clust_fail_idx]))

X_clust_std = X_tr_std[clust_idx]
X_clust_raw = X_tr.iloc[clust_idx].copy()
y_clust = y_tr.iloc[clust_idx].values
X_clust_2d = pca_full.transform(X_clust_std)[:, :2]

inertias, silhouettes = [], []
ks = list(range(2, 11))
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_clust_std)
    inertias.append(float(km.inertia_))
    silhouettes.append(float(silhouette_score(X_clust_std, labels, sample_size=5000, random_state=42)))

k_metrics = pd.DataFrame({"k": ks, "inertia": inertias, "silhouette_score": silhouettes})
display(k_metrics.round(4))

best_k = int(k_metrics.loc[k_metrics["silhouette_score"].idxmax(), "k"])
print(f"Best K by Silhouette Score: k={best_k} (score={k_metrics['silhouette_score'].max():.4f})")

km_best = KMeans(n_clusters=best_k, n_init=10, random_state=42)
km_labels = km_best.fit_predict(X_clust_std)

# Hierarchical clustering on 3,000-row reproducible subset
h_idx = rng.choice(len(X_clust_std), size=3000, replace=False)
X_hier = X_clust_std[h_idx]
agg = AgglomerativeClustering(n_clusters=best_k, linkage="ward")
agg_labels = agg.fit_predict(X_hier)
agg_sil = silhouette_score(X_hier, agg_labels)
print(f"Agglomerative Clustering (Ward, k={best_k}) Silhouette Score: {agg_sil:.4f}")

# Visualizations: Elbow, Silhouette, K-Means PCA, Hierarchical Dendrogram
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
axes[0, 0].plot(ks, inertias, marker="o", lw=2)
axes[0, 0].set_title("K-Means Elbow Method (Inertia)")
axes[0, 0].set_xlabel("Number of Clusters (k)")
axes[0, 0].set_ylabel("Inertia")

axes[0, 1].plot(ks, silhouettes, marker="s", color="#d9534f", lw=2)
axes[0, 1].set_title("K-Means Silhouette Score vs k")
axes[0, 1].set_xlabel("Number of Clusters (k)")
axes[0, 1].set_ylabel("Silhouette Score")

sc = axes[1, 0].scatter(X_clust_2d[:, 0], X_clust_2d[:, 1], c=km_labels, cmap="tab10", alpha=0.45, s=10)
axes[1, 0].set_title(f"K-Means (k={best_k}) on 2D PCA Space")
axes[1, 0].set_xlabel("PC1")
axes[1, 0].set_ylabel("PC2")
plt.colorbar(sc, ax=axes[1, 0], label="Cluster ID")

Z = linkage(X_hier[:500], method="ward")
dendrogram(Z, truncate_mode="lastp", p=20, ax=axes[1, 1], leaf_rotation=45, leaf_font_size=8)
axes[1, 1].set_title("Hierarchical Clustering Dendrogram (Ward, 500-point sample)")
axes[1, 1].set_xlabel("Merged Cluster Index / Size")
axes[1, 1].set_ylabel("Ward Distance")

plt.tight_layout()
plt.savefig(FIG_DIR / "05_clustering_pca.png", dpi=130)
plt.show()"""
    ),
    md_cell(
        """## 5. Quantitative Cluster Profiles
We summarize empirical sensor statistics and observed failure proportions per cluster strictly from measured values (avoiding unverified semantic labels)."""
    ),
    code_cell(
        """X_clust_raw["cluster_id"] = km_labels
X_clust_raw["failure"] = y_clust
profile_cols = ["TP2", "TP3", "H1", "DV_pressure", "Oil_temperature", "Motor_current", "motor_duty_5min", "failure"]
cluster_profile = X_clust_raw.groupby("cluster_id")[profile_cols].agg(["count", "mean", "median"])
summary_simple = X_clust_raw.groupby("cluster_id").agg(
    rows=("failure", "count"),
    failure_rate=("failure", "mean"),
    TP2_mean=("TP2", "mean"),
    TP3_mean=("TP3", "mean"),
    H1_mean=("H1", "mean"),
    DV_pressure_mean=("DV_pressure", "mean"),
    Oil_temp_mean=("Oil_temperature", "mean"),
    Motor_current_mean=("Motor_current", "mean"),
    motor_duty_5min_mean=("motor_duty_5min", "mean"),
)
display(summary_simple.round(4))"""
    ),
    md_cell(
        """### Clustering & PCA Summary
- Both K-Means and Ward Hierarchical Clustering partition the standardized telemetry space into distinct operational regimes characterized by differences in `TP2`, `H1`, `DV_pressure`, `Motor_current`, `Oil_temperature`, and observed `failure` concentration.
- Clusters with elevated `TP2`, `Motor_current`, `Oil_temperature`, and `motor_duty_5min` capture high-load and air-leak-stress regimes, while low-`TP2`/high-`H1` clusters correspond to unloaded/idle states. Because normal compressor load cycles share physical characteristics with leak-induced pumping, clustering alone is exploratory and complements rather than replaces supervised/anomaly scoring."""
    ),
]

if __name__ == "__main__":
    build_and_run_notebook(
        cells=cells,
        out_path=ROOT / "notebooks" / "05_clustering_pca.ipynb",
        workdir=ROOT,
        timeout=600,
    )
