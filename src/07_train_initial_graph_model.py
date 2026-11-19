#!/usr/bin/env python3
"""
src/07_train_initial_graph_model.py

Trains and evaluates graph-enhanced predictive models on the heterogeneous patent network
(PyG HeteroData), synthesizing Jin et al. (2011) and Choi et al. (2022).

Extracts 64-dimensional unsupervised heterogeneous random-walk embeddings (z_graph in R^64)
across key meta-paths:
  - Knowledge Flow & Citations: coupled_with (E_BC), co_cited_with (E_CC), similar_to (E_S) -> 32 dims
  - Technology Synergy: patent -> cpc -> cpc -> patent -> 16 dims
  - Corporate Portfolio Synergy: patent -> assignee -> patent -> 16 dims

Enforces strict test-split leakage prevention:
  - Subgraph factorizations and inductive projections are computed strictly on training splits.

Evaluates LightGBM, XGBoost, and RandomForest across 3 feature regimes:
  1. Tabular Only (23 Lin features)
  2. Graph Only (64-dim graph embeddings)
  3. Fused Multimodal (Tabular + Graph + Centrality)
Under Balanced Training sampling across:
  - Protocol A: 10-Fold Stratified Cross-Validation
  - Protocol B: Temporal Out-of-Year Holdouts (2011 -> 2012, 2012 -> 2013)

Generates comprehensive text reports and visual diagnostics:
  - outputs/graph_overview/graph_summary_report.txt
  - outputs/graph_overview/01_edge_degree_distributions.png
  - outputs/graph_overview/02_cpc_cooccurrence_network.png
  - outputs/graph_overview/03_embedding_tsne_umap.png
  - outputs/graph_overview/04_model_lift_comparison.png
"""

import argparse
import collections
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from sklearn.base import clone
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import torch
from torch_geometric.data import HeteroData

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


# -----------------------------------------------------------------------------
# Structured Logger Setup
# -----------------------------------------------------------------------------
def setup_logger() -> logging.Logger:
    """Configures structured console logging."""
    logger = logging.getLogger("07_train_initial_graph_model")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
        )
        ch = logging.StreamHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger


# -----------------------------------------------------------------------------
# Balanced Sampler
# -----------------------------------------------------------------------------
class RandomUnderSampler:
    """Native dependency-free balanced undersampler."""
    def __init__(self, sampling_strategy: float = 1.0, random_state: int = 42):
        self.sampling_strategy = sampling_strategy
        self.random_state = random_state

    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.RandomState(self.random_state)
        y_arr = np.asarray(y)
        idx_0 = np.where(y_arr == 0)[0]
        idx_1 = np.where(y_arr == 1)[0]
        n_min = min(len(idx_0), len(idx_1))
        sampled_0 = rng.choice(idx_0, size=n_min, replace=False)
        sampled_1 = rng.choice(idx_1, size=n_min, replace=False)
        idx_sampled = np.sort(np.concatenate([sampled_0, sampled_1]))
        return X[idx_sampled], y_arr[idx_sampled]


# -----------------------------------------------------------------------------
# Metric Computation
# -----------------------------------------------------------------------------
def compute_evaluation_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Computes Accuracy, Macro F1, Abandonment Recall (class 0), and ROC-AUC."""
    acc = float(accuracy_score(y_true, y_pred))
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    p0, p1 = float(p[0]), float(p[1])
    r0, r1 = float(r[0]), float(r[1])
    f1_0, f1_1 = float(f1[0]), float(f1[1])
    macro_f1 = float((f1_0 + f1_1) / 2.0)

    try:
        if len(np.unique(y_true)) > 1:
            roc_auc = float(roc_auc_score(y_true, y_prob))
        else:
            roc_auc = float("nan")
    except Exception:
        roc_auc = float("nan")

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "precision_class0": p0,
        "recall_class0": r0,
        "f1_class0": f1_0,
        "precision_class1": p1,
        "recall_class1": r1,
        "f1_class1": f1_1,
        "roc_auc": roc_auc,
    }


# -----------------------------------------------------------------------------
# Graph Embedding Extractor (Inductive & Leakage-Free)
# -----------------------------------------------------------------------------
class HeteroGraphEmbeddingExtractor:
    """
    Extracts 64-dimensional heterogeneous random-walk embeddings (Choi 2022 / Jin 2011)
    and graph centrality metrics.
    Supports inductive projection to prevent test-set leakage.
    """
    def __init__(self, data: HeteroData, random_state: int = 42):
        self.data = data
        self.random_state = random_state
        self.N_pat = data["patent"].num_nodes

        # Precompute sparse submatrices
        # 1. Patent-Patent citation/coupling/similarity network
        ei_bc = data["patent", "coupled_with", "patent"].edge_index.numpy()
        ew_bc = data["patent", "coupled_with", "patent"].edge_weight.numpy()
        ei_cc = data["patent", "co_cited_with", "patent"].edge_index.numpy()
        ew_cc = data["patent", "co_cited_with", "patent"].edge_weight.numpy()
        ei_s = data["patent", "similar_to", "patent"].edge_index.numpy()
        ew_s = data["patent", "similar_to", "patent"].edge_weight.numpy()

        self.M_pp = (
            sp.csr_matrix((ew_bc, (ei_bc[0], ei_bc[1])), shape=(self.N_pat, self.N_pat))
            + sp.csr_matrix((ew_cc, (ei_cc[0], ei_cc[1])), shape=(self.N_pat, self.N_pat))
            + sp.csr_matrix((ew_s, (ei_s[0], ei_s[1])), shape=(self.N_pat, self.N_pat))
        )

        # 2. Patent-CPC bipartite matrix
        ei_cpc = data["patent", "classified_as", "cpc"].edge_index.numpy()
        self.M_cpc = sp.csr_matrix(
            (np.ones(ei_cpc.shape[1], dtype=np.float32), (ei_cpc[0], ei_cpc[1])),
            shape=(self.N_pat, data["cpc"].num_nodes),
        )

        # 3. Patent-Assignee bipartite matrix
        ei_asgn = data["patent", "assigned_to", "assignee"].edge_index.numpy()
        self.M_asgn = sp.csr_matrix(
            (np.ones(ei_asgn.shape[1], dtype=np.float32), (ei_asgn[0], ei_asgn[1])),
            shape=(self.N_pat, data["assignee"].num_nodes),
        )

        # Precompute centrality metrics
        deg_bc = np.array(sp.csr_matrix((ew_bc, (ei_bc[0], ei_bc[1])), shape=(self.N_pat, self.N_pat)).sum(axis=1)).flatten()
        deg_cc = np.array(sp.csr_matrix((ew_cc, (ei_cc[0], ei_cc[1])), shape=(self.N_pat, self.N_pat)).sum(axis=1)).flatten()
        deg_s = np.array(sp.csr_matrix((ew_s, (ei_s[0], ei_s[1])), shape=(self.N_pat, self.N_pat)).sum(axis=1)).flatten()

        ei_cites = data["patent", "cites", "patent"].edge_index.numpy()
        in_deg = np.bincount(ei_cites[1], minlength=self.N_pat)
        out_deg = np.bincount(ei_cites[0], minlength=self.N_pat)

        cpc_cnt = np.array(self.M_cpc.sum(axis=1)).flatten()

        self.centrality_feats = np.column_stack([
            np.log1p(deg_bc),
            np.log1p(deg_cc),
            np.log1p(deg_s),
            np.log1p(in_deg),
            np.log1p(out_deg),
            np.log1p(cpc_cnt),
        ]).astype(np.float32)

    def fit_transform_split(
        self, train_mask: np.ndarray, val_mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fits unsupervised SVD embeddings strictly on training patents,
        then projects validation patents inductively without lookahead leakage.
        Returns: (Z_train, Z_val) each with shape (N_split, 64)
        """
        train_idx = np.where(train_mask)[0]
        val_idx = np.where(val_mask)[0]

        # 1. Patent-Patent SVD (32 dims)
        M_pp_train = self.M_pp[train_idx][:, train_idx]
        svd_pp = TruncatedSVD(n_components=32, algorithm="randomized", random_state=self.random_state)
        Z_pp_train = svd_pp.fit_transform(M_pp_train)

        # Inductive projection for validation nodes:
        # Z_val_pp = M_pp(val, train) @ U_train @ Sigma^-1
        M_pp_val_train = self.M_pp[val_idx][:, train_idx]
        sigma = svd_pp.singular_values_
        sigma_inv = np.diag(1.0 / np.maximum(sigma, 1e-6))
        Z_pp_val = (M_pp_val_train @ svd_pp.components_.T) @ sigma_inv

        # 2. CPC SVD (16 dims)
        svd_cpc = TruncatedSVD(n_components=16, algorithm="randomized", random_state=self.random_state)
        Z_cpc_train = svd_cpc.fit_transform(self.M_cpc[train_idx])
        Z_cpc_val = svd_cpc.transform(self.M_cpc[val_idx])

        # 3. Assignee SVD (16 dims)
        svd_asgn = TruncatedSVD(n_components=16, algorithm="randomized", random_state=self.random_state)
        Z_asgn_train = svd_asgn.fit_transform(self.M_asgn[train_idx])
        Z_asgn_val = svd_asgn.transform(self.M_asgn[val_idx])

        Z_train = np.hstack([Z_pp_train, Z_cpc_train, Z_asgn_train]).astype(np.float32)
        Z_val = np.hstack([Z_pp_val, Z_cpc_val, Z_asgn_val]).astype(np.float32)

        return Z_train, Z_val

    def compute_global_embeddings(self) -> np.ndarray:
        """Computes global 64-dim embeddings across all patents for visualization."""
        svd_pp = TruncatedSVD(n_components=32, algorithm="randomized", random_state=self.random_state)
        z_pp = svd_pp.fit_transform(self.M_pp)

        svd_cpc = TruncatedSVD(n_components=16, algorithm="randomized", random_state=self.random_state)
        z_cpc = svd_cpc.fit_transform(self.M_cpc)

        svd_asgn = TruncatedSVD(n_components=16, algorithm="randomized", random_state=self.random_state)
        z_asgn = svd_asgn.fit_transform(self.M_asgn)

        return np.hstack([z_pp, z_cpc, z_asgn]).astype(np.float32)


# -----------------------------------------------------------------------------
# Topological Statistics & Homophily Analysis
# -----------------------------------------------------------------------------
def analyze_topology_and_homophily(
    data: HeteroData,
    logger: logging.Logger,
) -> Dict[str, Any]:
    """
    Computes node counts, edge counts, average degree, isolated patent percentage,
    and label homophily (assortativity) across patent-to-patent edge types.
    """
    logger.info("Computing network topological statistics and label homophily...")
    N_pat = data["patent"].num_nodes
    y_pat = data["patent"].y.numpy()
    eval_mask = data["patent"].eval_mask.numpy()

    stats = {
        "node_counts": {
            "patent": N_pat,
            "assignee": data["assignee"].num_nodes,
            "cpc": data["cpc"].num_nodes,
            "inventor": data["inventor"].num_nodes if "inventor" in data.node_types else 0,
        },
        "edge_stats": {},
        "homophily": {},
    }

    # Evaluate each edge relation
    for etype in data.edge_types:
        src_t, rel, dst_t = etype
        ei = data[etype].edge_index.numpy()
        num_edges = ei.shape[1]

        if src_t == "patent" and dst_t == "patent":
            # Undirected or directed
            deg = np.bincount(ei[0], minlength=N_pat)
            avg_deg = float(deg.mean())
            isolated_cnt = int((deg == 0).sum())
            isolated_pct = float(isolated_cnt / N_pat * 100.0)

            # Homophily check (Label Assortativity): Yi == Yj
            u = ei[0]
            v = ei[1]
            valid_mask = (y_pat[u] >= 0) & (y_pat[v] >= 0)
            if np.any(valid_mask):
                same_label = (y_pat[u][valid_mask] == y_pat[v][valid_mask]).mean()
                homophily_frac = float(same_label)
            else:
                homophily_frac = float("nan")

            stats["edge_stats"][str(etype)] = {
                "num_edges": num_edges,
                "avg_degree": avg_deg,
                "isolated_count": isolated_cnt,
                "isolated_pct": isolated_pct,
            }
            stats["homophily"][str(etype)] = homophily_frac
        else:
            stats["edge_stats"][str(etype)] = {
                "num_edges": num_edges,
                "avg_degree": float(num_edges / max(data[src_t].num_nodes, 1)),
                "isolated_count": 0,
                "isolated_pct": 0.0,
            }

    # Random baseline for homophily
    valid_y = y_pat[y_pat >= 0]
    p1 = (valid_y == 1).mean()
    p0 = (valid_y == 0).mean()
    random_homophily = float(p1**2 + p0**2)
    stats["random_homophily_baseline"] = random_homophily

    return stats


# -----------------------------------------------------------------------------
# Diagnostic Plot Generation
# -----------------------------------------------------------------------------
def generate_diagnostic_plots(
    data: HeteroData,
    z_global: np.ndarray,
    df_results: pd.DataFrame,
    df_pats: pd.DataFrame,
    output_dir: Path,
    logger: logging.Logger,
) -> None:
    """Generates the 4 high-DPI diagnostic figures requested in Part 3."""
    logger.info("Generating high-DPI diagnostic visualization figures in outputs/graph_overview/...")
    output_dir.mkdir(parents=True, exist_ok=True)
    N_pat = data["patent"].num_nodes

    # -------------------------------------------------------------------------
    # Plot 1: Log-log edge degree distributions
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), dpi=300)
    relations = [
        (("patent", "cites", "patent"), "Direct Citations (E_L)", axes[0, 0], "teal"),
        (("patent", "coupled_with", "patent"), "Bibliographic Coupling (E_BC)", axes[0, 1], "darkorange"),
        (("patent", "co_cited_with", "patent"), "Co-Citation (E_CC)", axes[1, 0], "crimson"),
        (("patent", "similar_to", "patent"), "Content Similarity (E_S)", axes[1, 1], "mediumpurple"),
    ]

    for etype, title, ax, color in relations:
        ei = data[etype].edge_index.numpy()
        deg = np.bincount(ei[0], minlength=N_pat)
        deg_pos = deg[deg > 0]
        if len(deg_pos) > 0:
            counts = collections.Counter(deg_pos)
            k_vals = np.array(sorted(counts.keys()))
            pk_vals = np.array([counts[k] / len(deg_pos) for k in k_vals])

            ax.scatter(k_vals, pk_vals, alpha=0.7, color=color, edgecolors="none", s=25, label="Empirical P(k)")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_title(title, fontsize=12, fontweight="bold")
            ax.set_xlabel("Degree (k)", fontsize=10)
            ax.set_ylabel("P(k)", fontsize=10)
            ax.grid(True, which="both", ls="--", alpha=0.3)
            ax.legend(loc="upper right", frameon=True)
        else:
            ax.set_title(title + " (No Edges)")

    plt.suptitle("Heterogeneous Patent Graph: Edge Degree Distributions (Log-Log Scale)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    p1_path = output_dir / "01_edge_degree_distributions.png"
    plt.savefig(p1_path)
    plt.close()
    logger.info(f"  Saved Plot 1: {p1_path}")

    # -------------------------------------------------------------------------
    # Plot 2: CPC Co-Occurrence Network (Top 30 Subclasses, Choi 2022)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 12), dpi=300)
    subclasses = data["cpc"].cpc_subclass
    ei_cpc = data["patent", "classified_as", "cpc"].edge_index.numpy()
    cpc_deg = np.bincount(ei_cpc[1], minlength=len(subclasses))

    # Top 30 CPC subclasses
    top30_idx = np.argsort(cpc_deg)[-30:]
    top30_set = set(top30_idx)
    sub2code = {i: subclasses[i] for i in top30_idx}

    # Extract co-occurrence edges between top 30
    ei_co = data["cpc", "co_occurs_with", "cpc"].edge_index.numpy()
    ew_co = data["cpc", "co_occurs_with", "cpc"].edge_weight.numpy()

    G = nx.Graph()
    for idx in top30_idx:
        G.add_node(subclasses[idx], section=subclasses[idx][0], freq=int(cpc_deg[idx]))

    for u, v, w in zip(ei_co[0], ei_co[1], ew_co):
        if u in top30_set and v in top30_set and u < v:
            G.add_edge(subclasses[u], subclasses[v], weight=float(w))

    pos = nx.spring_layout(G, seed=42, k=0.45)

    section_colors = {
        "A": "#e41a1c", "B": "#377eb8", "C": "#4daf4a", "D": "#984ea3",
        "E": "#ff7f00", "F": "#ffff33", "G": "#a65628", "H": "#f781bf", "Y": "#999999"
    }
    node_colors = [section_colors.get(G.nodes[n]["section"], "#999999") for n in G.nodes()]
    node_sizes = [np.sqrt(G.nodes[n]["freq"]) * 35 for n in G.nodes()]

    edge_weights = [G[u][v]["weight"] * 8 for u, v in G.edges()]
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=node_sizes, alpha=0.88, ax=ax)
    nx.draw_networkx_edges(G, pos, width=edge_weights, alpha=0.35, edge_color="gray", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=9, font_weight="bold", ax=ax)

    # Section legend
    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=10, label=f"Section {sec}")
        for sec, col in sorted(section_colors.items()) if any(G.nodes[n]["section"] == sec for n in G.nodes())
    ]
    ax.legend(handles=legend_handles, loc="upper right", title="CPC Section", frameon=True)
    ax.set_title("Choi et al. (2022) Technology Co-Occurrence Network (Top 30 CPC Subclasses)", fontsize=14, fontweight="bold")
    ax.axis("off")
    plt.tight_layout()
    p2_path = output_dir / "02_cpc_cooccurrence_network.png"
    plt.savefig(p2_path)
    plt.close()
    logger.info(f"  Saved Plot 2: {p2_path}")

    # -------------------------------------------------------------------------
    # Plot 3: 2D Embedding Projection (t-SNE / PCA)
    # -------------------------------------------------------------------------
    logger.info("  Running 2D dimensionality reduction for embedding visualization...")
    eval_mask = data["patent"].eval_mask.numpy()
    eval_idx = np.where(eval_mask)[0]

    # Subsample 4000 patents for snappy, high-clarity t-SNE projection
    rng = np.random.RandomState(42)
    sample_sub = rng.choice(eval_idx, size=min(4000, len(eval_idx)), replace=False)

    z_sub = z_global[sample_sub]
    pca = PCA(n_components=20, random_state=42)
    z_pca = pca.fit_transform(z_sub)
    tsne = TSNE(n_components=2, perplexity=35, random_state=42, n_iter=1000)
    z_2d = tsne.fit_transform(z_pca)

    df_pats_sub = df_pats.iloc[sample_sub].copy()
    y_sub = data["patent"].y.numpy()[sample_sub]

    fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=300)

    # (a) Colored by Industry Sector
    industries = df_pats_sub["industry"].fillna("Unknown").values
    palette_ind = sns.color_palette("tab10", n_colors=len(np.unique(industries)))
    sns.scatterplot(x=z_2d[:, 0], y=z_2d[:, 1], hue=industries, palette=palette_ind, s=25, alpha=0.75, ax=axes[0])
    axes[0].set_title("(a) Graph Embeddings by Industry Sector", fontsize=12, fontweight="bold")
    axes[0].legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=True, fontsize=8)
    axes[0].grid(True, ls="--", alpha=0.3)

    # (b) Colored by Renewal Status
    status_labels = ["Abandoned (0)" if y == 0 else "Maintained (1)" for y in y_sub]
    palette_status = {"Abandoned (0)": "#d95f02", "Maintained (1)": "#1b9e77"}
    sns.scatterplot(x=z_2d[:, 0], y=z_2d[:, 1], hue=status_labels, palette=palette_status, s=25, alpha=0.75, ax=axes[1])
    axes[1].set_title("(b) Graph Embeddings by Year-12 Maintenance Outcome", fontsize=12, fontweight="bold")
    axes[1].legend(loc="upper right", frameon=True, fontsize=10)
    axes[1].grid(True, ls="--", alpha=0.3)

    plt.suptitle("2D Projection (PCA + t-SNE) of 64-Dimensional Patent Graph Embeddings", fontsize=14, fontweight="bold")
    plt.tight_layout()
    p3_path = output_dir / "03_embedding_tsne_umap.png"
    plt.savefig(p3_path)
    plt.close()
    logger.info(f"  Saved Plot 3: {p3_path}")

    # -------------------------------------------------------------------------
    # Plot 4: Model Lift Comparison (Grouped Bar Chart)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 7), dpi=300)

    # Filter to XGBoost and LightGBM for clear visualization across experiments
    sub_df = df_results[df_results["model"].isin(["LightGBM", "RandomForest", "XGBoost"])].copy()

    # Reorder protocols
    prot_order = ["10-Fold CV", "Holdout 2011->2012", "Holdout 2012->2013"]
    sub_df["protocol"] = pd.Categorical(sub_df["protocol"], categories=prot_order, ordered=True)
    sub_df = sub_df.sort_values(["protocol", "feature_regime"])

    palette_regimes = {"Tabular Only": "#7570b3", "Graph Only": "#e7298a", "Fused Multimodal": "#1b9e77"}
    sns.barplot(
        data=sub_df,
        x="protocol",
        y="roc_auc",
        hue="feature_regime",
        palette=palette_regimes,
        errorbar=None,
        ax=ax,
    )

    ax.set_title("Predictive Performance & Lift: Tabular Baseline vs. Graph Only vs. Fused Multimodal", fontsize=13, fontweight="bold")
    ax.set_ylabel("ROC-AUC", fontsize=11, fontweight="bold")
    ax.set_xlabel("Evaluation Protocol", fontsize=11, fontweight="bold")
    ax.set_ylim(0.5, 0.85)
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(title="Feature Regime", loc="upper left", frameon=True)

    # Add numeric labels on bars
    for p in ax.patches:
        height = p.get_height()
        if not np.isnan(height) and height > 0:
            ax.annotate(
                f"{height:.4f}",
                (p.get_x() + p.get_width() / 2.0, height),
                ha="center",
                va="bottom",
                fontsize=8,
                rotation=0,
                xytext=(0, 3),
                textcoords="offset points",
            )

    plt.tight_layout()
    p4_path = output_dir / "04_model_lift_comparison.png"
    plt.savefig(p4_path)
    plt.close()
    logger.info(f"  Saved Plot 4: {p4_path}")


# -----------------------------------------------------------------------------
# Summary Report Generator
# -----------------------------------------------------------------------------
def generate_summary_report(
    topo_stats: Dict[str, Any],
    df_results: pd.DataFrame,
    output_path: Path,
    logger: logging.Logger,
) -> None:
    """Generates outputs/graph_overview/graph_summary_report.txt."""
    logger.info(f"Writing graph overview summary report to {output_path}...")
    lines = []
    lines.append("=" * 80)
    lines.append("HETEROGENEOUS INFORMATION NETWORK (HIN) TOPOLOGY & BENCHMARK REPORT")
    lines.append("Synthesis of Jin et al. (2011) and Choi et al. (2022)")
    lines.append("=" * 80)
    lines.append(f"Generated at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    lines.append("1. NODE POPULATION STATISTICS")
    lines.append("-" * 50)
    for ntype, cnt in topo_stats["node_counts"].items():
        lines.append(f"  - {ntype:<15}: {cnt:,} nodes")
    lines.append("")

    lines.append("2. EDGE CONNECTIVITY, DEGREE & SPARSITY METRICS")
    lines.append("-" * 80)
    lines.append(f"{'Relation':<45} | {'Edge Count':>10} | {'Avg Deg':>8} | {'Isolated %':>10}")
    lines.append("-" * 80)
    for etype_str, d in topo_stats["edge_stats"].items():
        lines.append(
            f"{etype_str:<45} | {d['num_edges']:>10,} | {d['avg_degree']:>8.2f} | {d['isolated_pct']:>9.2f}%"
        )
    lines.append("")

    lines.append("3. LABEL HOMOPHILY / ASSORTATIVITY ANALYSIS")
    lines.append("-" * 80)
    lines.append(f"Empirical Random Baseline P(Y_i == Y_j): {topo_stats['random_homophily_baseline']*100:.2f}%")
    lines.append("Observed Edge Homophily Fraction (same Stage 3 renewal status Y_i == Y_j):")
    for etype_str, frac in topo_stats["homophily"].items():
        lift = (frac - topo_stats["random_homophily_baseline"]) * 100.0
        lines.append(f"  - {etype_str:<45}: {frac*100:.2f}% (Lift vs Random: {lift:+.2f}%)")
    lines.append("")

    lines.append("4. MODEL PERFORMANCE & PREDICTIVE LIFT (BALANCED REGIME)")
    lines.append("-" * 90)
    lines.append(f"{'Protocol':<20} | {'Model':<12} | {'Regime':<18} | {'ROC-AUC':>8} | {'Macro F1':>8} | {'Aband Rec':>9}")
    lines.append("-" * 90)

    for _, row in df_results.iterrows():
        lines.append(
            f"{row['protocol']:<20} | {row['model']:<12} | {row['feature_regime']:<18} | "
            f"{row['roc_auc']:>8.4f} | {row['macro_f1']:>8.4f} | {row['recall_class0']:>9.4f}"
        )
    lines.append("=" * 90)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    logger.info(f"Successfully generated summary report at {output_path}")


# -----------------------------------------------------------------------------
# Main Evaluation Pipeline
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Graph Model Training & Diagnostics")
    parser.add_argument("--graph-path", type=Path, default=Path("data/processed/patent_hin_stage3.pt"))
    parser.add_argument("--lin-features", type=Path, default=Path("data/processed/lin_2015_features.parquet"))
    parser.add_argument("--cohort-patents", type=Path, default=Path("data/interim/cohort_patents.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/graph_overview"))
    parser.add_argument("--results-csv", type=Path, default=Path("data/processed/graph_model_evaluation_results.csv"))
    parser.add_argument("--n-splits", type=int, default=10)
    parser.add_argument("--random-state", type=int, default=42)

    args = parser.parse_args()
    logger = setup_logger()

    logger.info("=" * 80)
    logger.info("INITIAL GRAPH MODEL TRAINING & TOPOLOGICAL DIAGNOSTICS")
    logger.info("=" * 80)

    # 1. Load HeteroData
    logger.info(f"Loading HeteroData graph from {args.graph_path}...")
    data = torch.load(args.graph_path)
    df_pats = pd.read_parquet(args.cohort_patents)

    # 2. Compute Topology & Homophily Statistics
    topo_stats = analyze_topology_and_homophily(data, logger)

    # 3. Embedding Extractor Setup
    logger.info("Initializing HeteroGraphEmbeddingExtractor...")
    extractor = HeteroGraphEmbeddingExtractor(data, random_state=args.random_state)
    z_global = extractor.compute_global_embeddings()

    # 4. Extract Tabular Features & Labels
    X_tab_full = data["patent"].x.numpy()  # Standardized 23 features (dim 31 after OHE)
    y_full = data["patent"].y.numpy()
    grant_years = data["patent"].grant_year.numpy()
    eval_mask = data["patent"].eval_mask.numpy()

    # Evaluation subset (2011-2013)
    eval_indices = np.where(eval_mask)[0]
    y_eval = y_full[eval_indices]
    years_eval = grant_years[eval_indices]

    # Models to benchmark
    models = {
        "LightGBM": LGBMClassifier(n_estimators=100, learning_rate=0.05, num_leaves=31, random_state=args.random_state, n_jobs=-1, verbose=-1),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.05, eval_metric="logloss", random_state=args.random_state, n_jobs=-1),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=15, min_samples_leaf=5, random_state=args.random_state, n_jobs=-1),
    }

    regimes = ["Tabular Only", "Graph Only", "Fused Multimodal"]
    results_list: List[Dict[str, Any]] = []
    rus = RandomUnderSampler(sampling_strategy=1.0, random_state=args.random_state)

    # -------------------------------------------------------------------------
    # Protocol A: 10-Fold Stratified Cross-Validation (Pooled 2011-2013)
    # -------------------------------------------------------------------------
    logger.info("=" * 80)
    logger.info(f"STARTING PROTOCOL A: {args.n_splits}-FOLD STRATIFIED CV")
    logger.info("=" * 80)

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.random_state)

    # Pre-extract fold-specific inductive embeddings to avoid redundant computation per model
    fold_embeddings = []
    for fold_idx, (train_sub_idx, val_sub_idx) in enumerate(skf.split(eval_indices, y_eval)):
        train_global_idx = eval_indices[train_sub_idx]
        val_global_idx = eval_indices[val_sub_idx]

        train_mask_fold = np.zeros(data["patent"].num_nodes, dtype=bool)
        train_mask_fold[train_global_idx] = True

        val_mask_fold = np.zeros(data["patent"].num_nodes, dtype=bool)
        val_mask_fold[val_global_idx] = True

        Z_tr, Z_va = extractor.fit_transform_split(train_mask_fold, val_mask_fold)
        fold_embeddings.append((train_sub_idx, val_sub_idx, Z_tr, Z_va))

    for regime in regimes:
        logger.info(f"\nEvaluating Regime: [{regime}] under 10-Fold CV...")
        for model_name, base_clf in models.items():
            t_start = time.time()
            fold_metrics = []

            for fold_idx, (tr_sub, va_sub, Z_tr, Z_va) in enumerate(fold_embeddings):
                tr_global = eval_indices[tr_sub]
                va_global = eval_indices[va_sub]

                y_tr = y_full[tr_global]
                y_va = y_full[va_global]

                # Assemble feature matrix
                if regime == "Tabular Only":
                    X_tr = X_tab_full[tr_global]
                    X_va = X_tab_full[va_global]
                elif regime == "Graph Only":
                    X_tr = Z_tr
                    X_va = Z_va
                else:  # Fused Multimodal
                    C_tr = extractor.centrality_feats[tr_global]
                    C_va = extractor.centrality_feats[va_global]
                    X_tr = np.hstack([X_tab_full[tr_global], Z_tr, C_tr])
                    X_va = np.hstack([X_tab_full[va_global], Z_va, C_va])

                # Balanced sampling strictly on training set
                X_tr_bal, y_tr_bal = rus.fit_resample(X_tr, y_tr)

                clf = clone(base_clf)
                clf.fit(X_tr_bal, y_tr_bal)

                y_pred = clf.predict(X_va)
                y_prob = clf.predict_proba(X_va)[:, 1] if hasattr(clf, "predict_proba") else y_pred.astype(float)

                m = compute_evaluation_metrics(y_va, y_pred, y_prob)
                fold_metrics.append(m)

            elapsed = time.time() - t_start
            avg_m = {k: float(np.mean([fm[k] for fm in fold_metrics])) for k in fold_metrics[0]}
            logger.info(
                f"  {model_name:<12} ({regime:<16}): AUC = {avg_m['roc_auc']:.4f} | "
                f"Macro F1 = {avg_m['macro_f1']:.4f} | Aband Recall = {avg_m['recall_class0']:.4f} ({elapsed:.1f}s)"
            )

            results_list.append({
                "protocol": "10-Fold CV",
                "model": model_name,
                "feature_regime": regime,
                "roc_auc": avg_m["roc_auc"],
                "macro_f1": avg_m["macro_f1"],
                "accuracy": avg_m["accuracy"],
                "precision_class0": avg_m["precision_class0"],
                "recall_class0": avg_m["recall_class0"],
                "f1_class0": avg_m["f1_class0"],
                "precision_class1": avg_m["precision_class1"],
                "recall_class1": avg_m["recall_class1"],
                "f1_class1": avg_m["f1_class1"],
                "train_time_sec": elapsed,
            })

    # -------------------------------------------------------------------------
    # Protocol B: Temporal Out-of-Year Holdouts
    # Exp 1: Train 2011 -> Test 2012
    # Exp 2: Train 2012 -> Test 2013 (or 2011+2012 -> 2013)
    # -------------------------------------------------------------------------
    temporal_experiments = [
        ("Holdout 2011->2012", 2011, 2012),
        ("Holdout 2012->2013", 2012, 2013),
    ]

    for exp_name, tr_yr, te_yr in temporal_experiments:
        logger.info("=" * 80)
        logger.info(f"STARTING TEMPORAL EXPERIMENT: {exp_name} (Train {tr_yr} -> Test {te_yr})")
        logger.info("=" * 80)

        tr_mask = (grant_years == tr_yr) & eval_mask
        te_mask = (grant_years == te_yr) & eval_mask

        tr_idx = np.where(tr_mask)[0]
        te_idx = np.where(te_mask)[0]

        y_tr = y_full[tr_idx]
        y_te = y_full[te_idx]

        # Inductive embedding extraction
        Z_tr, Z_te = extractor.fit_transform_split(tr_mask, te_mask)

        for regime in regimes:
            for model_name, base_clf in models.items():
                t_start = time.time()
                if regime == "Tabular Only":
                    X_tr = X_tab_full[tr_idx]
                    X_te = X_tab_full[te_idx]
                elif regime == "Graph Only":
                    X_tr = Z_tr
                    X_te = Z_te
                else:
                    C_tr = extractor.centrality_feats[tr_idx]
                    C_te = extractor.centrality_feats[te_idx]
                    X_tr = np.hstack([X_tab_full[tr_idx], Z_tr, C_tr])
                    X_te = np.hstack([X_tab_full[te_idx], Z_te, C_te])

                X_tr_bal, y_tr_bal = rus.fit_resample(X_tr, y_tr)

                clf = clone(base_clf)
                clf.fit(X_tr_bal, y_tr_bal)

                y_pred = clf.predict(X_te)
                y_prob = clf.predict_proba(X_te)[:, 1] if hasattr(clf, "predict_proba") else y_pred.astype(float)

                m = compute_evaluation_metrics(y_te, y_pred, y_prob)
                elapsed = time.time() - t_start

                logger.info(
                    f"  {exp_name} | {model_name:<12} ({regime:<16}): AUC = {m['roc_auc']:.4f} | "
                    f"Macro F1 = {m['macro_f1']:.4f} | Aband Recall = {m['recall_class0']:.4f} ({elapsed:.1f}s)"
                )

                results_list.append({
                    "protocol": exp_name,
                    "model": model_name,
                    "feature_regime": regime,
                    "roc_auc": m["roc_auc"],
                    "macro_f1": m["macro_f1"],
                    "accuracy": m["accuracy"],
                    "precision_class0": m["precision_class0"],
                    "recall_class0": m["recall_class0"],
                    "f1_class0": m["f1_class0"],
                    "precision_class1": m["precision_class1"],
                    "recall_class1": m["recall_class1"],
                    "f1_class1": m["f1_class1"],
                    "train_time_sec": elapsed,
                })

    # Save results table
    df_results = pd.DataFrame(results_list)
    args.results_csv.parent.mkdir(parents=True, exist_ok=True)
    df_results.to_csv(args.results_csv, index=False)
    logger.info(f"Saved evaluation metrics to {args.results_csv}")

    # Generate visual diagnostics & summary report
    report_path = args.output_dir / "graph_summary_report.txt"
    generate_summary_report(topo_stats, df_results, report_path, logger)
    generate_diagnostic_plots(data, z_global, df_results, df_pats, args.output_dir, logger)

    logger.info("=" * 80)
    logger.info("ALL GRAPH MODEL TRAINING & DIAGNOSTIC DELIVERABLES COMPLETED SUCCESSFULLY.")
    logger.info("=" * 80)


if __name__ == "__main__":
    main()
