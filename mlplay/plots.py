"""Matplotlib figure builders (no Streamlit imports)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]


def _cm(n):
    return matplotlib.colors.ListedColormap(PALETTE[:max(n, 1)])


def confusion_fig(cm, names):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(cm)), names, rotation=45, ha="right")
    ax.set_yticks(range(len(cm)), names)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    return fig


def residual_fig(y_true, y_pred):
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    axs[0].scatter(y_pred, y_true - y_pred, s=14, alpha=.7)
    axs[0].axhline(0, color="k", lw=1)
    axs[0].set(xlabel="Predicted", ylabel="Residual (true - predicted)", title="Residuals (test set)")
    axs[1].scatter(y_true, y_pred, s=14, alpha=.7)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    axs[1].plot([lo, hi], [lo, hi], "k--", lw=1)
    axs[1].set(xlabel="True", ylabel="Predicted", title="Predicted vs true (test set)")
    fig.tight_layout()
    return fig


def boundary_fig(xx, yy, Z, X2, y, projected, evr, class_names=None):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    n = len(np.unique(y))
    ax.contourf(xx, yy, Z, alpha=.25, cmap=_cm(n), levels=np.arange(-.5, n + .5) if Z.max() < n else None)
    for i, c in enumerate(np.unique(y)):
        ax.scatter(X2[y == c, 0], X2[y == c, 1], s=18, color=PALETTE[i % 7], edgecolor="k", lw=.3,
                   label=(class_names[c] if class_names else str(c)))
    ax.legend(fontsize=8)
    if projected:
        ax.set(xlabel=f"PC1 ({evr[0]:.0%} var)", ylabel=f"PC2 ({evr[1]:.0%} var)")
    else:
        ax.set(xlabel="feature 1", ylabel="feature 2")
    ax.set_title("Decision regions" + (" (model refit on 2 PCA components)" if projected else ""), fontsize=10)
    fig.tight_layout()
    return fig


def learning_curve_fig(sizes, tr, va, metric):
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for arr, lab, c in [(tr, "train", PALETTE[0]), (va, "validation (5-fold CV)", PALETTE[1])]:
        m, s = arr.mean(1), arr.std(1)
        ax.plot(sizes, m, "o-", label=lab, color=c)
        ax.fill_between(sizes, m - s, m + s, alpha=.15, color=c)
    ax.set(xlabel="Training examples", ylabel=metric, title="Learning curve"); ax.legend()
    fig.tight_layout()
    return fig


def cluster_fig(X2, labels, evr=None, title="Clusters"):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for i, c in enumerate(sorted(set(labels))):
        m = labels == c
        ax.scatter(X2[m, 0], X2[m, 1], s=18, color="#999" if c == -1 else PALETTE[i % 7],
                   label="noise" if c == -1 else f"cluster {c}", edgecolor="k", lw=.3)
    ax.legend(fontsize=8)
    if evr is not None:
        ax.set(xlabel=f"PC1 ({evr[0]:.0%} var)", ylabel=f"PC2 ({evr[1]:.0%} var)")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def sweep_fig(rows):
    ks = [r["k"] for r in rows]
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.6))
    axs[0].plot(ks, [r["inertia"] for r in rows], "o-"); axs[0].set(xlabel="k", ylabel="Inertia", title="Elbow")
    axs[1].plot(ks, [r["silhouette"] for r in rows], "o-", color=PALETTE[1])
    axs[1].set(xlabel="k", ylabel="Silhouette", title="Silhouette (higher is better)")
    fig.tight_layout()
    return fig


def pca_fig(evr):
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    x = np.arange(1, len(evr) + 1)
    ax.bar(x, evr, label="per component"); ax.plot(x, np.cumsum(evr), "o-", color=PALETTE[3], label="cumulative")
    ax.set(xlabel="Principal component", ylabel="Explained variance ratio", title="PCA explained variance"); ax.legend()
    fig.tight_layout()
    return fig


def gd_fig(info, upto: int):
    W, B, L = info["grid"]
    p = info["path"][: upto + 1]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.contourf(W, B, L, levels=25, cmap="viridis_r")
    ax.plot(p[:, 0], p[:, 1], "o-", color="#d62728", ms=3)
    ax.plot(*p[-1], "o", color="white", mec="#d62728")
    ax.set_xlabel("slope w"); ax.set_ylabel("intercept b"); ax.set_title(f"Loss surface, step {upto}")
    fig.tight_layout()
    return fig


def kmeans_step_fig(X2, step, title="K-Means"):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(X2[:, 0], X2[:, 1], c=[PALETTE[l % 7] for l in step["labels"]], s=12, alpha=.6)
    c = step["centroids"]
    ax.scatter(c[:, 0], c[:, 1], marker="X", s=160, c="black", edgecolor="white")
    ax.set_title(f"{title}: iteration {step['iter']}, inertia {step['inertia']:.1f}")
    fig.tight_layout()
    return fig


def gmm_step_fig(X2, step):
    from matplotlib.patches import Ellipse
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(X2[:, 0], X2[:, 1], c=[PALETTE[l % 7] for l in step["labels"]], s=12, alpha=.6)
    for j, (m, cv) in enumerate(zip(step["means"], step["covariances"])):
        vals, vecs = np.linalg.eigh(cv)
        ang = np.degrees(np.arctan2(vecs[1, 1], vecs[0, 1]))
        ax.add_patch(Ellipse(m, 4 * np.sqrt(vals[1]), 4 * np.sqrt(vals[0]), angle=ang, fill=False,
                             ec=PALETTE[j % 7], lw=2))
    ax.set_title(f"EM step {step['iter']}, log-likelihood {step['log_likelihood']:.1f}")
    fig.tight_layout()
    return fig


def complexity_fig(param, values, tr, va, metric):
    fig, ax = plt.subplots(figsize=(6, 4))
    for arr, lab, col in [(tr, "train", "#1f77b4"), (va, "cross-validated", "#d62728")]:
        m, s = arr.mean(1), arr.std(1)
        ax.plot(values, m, "o-", label=lab, color=col)
        ax.fill_between(values, m - s, m + s, alpha=.15, color=col)
    best = int(np.argmax(va.mean(1)))
    ax.axvline(values[best], ls="--", color="grey")
    ax.set_xlabel(param); ax.set_ylabel(metric); ax.legend()
    ax.set_ylim(max(-0.5, min(va.mean(1).min(), tr.mean(1).min()) - .05), 1.02)
    ax.set_title("Bias-variance: train vs cross-validated score")
    fig.tight_layout()
    return fig


def importance_fig(rows):
    fig, ax = plt.subplots(figsize=(5.5, max(2, .35 * len(rows) + 1)))
    r = rows[::-1]
    ax.barh([x["feature"] for x in r], [x["importance"] for x in r], xerr=[x["std"] for x in r], color="#1f77b4")
    ax.set_xlabel("score drop when feature is shuffled"); ax.set_title("Permutation importance (test split)")
    fig.tight_layout()
    return fig


def pdp_fig(grid, avg, name, ylabel):
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(grid, avg, color="#d62728"); ax.set_xlabel(name); ax.set_ylabel(ylabel)
    ax.set_title(f"Partial dependence on {name}")
    fig.tight_layout()
    return fig


def projection_fig(Z, y, title, names=None):
    fig, ax = plt.subplots(figsize=(5, 4))
    for i, c in enumerate(np.unique(y)):
        ax.scatter(Z[y == c, 0], Z[y == c, 1] if Z.shape[1] > 1 else np.zeros((y == c).sum()), s=14,
                   color=PALETTE[i % 7], label=names[i] if names and i < len(names) else str(c))
    ax.set_title(title); ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def search_fig(cs, gs, Z, grid_res, rand_res):
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    ax = axs[0]
    im = ax.imshow(Z, origin="lower", aspect="auto", cmap="viridis",
                   extent=[cs[0], cs[-1], gs[0], gs[-1]])
    for res, mk, col, lab in [(grid_res, "s", "white", "grid"), (rand_res, "o", "#ff7f0e", "random")]:
        p = np.array(res["points"])
        ax.scatter(p[:, 0], p[:, 1], marker=mk, c=col, edgecolor="black", s=40, label=lab)
    fig.colorbar(im, ax=ax, label="CV accuracy")
    ax.set_xlabel("log10 C"); ax.set_ylabel("log10 gamma"); ax.legend(fontsize=8)
    ax.set_title("Sampled points over CV-accuracy surface")
    for res, col, lab in [(grid_res, "#1f77b4", "grid"), (rand_res, "#ff7f0e", "random")]:
        axs[1].plot(range(1, len(res["best_so_far"]) + 1), res["best_so_far"], "o-", color=col, label=lab)
    axs[1].set_xlabel("evaluations"); axs[1].set_ylabel("best CV accuracy so far"); axs[1].legend()
    axs[1].set_title("Best score vs evaluations")
    fig.tight_layout()
    return fig
