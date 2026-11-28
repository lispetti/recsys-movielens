"""Part 3, Track A: make Mult-VAE's top-10 lists more genre-diverse with MMR, and measure the cost.

Steps
1. Train Mult-VAE (Part 2 settings) on train+val, once per seed (0, 1, 2).
2. For every test user take Mult-VAE's 100 best unrated movies (the candidate pool).
3. Re-rank the pool with MMR for each lambda in LAMBDAS and keep the top 10.
   lambda = 1 is plain Mult-VAE; lambda = 0 only cares about genre variety.
4. Score every list: Precision/Recall/NDCG@10 (as in Parts 1-2), intra-list diversity,
   catalogue coverage, Gini and calibration error (definitions in src/rerank.py).
5. Average over the 3 seeds; plot the accuracy-diversity curve; break the cost down by
   low- vs high-activity users (the same median split as Part 2).
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src import evaluate as ev
from src import rerank
from src.split import Split, evaluation_users

LAMBDAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
SEEDS = [0, 1, 2]
BASE = "Mult-VAE (RecPack)"
METHOD = f"MMR over Mult-VAE's top {rerank.POOL_SIZE} (scores min-max scaled to [0, 1])"
DISTANCE = "1 - cosine similarity of 0/1 genre vectors (18 genres), as in Lecture 5.1 slides 8-9"


def rerank_all(scores, user_pos, users, seen, catalogue, sim) -> dict:
    """lambda -> {user: top-10 catalogue positions}, for one trained Mult-VAE."""
    lists = {lam: {} for lam in LAMBDAS}
    for u in users:
        rated = np.searchsorted(catalogue, np.fromiter(seen[u], dtype=np.int64))
        pool, pool_scores = rerank.candidate_pool(scores[user_pos[u]], rated)
        relevance = rerank.scale_01(pool_scores)
        for lam in LAMBDAS:
            lists[lam][u] = rerank.mmr(pool, relevance, sim, lam, ev.K)
    return lists


def score(lists: dict, relevant, profiles, catalogue, sim, G) -> pd.DataFrame:
    """One row per user: accuracy, intra-list diversity and calibration error of their list."""
    rows = []
    for u, pos in lists.items():
        acc = ev.user_metrics([int(i) for i in catalogue[pos]], relevant[u])
        rows.append({"user_id": u, **acc,
                     "ild": rerank.intra_list_diversity(pos, sim),
                     "calibration": rerank.calibration_kl(profiles[u],
                                                          rerank.genre_distribution(pos, G))})
    return pd.DataFrame(rows).set_index("user_id")


def catalogue_stats(lists: dict, n_items: int) -> dict:
    """Coverage and Gini of how often each catalogue movie is recommended."""
    counts = np.zeros(n_items)
    for pos in lists.values():
        counts[pos] += 1
    return {"coverage": (counts > 0).mean(), "gini": rerank.gini(counts)}


def run(vae_config: dict | None, movies: pd.DataFrame, split: Split, results_dir: Path,
        figures_dir: Path) -> list[dict]:
    if vae_config is None:
        print("  Part 3 re-ranks Mult-VAE, so it is skipped with --skip-mult-vae")
        return []
    from src.mult_vae import MultVAE  # needs torch

    history = pd.concat([split.train, split.val])
    catalogue = np.sort(movies["item_id"].to_numpy())
    users, _ = evaluation_users(history, split.test)
    relevant, seen = ev.relevant_items(split.test), ev.seen_items(history)
    G, _ = rerank.genre_matrix(movies, catalogue)
    sim = rerank.cosine_similarity(G)
    profiles = rerank.user_genre_profiles(history, users, catalogue, G)
    activity = history.groupby("user_id").size().loc[users]
    low_users = activity.index[activity <= activity.median()]
    high_users = activity.index[activity > activity.median()]

    per_user = {lam: [] for lam in LAMBDAS}   # lambda -> one DataFrame per seed
    cat = {lam: [] for lam in LAMBDAS}        # lambda -> one coverage/Gini dict per seed
    for seed in SEEDS:
        print(f"  training Mult-VAE, seed {seed}")
        model = MultVAE(**vae_config, seed=seed).fit(history, catalogue)
        lists = rerank_all(model.scores_, model.user_pos_, users, seen, catalogue, sim)
        for lam in LAMBDAS:
            per_user[lam].append(score(lists[lam], relevant, profiles, catalogue, sim, G))
            cat[lam].append(catalogue_stats(lists[lam], len(catalogue)))

    base = pd.concat(per_user[1.0]).groupby(level=0).mean()   # plain Mult-VAE, per user
    rows, table = [], []
    for lam in LAMBDAS:
        means = pd.concat(per_user[lam]).groupby(level=0).mean()   # per-user mean over seeds
        seed_ndcg = [d["ndcg"].mean() for d in per_user[lam]]
        half = stats.t.ppf(0.975, len(SEEDS) - 1) * np.std(seed_ndcg, ddof=1) / np.sqrt(len(SEEDS))
        r = {"lambda": lam, **means.mean().to_dict(),
             "coverage": np.mean([c["coverage"] for c in cat[lam]]),
             "gini": np.mean([c["gini"] for c in cat[lam]]),
             "ndcg_ci_low": np.mean(seed_ndcg) - half, "ndcg_ci_high": np.mean(seed_ndcg) + half,
             "ndcg_low_activity": means.loc[low_users, "ndcg"].mean(),
             "ndcg_high_activity": means.loc[high_users, "ndcg"].mean(),
             "ndcg_loss_low_activity": (base - means).loc[low_users, "ndcg"].mean(),
             "ndcg_loss_high_activity": (base - means).loc[high_users, "ndcg"].mean()}
        table.append(r)
        print(f"    lambda={lam:<4g} NDCG@10={r['ndcg']:.4f}  ILD={r['ild']:.3f}  "
              f"coverage={r['coverage']:.3f}  Gini={r['gini']:.3f}  calibration={r['calibration']:.3f}")
        rows.append({"Sheet": "Part 3A - Diversity", "Base model": BASE, "Re-ranking method": METHOD,
                     "Trade-off parameter": f"lambda={lam:g}", "Item distance": DISTANCE,
                     "Precision@10": round(r["precision"], 6), "Recall@10": round(r["recall"], 6),
                     "NDCG@10": round(r["ndcg"], 6), "Intra-list diversity": round(r["ild"], 6),
                     "Catalogue coverage": round(r["coverage"], 6), "Gini": round(r["gini"], 6),
                     "Calibration error": round(r["calibration"], 6),
                     "Notes": ("lambda=1 = unmodified Mult-VAE; " if lam == 1 else "")
                              + f"test, {len(users)} users, mean of seeds 0, 1, 2; NDCG@10 95% "
                              f"t-interval over seeds [{r['ndcg_ci_low']:.4f}, {r['ndcg_ci_high']:.4f}]; "
                              f"NDCG@10 low-activity users {r['ndcg_low_activity']:.4f}, "
                              f"high-activity users {r['ndcg_high_activity']:.4f}"})

    table = pd.DataFrame(table)
    table.to_csv(results_dir / "part3_sweep.csv", index=False)
    plot(table, figures_dir / "part3_frontier.png")
    return rows


def plot(t: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, yellow = "#257de0", "#f47230", "#f2a600"
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))

    ax = axes[0]
    ax.plot(t["ild"], t["ndcg"], "-o", color=blue, lw=2, ms=4)
    for _, r in t.iterrows():
        if r["lambda"] in (1.0, 0.8, 0.6, 0.4, 0.2, 0.0):
            ax.annotate(f"λ={r['lambda']:g}", (r["ild"], r["ndcg"]), textcoords="offset points",
                        xytext=(5, 4), fontsize=8, color="#666666")
    ax.set_xlabel("Intra-list diversity (genres)")
    ax.set_ylabel("NDCG@10")
    ax.set_title("(a) Accuracy–diversity frontier", loc="left", fontsize=10)

    ax = axes[1]
    ax.plot(t["lambda"], t["coverage"], "-o", color=blue, lw=2, ms=4, label="catalogue coverage")
    ax.plot(t["lambda"], t["gini"], "-o", color=orange, lw=2, ms=4, label="Gini")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("λ")
    ax.set_title("(b) Coverage and Gini", loc="left", fontsize=10)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[2]
    ax.plot(t["lambda"], t["calibration"], "-o", color=yellow, lw=2, ms=4)
    ax.set_xlabel("λ")
    ax.set_ylabel("KL divergence (nats)")
    ax.set_title("(c) Calibration error (lower = closer to taste)", loc="left", fontsize=10)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, color="#e6e6e6")
        ax.set_axisbelow(True)
    for ax in axes[1:]:
        ax.invert_xaxis()  # left = plain Mult-VAE, right = most diverse
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
