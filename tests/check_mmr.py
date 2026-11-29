"""Check MMR and the metrics: first the worked example of Lecture 5.1 (slides 8-9), then random
data against slow, literal versions.

Run:  python -m tests.check_mmr
"""
import itertools

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_kl

from src import rerank


def lecture_example() -> None:
    """Lecture 5.1, slides 8-9: five items, genres Action/Drama/Comedy, lambda = 0.5."""
    movies = pd.DataFrame({"item_id": [1, 2, 3, 4, 5],
                           "genres": [["A", "D"], ["C"], ["D", "C"], ["A", "D"], ["A"]]})
    relevance = {1: 0.95, 4: 0.90, 3: 0.70, 5: 0.60, 2: 0.40}
    catalogue = np.array([1, 2, 3, 4, 5])
    G, _ = rerank.genre_matrix(movies, catalogue)
    sim = rerank.cosine_similarity(G)
    pos = {item: item - 1 for item in catalogue}  # catalogue position of item i is i - 1

    # slide 8: distances
    for (a, b), d in {(1, 4): 0.00, (1, 3): 0.50, (1, 2): 1.00, (3, 2): 0.29}.items():
        assert abs((1 - sim[pos[a], pos[b]]) - d) < 0.005, (a, b)
    top3 = np.array([pos[1], pos[4], pos[3]])
    assert abs(rerank.intra_list_diversity(top3, sim) - 0.33) < 0.005

    # slide 9: MMR picks i1, then i2, then i3 (i4 is never picked)
    pool = np.array([pos[i] for i in relevance])            # sorted by relevance, best first
    rel = np.array(list(relevance.values()))
    picked = [int(catalogue[p]) for p in rerank.mmr(pool, rel, sim, lam=0.5, k=3)]
    assert picked == [1, 2, 3], picked
    assert abs(rerank.intra_list_diversity(np.array([pos[i] for i in picked]), sim) - 0.60) < 0.005
    print("lecture 5.1 example: distances, ILD 0.33 -> 0.60 and MMR picks {i1, i2, i3} all match")


def literal_cosine(a: set, b: set) -> float:
    return len(a & b) / np.sqrt(len(a) * len(b))


def literal_mmr(pool: list, rel: dict, genres: dict, lam: float, k: int) -> list:
    """Textbook MMR on Python sets, written separately from rerank.mmr."""
    chosen = []
    while len(chosen) < k:
        best, best_val = None, -np.inf
        for i in pool:  # pool is best-first, so '>' keeps the higher-ranked item on a tie
            if i in chosen:
                continue
            penalty = max((literal_cosine(genres[i], genres[j]) for j in chosen), default=0.0)
            val = lam * rel[i] - (1 - lam) * penalty
            if val > best_val + 1e-9:
                best, best_val = i, val
        chosen.append(best)
    return chosen


def random_data() -> None:
    rng = np.random.default_rng(0)
    for trial in range(30):
        genres = {i: set(rng.choice(6, size=rng.integers(1, 4), replace=False).tolist())
                  for i in range(60)}
        movies = pd.DataFrame({"item_id": list(genres),
                               "genres": [[f"g{g}" for g in sorted(genres[i])] for i in genres]})
        catalogue = np.arange(60)
        G, _ = rerank.genre_matrix(movies, catalogue)
        sim = rerank.cosine_similarity(G)
        scores = rng.normal(size=60)
        rated = rng.choice(60, size=5, replace=False)
        pool, pool_scores = rerank.candidate_pool(scores, rated, size=25)
        assert list(pool) == [i for i in np.argsort(-scores) if i not in rated][:25]
        rel = rerank.scale_01(pool_scores)
        for lam in [1.0, 0.8, 0.5, 0.2, 0.0]:
            ours = rerank.mmr(pool, rel, sim, lam, k=10).tolist()
            assert ours == literal_mmr(pool.tolist(), dict(zip(pool.tolist(), rel)), genres, lam, 10)
            ild = np.mean([1 - literal_cosine(genres[i], genres[j])
                           for i, j in itertools.combinations(ours, 2)])
            assert abs(ild - rerank.intra_list_diversity(np.array(ours), sim)) < 1e-5
        assert rerank.mmr(pool, rel, sim, 1.0, 10).tolist() == pool[:10].tolist()

    # Gini: equal counts -> 0; everything on one of 50 movies -> 49/50; mean-difference formula
    assert np.isclose(rerank.gini(np.ones(50)), 0.0)
    assert np.isclose(rerank.gini(np.r_[np.zeros(49), 7]), 49 / 50)
    x = rng.integers(0, 20, size=40)
    assert np.isclose(rerank.gini(x), np.abs(x[:, None] - x[None, :]).sum() / (2 * 40 ** 2 * x.mean()))
    # calibration KL equals scipy's KL; a list with the user's own mix has error 0
    p, q = rng.dirichlet(np.ones(8)), rng.dirichlet(np.ones(8))
    a = rerank.CALIBRATION_ALPHA
    assert np.isclose(rerank.calibration_kl(p, q), scipy_kl(p, (1 - a) * q + a * p))
    assert np.isclose(rerank.calibration_kl(p, p), 0.0)
    print("random data: MMR and ILD match literal versions (30 x 5 lambdas); Gini and KL correct")


if __name__ == "__main__":
    lecture_example()
    random_data()
