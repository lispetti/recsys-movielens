"""MMR re-ranking over genre vectors, and the beyond-accuracy metrics (Lecture 5.1, slides 7-9).

Item representation: each movie is a 0/1 vector over the 18 MovieLens genres.
Item distance (as in Lecture 5.1, slides 8-9): 1 - cosine similarity of the genre vectors.
    cosine(i, j) = shared genres / sqrt(genres of i * genres of j)
    e.g. Action|Drama vs Drama|Comedy: 1 / sqrt(2 * 2) = 0.5, so distance 0.5.

MMR (Lecture 5.1, slide 9): fill the list one item at a time, each time taking the item with the
highest   lambda * relevance(i) - (1 - lambda) * max similarity of i to the items already picked.

Metrics (Lecture 5.1, slide 7):
    intra-list diversity  average distance over all pairs of items in a list
    catalogue coverage    share of the catalogue recommended to at least one user
    Gini                  inequality of how often each catalogue movie is recommended
                          (0 = all equally often, close to 1 = a few movies get almost everything)
    calibration error     divergence between the user's own genre distribution and the list's
                          genre distribution (KL divergence, Steck 2018), per user, then averaged
"""
import numpy as np
import pandas as pd

from src.split import RELEVANT_THRESHOLD

POOL_SIZE = 100            # MMR picks from Mult-VAE's 100 best unrated movies
CALIBRATION_ALPHA = 0.01   # tiny mix of p into q so the KL divergence is never infinite


# ---------------------------------------------------------------- genre vectors and similarity

def genre_matrix(movies: pd.DataFrame, catalogue: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """(movies x genres) 0/1 matrix, rows in catalogue order, and the genre names."""
    genres = sorted({g for gs in movies["genres"] for g in gs})
    col = {g: c for c, g in enumerate(genres)}
    by_item = movies.set_index("item_id")["genres"]
    G = np.zeros((len(catalogue), len(genres)), dtype=np.float32)
    for row, item in enumerate(catalogue):
        G[row, [col[g] for g in by_item[item]]] = 1.0
    return G, genres


def cosine_similarity(G: np.ndarray) -> np.ndarray:
    """(movies x movies) cosine similarity of genre vectors. Every movie has a genre, so no 0/0."""
    norms = np.sqrt(G.sum(axis=1))
    return ((G @ G.T) / np.outer(norms, norms)).astype(np.float32)


# ---------------------------------------------------------------- re-ranking

def candidate_pool(scores: np.ndarray, rated_pos: np.ndarray, size: int = POOL_SIZE
                   ) -> tuple[np.ndarray, np.ndarray]:
    """The `size` best catalogue positions by score, leaving out movies the user already rated."""
    s = scores.astype(np.float64).copy()
    s[rated_pos] = -np.inf
    order = np.argsort(-s, kind="stable")[:size]  # ties broken by item id, as in Parts 1-2
    return order, s[order]


def scale_01(x: np.ndarray) -> np.ndarray:
    """Min-max scale to [0, 1], so relevance is on the same scale as similarity."""
    lo, hi = x.min(), x.max()
    return (x - lo) / (hi - lo) if hi > lo else np.ones(len(x))


def mmr(pool: np.ndarray, relevance: np.ndarray, sim: np.ndarray, lam: float, k: int) -> np.ndarray:
    """Greedy MMR. pool = candidate catalogue positions (best first), relevance = their relevance.
    Returns the k picked positions in order. lambda = 1 gives back the top-k by relevance."""
    sim_pool = sim[np.ix_(pool, pool)]
    max_sim = np.zeros(len(pool))       # each candidate's max similarity to the picked items
    picked = np.zeros(len(pool), dtype=bool)
    order = []
    for _ in range(min(k, len(pool))):
        value = lam * relevance - (1 - lam) * max_sim
        value[picked] = -np.inf
        best = int(np.argmax(value))    # on a tie, the candidate ranked higher by the base model
        order.append(best)
        picked[best] = True
        max_sim = np.maximum(max_sim, sim_pool[best])
    return pool[order]


# ---------------------------------------------------------------- metrics

def intra_list_diversity(positions: np.ndarray, sim: np.ndarray) -> float:
    """Average distance (1 - similarity) over all pairs of items in one list."""
    n = len(positions)
    block = sim[np.ix_(positions, positions)]
    off_diagonal = block.sum() - np.trace(block)
    return float(1 - off_diagonal / (n * (n - 1)))


def gini(counts: np.ndarray) -> float:
    """Gini coefficient of how often each movie is recommended."""
    x = np.sort(np.asarray(counts, dtype=np.float64))
    n = len(x)
    ranks = np.arange(1, n + 1)
    return float(((2 * ranks - n - 1) * x).sum() / (n * x.sum()))


def genre_distribution(positions: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Genre distribution of a set of movies; a movie with 2 genres gives 1/2 to each. Sums to 1."""
    per_movie = G[positions] / G[positions].sum(axis=1, keepdims=True)
    return per_movie.mean(axis=0)


def calibration_kl(p: np.ndarray, q: np.ndarray, alpha: float = CALIBRATION_ALPHA) -> float:
    """KL(p || q~) with q~ = (1 - alpha) q + alpha p. p = user's history, q = the list."""
    q_mix = (1 - alpha) * q + alpha * p
    mask = p > 0
    return float((p[mask] * np.log(p[mask] / q_mix[mask])).sum())


def user_genre_profiles(history: pd.DataFrame, users: np.ndarray, catalogue: np.ndarray,
                        G: np.ndarray) -> dict:
    """Each user's genre distribution over the movies they liked (rating >= 4) in the history
    (all their rated movies if they liked none)."""
    profiles = {}
    for u, h in history[history["user_id"].isin(users)].groupby("user_id"):
        liked = h[h["rating"] >= RELEVANT_THRESHOLD]
        items = (liked if len(liked) else h)["item_id"].to_numpy()
        profiles[u] = genre_distribution(np.searchsorted(catalogue, items), G)
    return profiles
