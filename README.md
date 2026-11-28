# Recommender Systems Course Project: MovieLens 1M

Team project for the Recommender Systems course (Tampere University).

Parts 1, 2 and 3 (Part 3: Track A, diversity and popularity bias).

## Requirements

- **Python 3.10** (developed on 3.10.6; any 3.10.x works). If you don't have it, install it from
  https://www.python.org/downloads/release/python-31011/ (installers for Windows and macOS).
  It installs alongside any other Python version you already have.
- Packages pinned in `requirements.txt`

## Setup

Run these from the repository folder. All later commands assume the virtual environment is activated.

macOS / Linux:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run the activation script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

## Data

Download MovieLens 1M from GroupLens (https://grouplens.org/datasets/movielens/1m/) and extract it
into a `data` folder.

macOS / Linux:

```bash
mkdir data
curl -L -o data/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
tar -xf data/ml-1m.zip -C data
```

Windows 10+ (PowerShell; note `curl.exe`, not `curl`):

```powershell
mkdir data
curl.exe -L -o data/ml-1m.zip https://files.grouplens.org/datasets/movielens/ml-1m.zip
tar -xf data/ml-1m.zip -C data
```

Alternatively, download the zip in a browser and extract it into `data/`.

This creates `data/ml-1m/` containing `ratings.dat`, `movies.dat` and `users.dat`.
The dataset is not included in this repository (see GroupLens usage terms).

## Running

One command reproduces every number and figure (written to `results/` and `figures/`):

```bash
python run_all.py --data-dir data/ml-1m
```

The run takes about 40 minutes on a laptop CPU, most of it Mult-VAE training (Parts 2 and 3).

To leave Mult-VAE out (for a quick check, or on a machine without torch, such as an Intel Mac,
for which torch 2.5.1 is not available), add `--skip-mult-vae`. `results/results.csv` then has
no Mult-VAE rows and no Part 3 rows (Part 3 re-ranks Mult-VAE), so the report's numbers always
come from the full command above.

```bash
python run_all.py --data-dir data/ml-1m --skip-mult-vae
```

`results/results.csv` holds the rows of every results-template tab; its `Sheet` column names the tab.

The self-implemented algorithm is the Markov-chain sequential recommender in `src/markov.py`
(Lecture 4.1, slides 6-7). Its unit test, which checks it against the lecture's worked example and a
literal implementation of the formula, runs with `python -m tests.check_markov`.

Part 2 models: Mult-VAE (`src/mult_vae.py`, RecPack), the Markov chain (`src/markov.py`,
self-implemented) and ALS matrix factorization (`src/als.py`, the `implicit` library).
## Part 3 (Track A): MMR diversity re-ranking

`src/part3.py` runs it and `src/rerank.py` holds MMR and the metrics. Mult-VAE (Part 2 settings,
seeds 0, 1, 2) gives each test user its 100 best unrated movies; MMR (Lecture 5.1, slide 9) picks
10 of them, trading Mult-VAE's score against genre similarity (cosine on the 18-genre vectors, as in the
lecture) with
lambda = 1.0, 0.9, ..., 0.0. Outputs: the `Part 3A - Diversity` rows of `results/results.csv`,
`results/part3_sweep.csv` and `figures/part3_frontier.png`.

Unit test (reproduces the Lecture 5.1 MMR example, then checks MMR and the metrics against slow
literal versions): `python -m tests.check_mmr`.
