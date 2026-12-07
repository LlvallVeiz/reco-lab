# reco-lab — a recommender-systems lab from scratch

A complete, self-contained recommender-systems laboratory in pure Python
(+ NumPy / Matplotlib). It generates a synthetic ratings dataset with
*planted* latent structure, then implements and honestly compares five
recommenders on a held-out split:

- **Matrix factorization (MF)** trained by stochastic gradient descent,
  with user/item biases and a recorded learning curve
- **User-based collaborative filtering** (k-NN, Pearson correlation)
- **Item-based collaborative filtering** (k-NN, cosine similarity)
- **Content-based filtering** over item genre features
- **Popularity baseline** (Bayesian-average ranking), which doubles as
  the cold-start fallback for every other method

Everything is deterministic: all randomness flows from seeded
`numpy.random.Generator` instances, so a given seed reproduces the same
dataset, the same split, and the same trained model bit-for-bit.

## Demo results

Default dataset (150 users × 100 items, 4,461 ratings, density ≈ 0.30,
seed 42), per-user holdout of 20%, relevance = held-out rating ≥ 4:

```
dataset: 150 users x 100 items, 4461 ratings; test triples: 891
global-mean baseline RMSE: 1.1771
method          RMSE     MAE    P@10    R@10
--------------------------------------------
mf            0.8233  0.6578  0.0650  0.2575
user-cf       1.0541  0.8534  0.0490  0.2051
item-cf       1.0625  0.8681  0.0545  0.2247
content       1.1337  0.9242  0.0462  0.1679
popularity    1.1781  0.9645  0.0462  0.1735
```

Matrix factorization recovers the planted latent factors and cuts RMSE
by ~30% versus predicting the global mean for everyone. The
neighbourhood methods beat popularity but cannot match MF here — with
only ~24 train ratings per user, co-rating overlap is thin. That is the
expected, textbook ordering for this regime, and the lab makes it
measurable rather than asserted.

## The math

### Synthetic data with planted structure

Each user `u` and item `i` gets a latent factor vector
`p_u, q_i ~ N(0, 0.65²)` in `R^K` (K = 8 by default), biases
`b_u, b_i ~ N(0, 0.35²)`, and ratings are generated as

```
r_ui = clip(round(mu + b_u + b_i + p_u · q_i + eps), 1, 5),   eps ~ N(0, 0.3²)
```

with `mu = 3.3`. A Bernoulli(density) mask decides which ratings are
observed, then sparse rows/columns are topped up so every user has at
least 5 ratings and every item at least 3. Item genre features are
derived from the item factors: each of the 6 genres is a random
prototype direction in factor space, and an item's genre is the
prototype it aligns with most — so content features are genuinely
correlated with the planted preferences, not independent noise.

### Similarities

Cosine similarity and Pearson correlation (mean-centred cosine):

```
cos(a, b)     = (a · b) / (||a|| ||b||)
pearson(a, b) = cos(a - mean(a), b - mean(b))
```

Pearson is invariant to a user's personal rating offset: a strict rater
and a generous rater with the same taste pattern correlate at exactly 1.
Pairwise similarities use **co-rated entries only**; pairs with fewer
than 2 co-rated entries are treated as unrelated (similarity 0), since
a correlation from a single shared item is meaningless.

### User-based CF (Herlocker et al., 1999)

```
r_hat_ui = mean_u + Σ_v sim(u,v) (r_vi − mean_v) / Σ_v |sim(u,v)|
```

over the k most similar users `v` who rated item `i` (positive
similarities only).

### Item-based CF (Sarwar et al., 2001)

```
r_hat_ui = Σ_j sim(i,j) r_uj / Σ_j |sim(i,j)|
```

over the k items `j` most similar to `i` that user `u` has rated.

### Matrix factorization (Koren, Bell & Volinsky, 2009)

```
r_hat_ui = mu + b_u + b_i + p_u · q_i
```

trained by minimising the L2-regularised squared error over observed
ratings,

```
Σ_(u,i) (r_ui − r_hat_ui)² + λ (||p_u||² + ||q_i||² + b_u² + b_i²)
```

via SGD. With `e_ui = r_ui − r_hat_ui`, each observed rating triggers:

```
b_u += lr (e_ui − λ b_u)
b_i += lr (e_ui − λ b_i)
p_u += lr (e_ui q_i − λ p_u)
q_i += lr (e_ui p_u − λ q_i)        (p_u taken before its own update)
```

Updates are shuffled every epoch with the seeded RNG. Train and test
RMSE are recorded after each epoch (the learning curve). Defaults —
12 factors, `lr = 0.02`, `λ = 0.05`, 100 epochs — were chosen by
sweeping hyperparameters on the synthetic data: with fewer epochs the
model is visibly undertrained (test RMSE still improving at epoch 100
for small learning rates), while much stronger regularisation prevents
the factors from forming at all.

### Content-based filtering

A user profile is the mean-centred, ratings-weighted average of rated
items' feature vectors:

```
profile_u = Σ_i (r_ui − mean_u) f_i / Σ_i |r_ui − mean_u|
r_hat_ui  = clip(mean_u + cos(profile_u, f_i) · scale_u, 1, 5)
```

where `scale_u` is the user's rating standard deviation (floored at
0.5). Liked items pull the profile toward their genres; disliked items
push it away. With one-hot genre features, all items of the same genre
share a predicted rating, so ranking ties are broken deterministically
by item index.

### Popularity and cold start

Items are ranked by a Bayesian-average score that shrinks small-sample
means toward the global mean:

```
score_i = (Σ_u r_ui + m · mu) / (n_i + m),    m = 5
```

Every method shares one fallback ladder for prediction — item mean →
user mean → global mean — and cold-start users (no train ratings)
receive the popularity ranking. MF additionally uses whichever bias
terms are known: a cold user rating a known item gets `mu + b_i`.

### Metrics

RMSE and MAE over held-out triples, plus ranking quality with
relevance = held-out rating ≥ 4:

```
Precision@K = |recommended[:K] ∩ relevant| / K
Recall@K    = |recommended[:K] ∩ relevant| / |relevant|
```

macro-averaged over users with at least one relevant held-out item.
The split is a seeded per-user holdout: every user with ≥ 2 ratings
contributes to both train and test, and train/test are disjoint.

## Usage

Requires Python 3.12, NumPy and Matplotlib (`requirements.txt`).
Run everything from the project root.

```bash
# 1. Generate a synthetic dataset (.npz or .json)
python3 -m reco_lab generate --out dataset.npz
python3 -m reco_lab generate --users 200 --items 120 --density 0.25 --seed 7 --out big.npz

# 2. Train matrix factorization and print metrics
python3 -m reco_lab train --data dataset.npz
python3 -m reco_lab train --data dataset.npz --mf-factors 20 --epochs 150 --lr 0.01 --reg 0.1

# 3. Compare all five methods on a held-out split
python3 -m reco_lab evaluate --data dataset.npz --k 10

# 4. Top-N recommendations for one user
python3 -m reco_lab recommend --data dataset.npz --user 0 --method mf --n 5
python3 -m reco_lab recommend --data dataset.npz --user 0 --method user-cf
python3 -m reco_lab recommend --data dataset.npz --user 0 --method item-cf
python3 -m reco_lab recommend --data dataset.npz --user 0 --method content
python3 -m reco_lab recommend --data dataset.npz --user 0 --method popularity

# 5. Plot the MF learning curve + method comparison (PNG)
python3 -m reco_lab plot --data dataset.npz --out reco_lab_plot.png
```

`--data` is optional for `train` / `recommend` / `evaluate` / `plot`:
omit it and a synthetic dataset is generated on the fly from
`--users / --items / --factors / --density / --seed`.

As a library:

```python
from reco_lab import generate_synthetic, train_test_split, MatrixFactorization
from reco_lab.metrics import evaluate_recommender, global_mean_rmse

ds = generate_synthetic(seed=42)
train, test = train_test_split(ds.ratings, seed=42)
mf = MatrixFactorization(train, seed=42).fit(test_triples=test)
print("baseline", global_mean_rmse(train, test))
print(evaluate_recommender(mf, test, k=10))
print(mf.recommend(user=0, n=10))
```

## Project structure

```
reco-lab/
├── reco_lab/
│   ├── __init__.py      public API re-exports
│   ├── __main__.py      `python3 -m reco_lab` entry point
│   ├── data.py          synthetic generator, split, .npz/.json IO
│   ├── similarity.py    cosine + Pearson over co-rated entries
│   ├── cf.py            user-CF, item-CF, popularity, global-mean
│   ├── mf.py            SGD matrix factorization + learning curve
│   ├── content.py       content-based filtering
│   ├── metrics.py       RMSE, MAE, Precision@K, Recall@K, evaluation
│   └── cli.py           argparse CLI (generate/train/recommend/evaluate/plot)
├── tests/
│   └── test_reco_lab.py 55 unittest tests
├── requirements.txt
└── README.md
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

55 tests, all passing. Highlights:

- **MF beats the global-mean baseline** by a wide, verified margin on
  seeded data with planted latent structure (asserted margin 0.10 RMSE;
  observed ≈ 0.35), and its train RMSE falls across epochs
- **Similarity known cases**: identical vectors → 1, orthogonal → 0,
  opposite → −1, Pearson invariant to shift and positive scale
- **Precision@K / Recall@K hand case**: recommendations
  `[10, 20, 30, 40, 50]` against relevant `{20, 40, 60}` give
  P@5 = 0.4 and R@5 = 2/3 exactly
- **Tiny hand-built matrices** for user-CF (exact prediction 13/3) and
  item-CF, plus the no-overlap → item-mean fallback
- **Cold start**: a user with no ratings receives exactly the
  popularity ranking from every method; unseen item → user mean;
  unseen user + item → global mean
- **Determinism**: seeded generation and seeded SGD training reproduce
  identical ratings, factors, and predictions
- **CLI smoke tests**: `generate` → `train` / `evaluate` /
  `recommend` (all five methods) / `plot` all exit 0, and `plot`
  writes a real PNG

## Design decisions

- **Dense matrix with 0 = unrated.** Ratings live in [1, 5], so 0 is an
  unambiguous missing marker and keeps the code (and the hand-checkable
  tests) simple at lab scale.
- **Positive-similarity neighbours only** in CF, the standard
  Herlocker/Sarwar practice: negatively correlated neighbours add noise
  faster than signal at small overlap.
- **Predictions are clipped to [1, 5]** before scoring, for every
  method, so RMSE comparisons are apples-to-apples.
- **Hyperparameters were swept, not guessed.** SGD at `lr = 0.005` is
  still improving at epoch 100; `lr = 0.02, λ = 0.05`, 100 epochs,
  12 factors is the knee of the sweep on the default data.
- **Synthetic data is a feature, not a shortcut.** Because the true
  factors are known, "MF should win, and by roughly how much" is a
  testable claim — the test suite asserts it with a generous margin.

## References

- Koren, Y., Bell, R., & Volinsky, C. (2009). Matrix factorization
  techniques for recommender systems. *IEEE Computer*, 42(8), 30–37.
- Herlocker, J. L., Konstan, J. A., Borchers, A., & Riedl, J. (1999).
  An algorithmic framework for performing collaborative filtering.
  *Proc. SIGIR '99*, 230–237.
- Sarwar, B., Karypis, G., Konstan, J., & Riedl, J. (2001). Item-based
  collaborative filtering recommendation algorithms. *Proc. WWW '01*,
  285–295.
