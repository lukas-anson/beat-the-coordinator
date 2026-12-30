# Beat the Coordinator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Learn model training by building a game where you and a model both guess run or pass.

**Architecture:** Small tested Python modules handle data, features and scoring. Five notebooks teach one idea each and call those modules. The best model exports real plays to JSON for a static web page.

**Tech Stack:** Python 3.11+, pandas, scikit-learn, PyTorch (CPU), Jupyter, pytest, plain HTML/JS

**Spec:** `docs/superpowers/specs/2026-12-30-run-pass-game-design.md`

## Global Constraints
- **Learner steps are marked YOU.** The agent supplies the explanation, signature and check, then stops. It does not write the body unless asked.
- Train 2018-2022. Tune on 2023. Game plays come from 2024. Test on 2025 once, in Task 6 only.
- "Pass" is the nflverse `pass` column (called dropback: includes sacks and scrambles).
- Features must be known before the snap.
- Target: beat 0.739 accuracy on 2023. Baseline (always pass): about 0.613.
- Fix random seeds at 42. Downloaded data stays in `data/`, which git ignores.

## Review Focus
- Missing down (two-point tries): dropped, never filled in. Task 1.
- Kneels and spikes: excluded, since they are not real guesses. Task 1.
- A team's first game of a season has no history: tendency uses the league average so far. Task 4.
- Interrupted download: no partial file is mistaken for a good one. Task 1.
- Double-clicking a guess in the game: scores once. Task 7.

## Files
`src/btc/{data,features,evaluate,net,export}.py`, `tests/`, `notebooks/01..05`, `web/index.html`, `web/plays.json`

---

### Task 1: Data you can trust
**Files:** create `pyproject.toml`, `.gitignore`, `src/btc/data.py`, `tests/test_data.py`

**Interfaces, produces:** `load_season(year: int) -> DataFrame` (cached download), `clean_plays(raw: DataFrame) -> DataFrame` (adds int `is_pass`), `load_split(name: str) -> DataFrame` for `"train" | "tune" | "game" | "test"`

- [ ] Set up the package, install it with `pip install -e .`, and run `git init`.
- [ ] Write tests on a tiny hand-made frame: `clean_plays` keeps only `play_type` run/pass; drops null `down`; kneels and spikes are gone; a sack with `pass == 1` has `is_pass == 1`. With the downloader patched to fail midway, no file is left at the final path. `load_split("bogus")` raises `ValueError`.
- [ ] Run `pytest tests/test_data.py`; expect failures.
- [ ] Implement. Source: `https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.csv.gz`. Download to a temporary name, then rename.
- [ ] Run the tests; expect a pass. Commit.

### Task 2: Lesson 1, explore and set the bar
**Files:** create `src/btc/evaluate.py`, `tests/test_evaluate.py`, `notebooks/01_explore.ipynb`

**Interfaces, produces:** `score(y_true, p_pass) -> dict[str, float]` with keys `accuracy`, `log_loss`, `auc`; accuracy threshold is 0.5

- [ ] Test: labels `[1,0,1,0]` with probabilities `[.9,.2,.4,.1]` give accuracy 0.75 and AUC 1.0. Implement and pass.
- [ ] **YOU:** plot pass rate by down, distance and score difference. Write down three patterns.
- [ ] **YOU:** score "always pass" and one rule of your own on 2023. Check: always pass is about 0.613.
- [ ] Commit.

### Task 3: Lesson 2, logistic regression
**Files:** create `src/btc/features.py`, `tests/test_features.py`, `notebooks/02_logistic.ipynb`

**Interfaces, produces:** `SITUATION: list[str]`, `make_xy(df) -> tuple[DataFrame, Series]`

`SITUATION` is `down, ydstogo, yardline_100, score_differential, game_seconds_remaining, half_seconds_remaining, shotgun, no_huddle, posteam_timeouts_remaining`.

- [ ] Test: X columns equal `SITUATION`; none of `yards_gained, epa, air_yards, qb_dropback, pass` appears; no nulls remain. Implement and pass.
- [ ] **YOU:** write gradient descent for logistic regression in NumPy, on scaled features, and plot loss per step. Check: loss falls, and accuracy is within 0.01 of scikit-learn's `LogisticRegression`.
- [ ] **YOU:** add `yards_gained` on purpose, watch the score change, and explain why that is cheating. Remove it.
- [ ] Commit.

### Task 4: Lesson 3, boosted trees and better features
**Files:** modify `src/btc/features.py`, `tests/test_features.py`; create `notebooks/03_trees.ipynb`

**Interfaces, produces:** `add_tendency(df) -> DataFrame` adding `team_pass_rate`: the offense's pass rate over its earlier games that season

- [ ] Test: a team's week 3 value uses weeks 1-2 only; changing week 3 results leaves it unchanged; a first game uses the league rate from earlier weeks, or 0.6 in week 1. Implement and pass.
- [ ] **YOU:** train `HistGradientBoostingClassifier`; plot train and 2023 loss as trees are added; mark where overfitting starts.
- [ ] **YOU:** try depth and learning rate, then add `team_pass_rate`. Record every run in one table. Target: above 0.739 on 2023.
- [ ] Commit.

### Task 5: Lesson 4, a neural network
**Files:** create `src/btc/net.py`, `tests/test_net.py`, `notebooks/04_network.ipynb`

**Interfaces, produces:** `RunPassNet(n_features: int)`, whose `forward(x)` returns one logit per row, shape `(batch,)`

- [ ] Test: a batch of 8 gives shape `(8,)`; training on 32 rows for 300 steps reaches at least 0.95 accuracy, which proves it can learn. **YOU** write the network and pass the test.
- [ ] **YOU:** write the training loop: batches, forward, loss, backward, step, and early stopping on 2023.
- [ ] Compare all models in one table. Trees may win here; explain why if so.
- [ ] Commit.

### Task 6: Lesson 5, the honest test
**Files:** create `notebooks/05_final.ipynb`

- [ ] **YOU:** pick the model using 2023 only. Write the choice down and commit before opening 2025.
- [ ] **YOU:** score it once on 2025. Report the result whatever it is; do not retune.
- [ ] **YOU:** plot predicted against actual pass rate in ten bins, then study the 20 most confident misses. Write down what fools it.
- [ ] Commit.

### Task 7: The game
**Files:** create `src/btc/export.py`, `tests/test_export.py`, `web/index.html`, `web/plays.json`

**Interfaces, produces:** `export_plays(df, p_pass, path, n=500, seed=42) -> None`. Each record has `offense, defense, quarter, clock, down, distance, yardline, score_diff, shotgun, p_pass, actual, description`

- [ ] Test: 500 records with exactly those keys; `p_pass` is between 0 and 1; `actual` is `"run"` or `"pass"`; the same seed gives the same file. Implement on 2024 plays and pass.
- [ ] Build the page: situation, Run and Pass buttons, then the model's guess with its percentage, the real call, the description, and both scores. Hide the answer until a guess is made.
- [ ] Browser check with Playwright: the answer is absent before a guess; a double-click scores once; both scores are right after five plays; the layout works at 390 px wide.
- [ ] Add `README.md` with `python -m http.server -d web` and the final results. Commit.
