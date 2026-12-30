# Beat the Coordinator: design

**Why:** learn model training by building a football project whose model clearly works. The learner is strong in Python and new to machine learning.

**What:** a web page shows a real NFL situation. You guess run or pass, the model guesses, the real call is revealed, and a score is kept.

## Goals
- Understand and personally write the key training code for logistic regression, boosted trees and a small PyTorch network.
- Beat 73.9% accuracy on 2023 plays (an untuned boosted-tree probe trained on 2022; always guessing pass gets 61.3%).
- Be able to explain which plays fool the model and why.

## Non-goals
Drawing plays, reading coverages, player tracking data, betting, hosting for the public.

## Failure would be
A good score the learner cannot explain, or one inflated by information not known before the snap.

## Approaches
- **Notebook lessons, then a web page (picked):** one idea at a time, with a playable finish.
- Web app first: playable sooner, but hides the learning behind app work.
- Scripts only: simplest, but harder to explore data and no game.

## Rules
- Data: nflverse play-by-play. "Pass" means a called dropback, so sacks and scrambles count as passes.
- Only information known before the snap may be used.
- Split by season: train on older ones, tune on 2023, and open the newest complete season once, at the end.
- Every model is compared on the same plays, against the same baseline.
- The learner writes the marked training code; explanations, checks and plumbing are supplied.

## Builder's calls
Python, pandas, scikit-learn, PyTorch, Jupyter; a small static page fed by exported plays and predictions, so no server is needed.
