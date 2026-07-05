# World Cup Match Predictor

A Elo + Poisson + Monte Carlo model for predicting international football
match outcomes, trained on every international match since 1872.

## Setup

```bash
pip install pandas numpy statsmodels streamlit
```

## Run

```bash
streamlit run app.py
```

This opens a browser tab where you pick two teams and instantly get:
- Current Elo ratings for both teams
- Expected goals for each side
- Win / draw / loss probabilities (from 10,000 simulated matches)
- The most likely exact scoreline

## Files

- `results.csv` — historical match data (source: github.com/martj42/international_results)
- `model.py` — Elo engine, Poisson goal model, Monte Carlo simulator (also runnable standalone: `python3 model.py`)
- `app.py` — Streamlit front end

## How it works

See the "How this model works" expander in the app, or read the docstring
at the top of `model.py`.

## Extending it

- **Full tournament simulation**: wrap `run_simulation` in a bracket loop —
  simulate every group match, compute standings, advance teams, repeat for
  knockouts, run the whole thing 10,000 times to get championship odds.
- **Better calibration**: split into train/test by date and check Brier
  score / log-loss on held-out World Cups (2018, 2022) before trusting it.
- **More features**: squad market value (Transfermarkt, Kalshi, Polymarket, etc.), recent-form streaks,
  key player injuries — add as extra columns to the Poisson regression.
