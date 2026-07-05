"""
World Cup Prediction Model
===========================
Pipeline:
  1. Chronological Elo ratings (1872-present), weighted by:
       - tournament importance (World Cup > continental > qualifiers > friendly)
       - goal difference (blowouts move rating more, dampened so 5-0 != 5x a 1-0)
       - recency (matches long ago count less toward "current" strength)
  2. Poisson regression: fit expected goals as a function of Elo difference
     and home advantage, using every historical match as a training row.
  3. Monte Carlo simulation: sample from each team's Poisson goal distribution
     N times to get win/draw/loss probabilities and the most likely scoreline.
"""
import pandas as pd
import numpy as np
from datetime import datetime

DATA_PATH = "results.csv"

# --- Tournament importance weights (mirrors the well-known World Football Elo
#     Ratings methodology from eloratings.net) ---------------------------------
def tournament_k(tournament: str) -> float:
    t = tournament.lower()
    if "world cup" in t and "qualif" not in t:
        return 60.0
    if any(x in t for x in ["euro", "copa américa", "copa america", "african cup of nations",
                             "asian cup", "gold cup", "africa cup"]) and "qualif" not in t:
        return 50.0
    if "qualif" in t:
        return 40.0
    if "friendly" in t:
        return 20.0
    return 30.0  # everything else (nations league, regional cups, etc.)


def goal_diff_multiplier(goal_diff: int) -> float:
    """Standard eloratings.net dampening so blowouts don't dominate."""
    gd = abs(goal_diff)
    if gd <= 1:
        return 1.0
    elif gd == 2:
        return 1.5
    else:
        return (11 + gd) / 8


def recency_weight(match_date, as_of_date, half_life_years=20):
    """Older matches count less. Asymptotes to 0.5, never disappears entirely."""
    years_ago = (as_of_date - match_date).days / 365.25
    return 0.5 + 0.5 * np.exp(-years_ago / half_life_years)


def build_elo_and_training_data(df: pd.DataFrame, as_of_date=None, base_rating=1500.0, track_history=True):
    """
    Single chronological pass that does three jobs at once:
      - builds final Elo ratings for every team
      - collects the (elo_diff, home_adv, goals) rows needed to fit the
        Poisson model, using each team's Elo *at the time of that match*
      - (optionally) records each team's rating trajectory over time, for
        plotting Elo trend lines in the UI
    """
    if as_of_date is None:
        as_of_date = df["date"].max()

    ratings = {}
    rows = []
    history = [] if track_history else None
    df = df.sort_values("date")

    for row in df.itertuples(index=False):
        home, away = row.home_team, row.away_team
        r_home = ratings.get(home, base_rating)
        r_away = ratings.get(away, base_rating)
        neutral = 1 if str(row.neutral).upper() == "TRUE" else 0

        rows.append({"elo_diff": r_home - r_away, "home_adv": 0 if neutral else 1,
                      "goals": row.home_score})
        rows.append({"elo_diff": r_away - r_home, "home_adv": 0,
                      "goals": row.away_score})

        exp_home = 1 / (1 + 10 ** ((r_away - r_home) / 400))
        exp_away = 1 - exp_home

        gd = row.home_score - row.away_score
        if gd > 0:
            actual_home, actual_away = 1.0, 0.0
        elif gd < 0:
            actual_home, actual_away = 0.0, 1.0
        else:
            actual_home, actual_away = 0.5, 0.5

        k_eff = tournament_k(row.tournament) * goal_diff_multiplier(gd) * recency_weight(row.date, as_of_date)
        new_home = r_home + k_eff * (actual_home - exp_home)
        new_away = r_away + k_eff * (actual_away - exp_away)
        ratings[home] = new_home
        ratings[away] = new_away

        if track_history:
            history.append((home, row.date, new_home))
            history.append((away, row.date, new_away))

    training_df = pd.DataFrame(rows)
    history_df = pd.DataFrame(history, columns=["team", "date", "elo"]) if track_history else None
    return ratings, training_df, history_df


def build_elo(df: pd.DataFrame, as_of_date=None, base_rating=1500.0):
    """Chronological Elo pass over every match in the dataset."""
    ratings, _, _ = build_elo_and_training_data(df, as_of_date, base_rating, track_history=False)
    return ratings


def fit_poisson(training_df):
    """Fit log(expected_goals) = b0 + b1*elo_diff + b2*home_advantage."""
    import statsmodels.api as sm
    X = sm.add_constant(training_df[["elo_diff", "home_adv"]])
    y = training_df["goals"]
    return sm.GLM(y, X, family=sm.families.Poisson()).fit()


def fit_poisson_from_elo(df: pd.DataFrame, ratings_by_date=None):
    """Kept for backward compatibility - prefer build_elo_and_training_data + fit_poisson."""
    _, training_df, _ = build_elo_and_training_data(df, track_history=False)
    return fit_poisson(training_df)


def expected_goals(model, elo_diff, home_adv, coeffs=None):
    b0, b1, b2 = model.params["const"], model.params["elo_diff"], model.params["home_adv"]
    return float(np.exp(b0 + b1 * elo_diff + b2 * home_adv))


def score_matrix(lambda_a, lambda_b, max_goals=6):
    """Analytic joint probability of every scoreline from 0-0 to max_goals-max_goals,
    using the Poisson PMF directly (no sampling noise) -- good for a heatmap."""
    from scipy.stats import poisson
    a_probs = [poisson.pmf(i, lambda_a) for i in range(max_goals + 1)]
    b_probs = [poisson.pmf(j, lambda_b) for j in range(max_goals + 1)]
    matrix = np.outer(a_probs, b_probs)  # rows = team A goals, cols = team B goals
    return matrix


def head_to_head(df: pd.DataFrame, team_a: str, team_b: str, n_recent=5):
    """All-time record and most recent meetings between two teams."""
    mask = ((df["home_team"] == team_a) & (df["away_team"] == team_b)) | \
           ((df["home_team"] == team_b) & (df["away_team"] == team_a))
    matches = df[mask].sort_values("date", ascending=False)

    wins_a = wins_b = draws = 0
    for row in matches.itertuples(index=False):
        if row.home_team == team_a:
            a_score, b_score = row.home_score, row.away_score
        else:
            a_score, b_score = row.away_score, row.home_score
        if a_score > b_score:
            wins_a += 1
        elif b_score > a_score:
            wins_b += 1
        else:
            draws += 1

    return {
        "total": len(matches),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "draws": draws,
        "recent": matches.head(n_recent),
    }


def penalty_win_prob(elo_a, elo_b):
    """
    Penalty shootouts are much closer to a coin flip than open play, but not
    perfectly 50/50 -- better teams still edge it slightly more often than not.
    Uses a heavily dampened Elo curve (scale 1000 vs. the normal 400) so a
    200-point Elo gap becomes ~57% instead of ~76%.
    """
    return 1 / (1 + 10 ** (-(elo_a - elo_b) / 1000))


def simulate_match(lambda_a, lambda_b, elo_a=None, elo_b=None, n_sims=10000, seed=None):
    rng = np.random.default_rng(seed)
    goals_a = rng.poisson(lambda_a, n_sims)
    goals_b = rng.poisson(lambda_b, n_sims)

    wins_a = np.mean(goals_a > goals_b)
    wins_b = np.mean(goals_b > goals_a)
    draws = np.mean(goals_a == goals_b)

    mean_a, mean_b = goals_a.mean(), goals_b.mean()

    # most common exact scoreline (mode)
    pairs = list(zip(goals_a.tolist(), goals_b.tolist()))
    from collections import Counter
    mode_score, mode_count = Counter(pairs).most_common(1)[0]

    result = {
        "win_prob_a": wins_a,
        "win_prob_b": wins_b,
        "draw_prob": draws,
        "mean_score_a": mean_a,
        "mean_score_b": mean_b,
        "mode_score": mode_score,
        "mode_count": mode_count,
        "n_sims": n_sims,
    }

    # knockout-stage penalty shootout resolution for drawn simulations
    if elo_a is not None and elo_b is not None:
        p_pens_a = penalty_win_prob(elo_a, elo_b)
        result["pens_win_prob_a"] = p_pens_a
        result["pens_win_prob_b"] = 1 - p_pens_a
        # advancement odds if this were a knockout match (regulation win, or pens if drawn)
        result["advance_prob_a"] = wins_a + draws * p_pens_a
        result["advance_prob_b"] = wins_b + draws * (1 - p_pens_a)

    return result


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["date"])
    # drop matches with no score recorded and anything not yet played
    df = df.dropna(subset=["home_score", "away_score"])
    df = df[df["date"] <= pd.Timestamp.today()]
    df["home_score"] = df["home_score"].astype(int)
    df["away_score"] = df["away_score"].astype(int)
    return df


if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} matches from {df['date'].min().date()} to {df['date'].max().date()}")

    print("Building Elo ratings + Poisson training data (single pass)...")
    ratings, training_df, history_df = build_elo_and_training_data(df)
    top20 = sorted(ratings.items(), key=lambda x: -x[1])[:20]
    print("\nTop 20 teams by current Elo:")
    for team, r in top20:
        print(f"  {team:25s} {r:.1f}")

    pd.DataFrame(sorted(ratings.items(), key=lambda x: -x[1]),
                 columns=["team", "elo"]).to_csv("elo_final.csv", index=False)
    print("\nSaved elo_final.csv")

    print("\nFitting Poisson goal model...")
    poisson_model = fit_poisson(training_df)
    print(poisson_model.summary())

    import pickle
    with open("poisson_model.pkl", "wb") as f:
        pickle.dump(poisson_model, f)
    print("\nSaved poisson_model.pkl")

    # sanity-check simulation
    a, b = "Brazil", "Argentina"
    elo_a, elo_b = ratings.get(a, 1500), ratings.get(b, 1500)
    lam_a = expected_goals(poisson_model, elo_a - elo_b, 0)
    lam_b = expected_goals(poisson_model, elo_b - elo_a, 0)
    print(f"\n{a} Elo {elo_a:.0f} vs {b} Elo {elo_b:.0f} (neutral venue)")
    print(f"Expected goals: {a} {lam_a:.2f} - {lam_b:.2f} {b}")
    result = simulate_match(lam_a, lam_b, elo_a=elo_a, elo_b=elo_b, n_sims=10000, seed=42)
    print(result)
