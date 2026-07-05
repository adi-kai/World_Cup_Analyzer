import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
from collections import Counter

from model import (
    load_data, build_elo_and_training_data, fit_poisson, expected_goals,
    penalty_win_prob, score_matrix, head_to_head
)

st.set_page_config(page_title="World Cup Match Predictor", page_icon="⚽", layout="wide")

# ---------------------------------------------------------------------------
# Flag emoji lookup (best-effort - covers the teams people actually search for)
# ---------------------------------------------------------------------------
FLAGS = {
    "Brazil": "🇧🇷", "Argentina": "🇦🇷", "France": "🇫🇷", "Germany": "🇩🇪",
    "Spain": "🇪🇸", "England": "🏴", "Portugal": "🇵🇹", "Netherlands": "🇳🇱",
    "Italy": "🇮🇹", "Belgium": "🇧🇪", "Croatia": "🇭🇷", "Uruguay": "🇺🇾",
    "Mexico": "🇲🇽", "United States": "🇺🇸", "Canada": "🇨🇦", "Japan": "🇯🇵",
    "South Korea": "🇰🇷", "Morocco": "🇲🇦", "Senegal": "🇸🇳", "Nigeria": "🇳🇬",
    "Ghana": "🇬🇭", "Cameroon": "🇨🇲", "Egypt": "🇪🇬", "Tunisia": "🇹🇳",
    "Algeria": "🇩🇿", "Saudi Arabia": "🇸🇦", "Iran": "🇮🇷", "Australia": "🇦🇺",
    "Denmark": "🇩🇰", "Sweden": "🇸🇪", "Norway": "🇳🇴", "Poland": "🇵🇱",
    "Switzerland": "🇨🇭", "Austria": "🇦🇹", "Serbia": "🇷🇸", "Wales": "🏴",
    "Scotland": "🏴", "Republic of Ireland": "🇮🇪", "Northern Ireland": "🇬🇧",
    "Colombia": "🇨🇴", "Chile": "🇨🇱", "Peru": "🇵🇪", "Ecuador": "🇪🇨",
    "Paraguay": "🇵🇾", "Venezuela": "🇻🇪", "Costa Rica": "🇨🇷", "Panama": "🇵🇦",
    "Jamaica": "🇯🇲", "Turkey": "🇹🇷", "Russia": "🇷🇺", "Ukraine": "🇺🇦",
    "Czech Republic": "🇨🇿", "Hungary": "🇭🇺", "Greece": "🇬🇷", "Israel": "🇮🇱",
    "Qatar": "🇶🇦", "United Arab Emirates": "🇦🇪", "Iraq": "🇮🇶", "China PR": "🇨🇳",
    "India": "🇮🇳", "New Zealand": "🇳🇿", "South Africa": "🇿🇦", "Finland": "🇫🇮",
    "Iceland": "🇮🇸", "Slovakia": "🇸🇰", "Slovenia": "🇸🇮", "Romania": "🇷🇴",
    "Bulgaria": "🇧🇬", "Bosnia and Herzegovina": "🇧🇦",
}
def flag(team):
    return FLAGS.get(team, "⚽")


# ---------------------------------------------------------------------------
# Theme CSS - stadium-at-night palette, condensed scoreboard type for scores
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@500;700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.scoreboard {
    background: linear-gradient(180deg, #16263D 0%, #0E1B2B 100%);
    border: 1px solid #24384F;
    border-radius: 14px;
    padding: 28px 20px;
    text-align: center;
    margin-bottom: 8px;
}
.scoreboard .teams {
    display: flex; justify-content: space-between; align-items: center;
    font-family: 'Oswald', sans-serif;
}
.scoreboard .team-name {
    font-size: 1.4rem; font-weight: 700; letter-spacing: 0.5px;
    flex: 1;
}
.scoreboard .vs {
    font-size: 1rem; color: #9AA7B8; padding: 0 16px; font-weight: 500;
}
.scoreboard .score {
    font-family: 'Oswald', sans-serif;
    font-size: 3.4rem; font-weight: 700; letter-spacing: 4px;
    color: #FFC72C; margin: 10px 0 0 0;
}
.scoreboard .score-label {
    font-size: 0.75rem; color: #9AA7B8; text-transform: uppercase; letter-spacing: 2px;
}
.prob-bar {
    display: flex; width: 100%; height: 34px; border-radius: 8px; overflow: hidden;
    margin: 6px 0 2px 0; font-family: 'Inter', sans-serif; font-size: 0.82rem; font-weight: 600;
}
.prob-seg { display: flex; align-items: center; justify-content: center; color: #0E1B2B; white-space: nowrap; }
.prob-a { background: #3CB371; }
.prob-draw { background: #9AA7B8; color: #0E1B2B; }
.prob-b { background: #FFC72C; }
.prob-labels { display: flex; justify-content: space-between; font-size: 0.78rem; color: #9AA7B8; margin-bottom: 18px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def get_data():
    return load_data()


@st.cache_resource(show_spinner=False)
def get_model_bundle():
    df = get_data()
    ratings, training_df, history_df = build_elo_and_training_data(df)
    poisson_model = fit_poisson(training_df)
    return ratings, poisson_model, history_df


def run_simulation(lambda_a, lambda_b, elo_a, elo_b, n_sims, seed=None):
    rng = np.random.default_rng(seed)
    goals_a = rng.poisson(lambda_a, n_sims)
    goals_b = rng.poisson(lambda_b, n_sims)
    pairs = list(zip(goals_a.tolist(), goals_b.tolist()))
    top_scorelines = Counter(pairs).most_common(5)

    win_a = np.mean(goals_a > goals_b)
    win_b = np.mean(goals_b > goals_a)
    draw = np.mean(goals_a == goals_b)
    p_pens_a = penalty_win_prob(elo_a, elo_b)

    return {
        "win_a": win_a, "win_b": win_b, "draw": draw,
        "pens_a": p_pens_a, "pens_b": 1 - p_pens_a,
        "advance_a": win_a + draw * p_pens_a,
        "advance_b": win_b + draw * (1 - p_pens_a),
        "mean_a": round(goals_a.mean(), 1), "mean_b": round(goals_b.mean(), 1),
        "median_a": int(np.median(goals_a)), "median_b": int(np.median(goals_b)),
        "top_scorelines": top_scorelines, "n_sims": n_sims,
    }


# ---------------------------------------------------------------------------
# Load everything
# ---------------------------------------------------------------------------
with st.spinner("Crunching 150 years of match history..."):
    df = get_data()
    ratings, poisson_model, history_df = get_model_bundle()

teams = sorted(ratings.keys())

# ---------------------------------------------------------------------------
# Sidebar - all controls live here
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚽ Match Setup")
    team_a = st.selectbox("Team A", teams, index=teams.index("Brazil") if "Brazil" in teams else 0,
                           format_func=lambda t: f"{flag(t)} {t}")
    default_b = "Argentina" if "Argentina" in teams else (teams[1] if len(teams) > 1 else teams[0])
    team_b = st.selectbox("Team B", teams, index=teams.index(default_b),
                           format_func=lambda t: f"{flag(t)} {t}")

    st.divider()
    neutral = st.checkbox("Neutral venue", value=True, help="World Cup default")
    home_team = None
    if not neutral:
        home_team = st.radio("Who's at home?", [team_a, team_b], horizontal=True)
    knockout = st.checkbox("Knockout match (penalties if drawn)", value=True)
    n_sims = st.select_slider("Simulations", [1000, 5000, 10000, 25000], value=10000)

    st.divider()
    st.caption(
        "Elo built from 150+ years of results (1872–present), weighted by "
        "tournament importance and recency, converted to expected goals via "
        "a Poisson model, and simulated thousands of times."
    )

st.title("⚽ World Cup Match Predictor")

if team_a == team_b:
    st.warning("Pick two different teams in the sidebar.")
    st.stop()

elo_a, elo_b = ratings[team_a], ratings[team_b]
home_adv_a = 1 if (home_team == team_a) else 0
home_adv_b = 1 if (home_team == team_b) else 0

lam_a = expected_goals(poisson_model, elo_a - elo_b, home_adv_a)
lam_b = expected_goals(poisson_model, elo_b - elo_a, home_adv_b)
result = run_simulation(lam_a, lam_b, elo_a, elo_b, n_sims)

# ---------------------------------------------------------------------------
# Scoreboard
# ---------------------------------------------------------------------------
st.markdown(f"""
<div class="scoreboard">
    <div class="teams">
        <div class="team-name">{flag(team_a)} {team_a}<br><span style="font-size:0.75rem;color:#9AA7B8;">Elo {elo_a:.0f}</span></div>
        <div class="vs">EXPECTED SCORE</div>
        <div class="team-name">{team_b} {flag(team_b)}<br><span style="font-size:0.75rem;color:#9AA7B8;">Elo {elo_b:.0f}</span></div>
    </div>
    <div class="score">{result['median_a']} &ndash; {result['median_b']}</div>
    <div class="score-label">Most likely final score &middot; avg {result['mean_a']}&ndash;{result['mean_b']}</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Probability bar
# ---------------------------------------------------------------------------
if knockout:
    pa, pb = result["advance_a"], result["advance_b"]
    pd_ = 0.0
    left_label, right_label = f"{team_a} advances", f"{team_b} advances"
else:
    pa, pb, pd_ = result["win_a"], result["win_b"], result["draw"]
    left_label, right_label = f"{team_a} wins", f"{team_b} wins"

def seg(pct, cls, label):
    if pct < 0.06:
        return f'<div class="prob-seg {cls}" style="width:{pct*100:.2f}%;"></div>'
    return f'<div class="prob-seg {cls}" style="width:{pct*100:.2f}%;">{pct*100:.0f}%</div>'

bar_html = '<div class="prob-bar">'
bar_html += seg(pa, "prob-a", left_label)
if pd_ > 0:
    bar_html += seg(pd_, "prob-draw", "Draw")
bar_html += seg(pb, "prob-b", right_label)
bar_html += '</div>'
st.markdown(bar_html, unsafe_allow_html=True)
st.markdown(f'<div class="prob-labels"><span>{left_label} &mdash; {pa*100:.1f}%</span>'
            + (f'<span>Draw &mdash; {pd_*100:.1f}%</span>' if pd_ > 0 else '')
            + f'<span>{right_label} &mdash; {pb*100:.1f}%</span></div>', unsafe_allow_html=True)

st.write("")

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab_pred, tab_matrix, tab_h2h, tab_elo = st.tabs(
    ["📊 Prediction", "🔥 Score Matrix", "🤝 Head-to-Head", "📈 Elo Rankings"]
)

with tab_pred:
    if knockout:
        with st.expander("Regulation time vs. penalty shootout breakdown"):
            b1, b2, b3 = st.columns(3)
            b1.metric(f"{team_a} win (regulation)", f"{result['win_a']*100:.1f}%")
            b2.metric("Draw → goes to pens", f"{result['draw']*100:.1f}%")
            b3.metric(f"{team_b} win (regulation)", f"{result['win_b']*100:.1f}%")
            st.caption(
                f"If level after 90 minutes, {team_a} wins the shootout "
                f"{result['pens_a']*100:.1f}% of the time vs. {team_b}'s {result['pens_b']*100:.1f}% "
                f"— shootouts are modeled as much closer to a coin flip than open play."
            )

    st.subheader("Top exact scorelines")
    scoreline_df = pd.DataFrame(
        [(f"{team_a} {a}-{b} {team_b}", cnt, f"{cnt/result['n_sims']*100:.1f}%")
         for (a, b), cnt in result["top_scorelines"]],
        columns=["Scoreline", "Count", "Probability"]
    )
    st.dataframe(scoreline_df, hide_index=True, width="stretch")

with tab_matrix:
    st.subheader(f"Full scoreline probability grid")
    st.caption("Analytic Poisson probabilities for every scoreline from 0-0 up to 6-6 (no simulation noise).")
    mat = score_matrix(lam_a, lam_b, max_goals=6)
    heat_df = pd.DataFrame(mat, columns=[f"{j}" for j in range(7)], index=[f"{i}" for i in range(7)])
    heat_df = heat_df.reset_index().melt(id_vars="index", var_name="b_goals", value_name="prob")
    heat_df.columns = ["a_goals", "b_goals", "prob"]

    chart = alt.Chart(heat_df).mark_rect().encode(
        x=alt.X("b_goals:O", title=f"{team_b} goals"),
        y=alt.Y("a_goals:O", title=f"{team_a} goals", sort="descending"),
        color=alt.Color("prob:Q", scale=alt.Scale(scheme="greens"), title="Probability", legend=None),
        tooltip=[alt.Tooltip("a_goals", title=f"{team_a} goals"),
                 alt.Tooltip("b_goals", title=f"{team_b} goals"),
                 alt.Tooltip("prob", format=".1%", title="Probability")]
    ).properties(height=420)
    text = alt.Chart(heat_df).mark_text(fontSize=11).encode(
        x="b_goals:O", y=alt.Y("a_goals:O", sort="descending"),
        text=alt.Text("prob:Q", format=".1%"),
        color=alt.condition("datum.prob > 0.06", alt.value("#F2F4F7"), alt.value("#0E1B2B"))
    )
    st.altair_chart(chart + text, width="stretch")

with tab_h2h:
    h2h = head_to_head(df, team_a, team_b)
    st.subheader(f"All-time record: {team_a} vs {team_b}")
    if h2h["total"] == 0:
        st.info("These two teams have no recorded meetings in this dataset.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric(f"{team_a} wins", h2h["wins_a"])
        c2.metric("Draws", h2h["draws"])
        c3.metric(f"{team_b} wins", h2h["wins_b"])
        st.caption(f"{h2h['total']} meetings on record.")

        st.subheader("Most recent meetings")
        recent = h2h["recent"][["date", "home_team", "home_score", "away_score", "away_team", "tournament"]].copy()
        recent.columns = ["Date", "Home", "H", "A", "Away", "Tournament"]
        recent["Date"] = recent["Date"].dt.date
        st.dataframe(recent, hide_index=True, width="stretch")

with tab_elo:
    st.subheader("Elo trend")
    trend = history_df[history_df["team"].isin([team_a, team_b])]
    if len(trend):
        line = alt.Chart(trend).mark_line(point=False).encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("elo:Q", title="Elo rating", scale=alt.Scale(zero=False)),
            color=alt.Color("team:N", title="Team",
                             scale=alt.Scale(range=["#3CB371", "#FFC72C"])),
            tooltip=["team", "date:T", alt.Tooltip("elo:Q", format=".0f")]
        ).properties(height=350)
        st.altair_chart(line, width="stretch")

    st.subheader("Top 25 teams by current Elo")
    top25 = sorted(ratings.items(), key=lambda x: -x[1])[:25]
    st.dataframe(
        pd.DataFrame([(flag(t), t, f"{e:.0f}") for t, e in top25], columns=["", "Team", "Elo"]),
        hide_index=True, width="stretch"
    )

with st.expander("How this model works"):
    st.markdown("""
    1. **Elo ratings** are built chronologically over every international match since 1872,
       weighted by **tournament importance**, **goal difference**, and **recency**.
    2. A **Poisson regression** predicts each team's expected goals from the Elo difference
       and home advantage.
    3. Expected goals become two Poisson distributions, **sampled thousands of times**
       (Monte Carlo simulation) for win/draw/loss odds and the most likely scoreline.
    4. **Knockout matches** resolve draws with a dampened-Elo penalty shootout model,
       since shootouts are much closer to a coin flip than 90 minutes of open play.
    """)
