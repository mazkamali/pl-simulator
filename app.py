
import base64
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import poisson
import streamlit as st

# =====================================================
# Premier League Run-In Simulator (Poisson Monte Carlo)
# Uses out-2.csv as fixture input.
#
# LOCAL CRESTS (Option A):
# This version supports crest PNG filenames like the ones you showed:
#   england_arsenal_64x64.football-logos.cc.png
#   england_arsenal_64x64.football-logos.cc (1).png
# Files should live in ./assets/
#
# UI:
#  - Premier-League-style table (crests/icons, color bands, pills)
#  - Probability-flow Sankey (team -> finishing position with probabilities)
#  - CSS override to remove Plotly Sankey label text-shadow and force solid black labels
# =====================================================

st.set_page_config(page_title="Premier League Run-In Simulator", page_icon="⚽", layout="wide")

# --- Global CSS ---
st.markdown(
    """
<style>
.pl-card { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 14px; overflow: hidden; }
.pl-header { padding: 14px 16px; border-bottom: 1px solid #e5e7eb; display:flex; align-items:center; justify-content:space-between; }
.pl-title { font-size: 18px; font-weight: 800; color: #111827; }
.pl-sub { font-size: 13px; color: #6b7280; margin-top: 2px; }

.pl-table { width: 100%; }
.pl-row { display: grid; grid-template-columns: 6px 42px 1.9fr 90px 110px 110px 160px; align-items: center; column-gap: 10px;
          padding: 10px 14px; border-bottom: 1px solid #f1f5f9; }
.pl-row:nth-child(even) { background: #f8fafc; }
.pl-row:hover { background: #eef2ff; }

.pl-band { height: 100%; border-radius: 6px; }
.band-ucl { background: #2563eb; }
.band-eur { background: #16a34a; }
.band-rel { background: #dc2626; }
.band-none { background: transparent; }

.pl-pos { font-weight: 800; color: #111827; text-align:center; }
.pl-club { display:flex; align-items:center; gap:10px; min-width: 0; }

/* crest image */
.pl-crest-wrap { width: 30px; height: 30px; border-radius: 8px; overflow: hidden; display:flex; align-items:center; justify-content:center;
                 background: #ffffff; border: 1px solid rgba(0,0,0,0.08); }
.pl-crest { width: 30px; height: 30px; object-fit: contain; display:block; }

/* fallback badge */
.pl-badge { width: 30px; height: 30px; border-radius: 8px; display:flex; align-items:center; justify-content:center;
           font-weight: 900; font-size: 12px; color: #111827; background: #e5e7eb; border: 1px solid rgba(0,0,0,0.08); }

.pl-name { font-weight: 800; color:#111827; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

.pl-metric { text-align:center; font-weight: 800; color:#111827; }
.pl-muted { color:#6b7280; font-weight:700; }

.pl-pill { display:inline-flex; align-items:center; justify-content:center; padding: 6px 10px; border-radius: 999px; font-weight: 900; font-size: 12px; }
.pill-up { background: rgba(22,163,74,0.15); color: #166534; }
.pill-down { background: rgba(220,38,38,0.15); color: #991b1b; }
.pill-flat { background: rgba(100,116,139,0.14); color: #334155; }

.outcomes { display:flex; gap:6px; justify-content:flex-start; flex-wrap:wrap; align-items:center; }
.outcome { padding: 4px 8px; border-radius: 999px; font-size: 12px; font-weight: 800; border: 1px solid rgba(0,0,0,0.08); background: #ffffff; color:#111827; }

/* Plotly Sankey label clarity */
.sankey text { text-shadow: none !important; fill: #000 !important; }
.sankey .node-label-text-path { text-shadow: none !important; fill: #000 !important; }
</style>
""",
    unsafe_allow_html=True
)

st.title("⚽ Premier League Run-In Simulator")
st.caption(
    "Poisson-based Monte Carlo simulation of the remaining fixtures from **out-2.csv**. "
    "Goal rates are computed from attacking/defensive strengths and simulated via Poisson sampling."
)

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.header("🧪 Simulation Controls")

n_sims = st.sidebar.slider("Number of simulations", min_value=1000, max_value=100000, value=10000, step=1000)
seed = st.sidebar.number_input("Random seed", min_value=0, max_value=10_000_000, value=42, step=1)

st.sidebar.subheader("⚙️ Lambda settings")
home_adv = st.sidebar.slider("Home multiplier", 0.8, 1.4, 1.1, 0.05)
away_adv = st.sidebar.slider("Away multiplier", 0.6, 1.2, 0.9, 0.05)
min_lambda = st.sidebar.slider("Minimum lambda (keeps Poisson valid)", 0.01, 0.50, 0.05, 0.01)

st.sidebar.subheader("🔗 Sankey settings")
min_link_prob = st.sidebar.slider("Min probability to show a flow (%)", 0.0, 10.0, 2.0, 0.5)
topk_links = st.sidebar.slider("Max finishing positions per team (top-K)", 1, 10, 5, 1)

st.sidebar.subheader("📄 Input")
upload = st.sidebar.file_uploader("Upload out-2.csv", type=["csv"])

# -----------------------------
# Load input
# -----------------------------
@st.cache_data(show_spinner=False)
def load_fixtures(uploaded_file=None, local_path="out-2.csv"):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv(local_path)

try:
    fixtures = load_fixtures(upload)
except Exception as e:
    st.error("Could not load fixtures. Make sure **out-2.csv** is present in the repo root or upload it in the sidebar.")
    st.exception(e)
    st.stop()

required_cols = [
    "Home Team","Away Team","Date",
    "Home Attacking Strength","Home Defensive Strength",
    "Away Attacking Strength","Away Defensive Strength",
    "Home Position in the League","Away Position in the League",
    "Home Pts","Away Pts"
]
missing = [c for c in required_cols if c not in fixtures.columns]
if missing:
    st.error(f"Input file is missing required columns: {missing}")
    st.stop()

for c in [
    "Home Attacking Strength","Home Defensive Strength",
    "Away Attacking Strength","Away Defensive Strength",
    "Home Position in the League","Away Position in the League",
    "Home Pts","Away Pts"
]:
    fixtures[c] = pd.to_numeric(fixtures[c], errors="coerce")

# -----------------------------
# Build current table
# -----------------------------
def build_current_table(fixtures_df: pd.DataFrame) -> pd.DataFrame:
    team_rows = []
    for _, r in fixtures_df.iterrows():
        team_rows.append({
            "Team": r["Home Team"],
            "Current Position": int(r["Home Position in the League"]),
            "Pts": float(r["Home Pts"])
        })
        team_rows.append({
            "Team": r["Away Team"],
            "Current Position": int(r["Away Position in the League"]),
            "Pts": float(r["Away Pts"])
        })

    teams_df = pd.DataFrame(team_rows)
    pos_mode = teams_df.groupby("Team")["Current Position"].agg(lambda s: int(s.mode().iloc[0]))
    pts_mode = teams_df.groupby("Team")["Pts"].agg(lambda s: float(s.mode().iloc[0]))

    return pd.DataFrame({
        "Team": pos_mode.index,
        "Current Position": pos_mode.values,
        "Pts": pts_mode.values
    })

current_table = build_current_table(fixtures)

# -----------------------------
# Crest resolver for your football-logos.cc filenames
# -----------------------------

def slugify(name: str) -> str:
    """Convert a team name into a basic slug for matching file names."""
    s = name.lower().strip()
    s = s.replace("&", "and")
    s = re.sub(r"[^a-z0-9]+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s

# Your crest set uses specific naming for a few clubs (per your screenshot)
TEAM_CREST_ALIASES = {
    # file shown: england_tottenham_64x64.football-logos.cc.png
    "Tottenham Hotspur": "tottenham",

    # file shown: england_manchester-united_64x64.football-logos.cc.png
    "Manchester Utd": "manchester-united",
    "Manchester United": "manchester-united",

    # in case your data ever has the long forms
    "Wolverhampton Wanderers": "wolves",
    "Brighton & Hove Albion": "brighton",
}

@st.cache_data(show_spinner=False)
def crest_data_uri(team: str) -> str | None:
    """Return base64 data URI for the crest image for `team` if found in ./assets.

    Supports these filename patterns:
      england_<slug>_64x64.football-logos.cc.png
      england_<slug>_64x64.football-logos.cc (1).png

    The function uses globbing so you don't need to match the optional (1) suffix exactly.
    """
    assets = Path(__file__).parent / "assets"
    if not assets.exists():
        return None

    slug = TEAM_CREST_ALIASES.get(team, slugify(team))

    patterns = [
        f"england_{slug}_64x64.football-logos.cc*.png",
        f"england_{slug}_*.football-logos.cc*.png",  # fallback if size differs
        f"*{slug}*football-logos.cc*.png",           # last-resort
    ]

    chosen = None
    for pat in patterns:
        matches = sorted(assets.glob(pat))
        if matches:
            chosen = matches[0]
            break

    if chosen is None:
        return None

    b = chosen.read_bytes()
    enc = base64.b64encode(b).decode("utf-8")
    return f"data:image/png;base64,{enc}"

# -----------------------------
# Fallback badge helpers
# -----------------------------

def team_abbrev(name: str) -> str:
    parts = [p for p in name.replace("&", "").replace(".", "").split() if p.lower() not in {"fc", "united"}]
    if len(parts) == 0:
        return name[:3].upper()
    if len(parts) == 1:
        return parts[0][:3].upper()
    return (parts[0][0] + parts[1][0] + (parts[2][0] if len(parts) > 2 else "")).upper()[:3]

TEAM_COLORS = {
    "Arsenal": "#EF0107",
    "Manchester City": "#6CABDD",
    "Manchester Utd": "#DA291C",
    "Liverpool": "#C8102E",
    "Chelsea": "#034694",
    "Tottenham Hotspur": "#132257",
    "Newcastle United": "#241F20",
    "Aston Villa": "#670E36",
    "Brighton": "#0057B8",
    "Brentford": "#E30613",
    "Crystal Palace": "#1B458F",
    "Everton": "#003399",
    "Fulham": "#000000",
    "Leeds United": "#FFCD00",
    "Bournemouth": "#DA291C",
    "Nottingham Forest": "#DD0000",
    "Sunderland": "#EB172B",
    "West Ham United": "#7A263A",
    "Wolves": "#FDB913",
    "Burnley": "#6C1D45",
}

# -----------------------------
# Lambda computation
# -----------------------------
def compute_lambdas(row, home_multiplier: float, away_multiplier: float, min_lam: float):
    home_lam = (row["Home Attacking Strength"] + row["Home Defensive Strength"]) * home_multiplier
    away_lam = (row["Away Attacking Strength"] + row["Away Defensive Strength"]) * away_multiplier
    home_lam = max(float(home_lam), float(min_lam))
    away_lam = max(float(away_lam), float(min_lam))
    return home_lam, away_lam

# -----------------------------
# Simulation
# -----------------------------
@st.cache_data(show_spinner=True)
def run_simulation(fixtures_df: pd.DataFrame, current_df: pd.DataFrame, n: int, seed_: int,
                   home_multiplier: float, away_multiplier: float, min_lam: float):

    rng = np.random.default_rng(seed_)

    teams = current_df["Team"].tolist()
    base_pts = current_df.set_index("Team")["Pts"].to_dict()
    base_pos = current_df.set_index("Team")["Current Position"].to_dict()

    rank_counts = {t: np.zeros(len(teams), dtype=int) for t in teams}

    for _ in range(n):
        pts = base_pts.copy()

        for _, row in fixtures_df.iterrows():
            home = row["Home Team"]
            away = row["Away Team"]

            home_lam, away_lam = compute_lambdas(row, home_multiplier, away_multiplier, min_lam)
            home_goals = poisson.rvs(home_lam, random_state=rng)
            away_goals = poisson.rvs(away_lam, random_state=rng)

            if home_goals > away_goals:
                pts[home] += 3
            elif away_goals > home_goals:
                pts[away] += 3
            else:
                pts[home] += 1
                pts[away] += 1

        sorted_teams = sorted(teams, key=lambda t: (-pts[t], base_pos[t], t))
        for rank, team in enumerate(sorted_teams, start=1):
            rank_counts[team][rank - 1] += 1

    sim_pos = {t: int(np.argmax(rank_counts[t]) + 1) for t in teams}
    exp_rank = {t: float(np.dot(np.arange(1, len(teams) + 1), rank_counts[t] / rank_counts[t].sum())) for t in teams}

    output = current_df[["Team", "Current Position", "Pts"]].copy()
    output["Simulated Position"] = output["Team"].map(sim_pos).astype(int)
    output["Expected Sim Rank"] = output["Team"].map(exp_rank).astype(float)
    output["Δ"] = output["Current Position"] - output["Simulated Position"]
    return output.sort_values("Current Position").reset_index(drop=True), rank_counts

output_table, rank_counts = run_simulation(
    fixtures, current_table, n_sims, int(seed), float(home_adv), float(away_adv), float(min_lambda)
)

teams = output_table["Team"].tolist()
N = len(teams)

# -----------------------------
# Table render helpers
# -----------------------------

def band_class(pos: int) -> str:
    if 1 <= pos <= 4:
        return "band-ucl"
    if 5 <= pos <= 7:
        return "band-eur"
    if 18 <= pos <= 20:
        return "band-rel"
    return "band-none"


def movement_pill(delta: int):
    if delta > 0:
        return (f"⬆️ +{delta}", "pill-up")
    if delta < 0:
        return (f"⬇️ {delta}", "pill-down")
    return ("—", "pill-flat")


def top_outcomes(team: str, k: int = 5):
    probs = np.array([rank_counts[team][i] / n_sims for i in range(N)])
    idx = np.argsort(-probs)[:k]
    return [(i+1, probs[i]) for i in idx if probs[i] > 0]


def render_pl_table(df: pd.DataFrame, topk: int = 5) -> str:
    rows_html = []
    for _, r in df.iterrows():
        pos = int(r["Current Position"])
        team = r["Team"]
        pts = int(round(r["Pts"]))
        sim = int(r["Simulated Position"])
        exp = float(r["Expected Sim Rank"])
        delta = int(r["Δ"])

        pill_text, pill_cls = movement_pill(delta)
        bcls = band_class(pos)

        crest_uri = crest_data_uri(team)
        if crest_uri:
            icon_html = f"<div class='pl-crest-wrap'><img class='pl-crest' src='{crest_uri}' alt='{team} crest'></div>"
        else:
            abbr = team_abbrev(team)
            bg = TEAM_COLORS.get(team, "#e5e7eb")
            txt = "#111827" if bg.lower() in {"#ffcd00", "#fdb913"} else "#ffffff" if bg != "#e5e7eb" else "#111827"
            icon_html = f"<div class='pl-badge' style='background:{bg}; color:{txt};'>{abbr}</div>"

        outs = top_outcomes(team, k=topk)
        outs_html = "".join([f"<span class='outcome'>#{rk} · {p*100:.0f}%</span>" for rk, p in outs])

        rows_html.append(
            f"""
<div class='pl-row'>
  <div class='pl-band {bcls}'></div>
  <div class='pl-pos'>{pos}</div>
  <div class='pl-club'>
    {icon_html}
    <div class='pl-name'>{team}</div>
  </div>
  <div class='pl-metric'>{pts}</div>
  <div class='pl-metric'>{sim}</div>
  <div class='pl-metric pl-muted'>{exp:.1f}</div>
  <div class='outcomes'><span class='pl-pill {pill_cls}'>{pill_text}</span>{outs_html}</div>
</div>
            """
        )

    header = """
<div class='pl-row' style='background:#111827; color:white; border-bottom: none; font-weight:900;'>
  <div></div>
  <div class='pl-pos' style='color:white;'>#</div>
  <div style='font-weight:900;'>Club</div>
  <div class='pl-metric' style='color:white;'>Pts</div>
  <div class='pl-metric' style='color:white;'>Sim</div>
  <div class='pl-metric' style='color:white;'>Exp</div>
  <div style='font-weight:900;'>Movement & Top outcomes</div>
</div>
"""

    body = "\n".join(rows_html)
    return (
        "<div class='pl-card'>"
        "<div class='pl-header'>"
        "<div><div class='pl-title'>Current vs Simulated League Positions</div>"
        "<div class='pl-sub'>Crests from ./assets (football-logos.cc naming) · Pts from input · Sim = mode · Exp = mean</div>"
        "</div></div>"
        f"<div class='pl-table'>{header}{body}</div>"
        "</div>"
    )

# -----------------------------
# Probability Sankey: Team -> finishing position
# -----------------------------

def make_probability_sankey(df: pd.DataFrame, threshold_pct: float = 2.0, topk: int = 5):
    left = df.sort_values("Current Position")["Team"].tolist()
    right = [f"#{i}" for i in range(1, N+1)]
    labels = left + right

    left_idx = {t: i for i, t in enumerate(left)}
    right_idx = {r: len(left) + (int(r[1:]) - 1) for r in right}

    source, target, value, link_color, hover = [], [], [], [], []

    for t in left:
        cur_pos = int(df.loc[df["Team"] == t, "Current Position"].iloc[0])
        probs = np.array([rank_counts[t][i] / n_sims for i in range(N)])

        idx = np.argsort(-probs)[:topk]
        for i in idx:
            pct = probs[i] * 100
            if pct < threshold_pct:
                continue
            rk = i + 1
            source.append(left_idx[t])
            target.append(right_idx[f"#{rk}"])
            value.append(pct)

            if rk < cur_pos:
                link_color.append("rgba(22,163,74,0.55)")
            elif rk > cur_pos:
                link_color.append("rgba(220,38,38,0.55)")
            else:
                link_color.append("rgba(100,116,139,0.45)")

            hover.append(f"{t} → #{rk}: {pct:.1f}%")

    x = [0.02] * len(left) + [0.98] * len(right)
    y_left = np.linspace(0.02, 0.98, len(left))
    y_right = np.linspace(0.02, 0.98, len(right))
    y = list(y_left) + list(y_right)

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="fixed",
                node=dict(
                    pad=10,
                    thickness=16,
                    line=dict(color="rgba(0,0,0,0.15)", width=0.5),
                    label=labels,
                    x=x,
                    y=y,
                    color=["#e5e7eb"] * len(left) + ["#f3f4f6"] * len(right),
                ),
                link=dict(
                    source=source,
                    target=target,
                    value=value,
                    color=link_color,
                    customdata=hover,
                    hovertemplate="%{customdata}<extra></extra>",
                ),
            )
        ]
    )

    fig.update_layout(
        title=f"Sankey: Team → Finishing Position (top-{topk}, ≥ {threshold_pct:.1f}% shown)",
        font=dict(size=12, color="black"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=820,
        margin=dict(l=10, r=10, t=60, b=10),
    )
    return fig

# -----------------------------
# Layout
# -----------------------------
col_left, col_right = st.columns([1.28, 0.72], gap="large")

with col_left:
    assets_dir = Path(__file__).parent / "assets"
    if not assets_dir.exists():
        st.info("Create an **assets/** folder in your repo and drop crest PNGs there.")

    missing_crests = [t for t in teams if crest_data_uri(t) is None]
    if missing_crests:
        with st.expander("🖼️ Crest files not found (click to expand)"):
            st.write("Your app expects crest files like these (examples):")
            st.code("assets/england_arsenal_64x64.football-logos.cc.png\nassets/england_arsenal_64x64.football-logos.cc (1).png")
            st.write("Missing for these teams (based on your out-2.csv team names):")
            example_lines = [
                f"assets/england_{TEAM_CREST_ALIASES.get(t, slugify(t))}_64x64.football-logos.cc.png" for t in missing_crests
            ]
            st.code("\n".join(example_lines))

    st.markdown(render_pl_table(output_table, topk=5), unsafe_allow_html=True)

    st.download_button(
        "⬇️ Download output_table (CSV)",
        data=output_table[["Team","Current Position","Simulated Position"]].to_csv(index=False).encode("utf-8"),
        file_name="output_table.csv",
        mime="text/csv"
    )

with col_right:
    st.subheader("🔗 Probability Flow Sankey")
    st.write(
        "Each club connects to its **most likely finishing positions**, with ribbon thickness equal to probability (from Monte Carlo simulation)."
    )

    st.plotly_chart(
        make_probability_sankey(output_table, threshold_pct=float(min_link_prob), topk=int(topk_links)),
        use_container_width=True
    )

    st.markdown("---")
    st.subheader("📌 Quick Probabilities")
    rows = []
    for _, r in output_table.iterrows():
        t = r["Team"]
        cur = int(r["Current Position"])
        probs = np.array([rank_counts[t][i] / n_sims for i in range(N)])
        p_up = probs[:cur-1].sum() * 100
        p_same = probs[cur-1] * 100
        p_down = probs[cur:].sum() * 100
        rows.append([t, cur, p_up, p_same, p_down])

    summary = pd.DataFrame(rows, columns=["Team","Current","P(Move Up)%","P(Same)%","P(Move Down)%"]).sort_values("Current")
    st.dataframe(
        summary.style.format({"P(Move Up)%":"{:.1f}","P(Same)%":"{:.1f}","P(Move Down)%":"{:.1f}"}),
        use_container_width=True,
        height=420
    )
