
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import poisson
import streamlit as st

# =====================================================
# Premier League Run-In Simulator (Poisson Monte Carlo)
# - Reads fixtures from out-2.csv
# - Computes lambdas from attacking/defensive strength
# - Simulates fixtures, updates points, produces simulated table
# - Shows a styled table and a Sankey chart linking current->simulated ranks
# =====================================================

st.set_page_config(page_title="Premier League Run-In Simulator", page_icon="⚽", layout="wide")

st.title("⚽ Premier League Run-In Simulator")
st.caption(
    "Poisson-based Monte Carlo simulation of the remaining fixtures from **out-2.csv**. "
    "The model uses team attacking/defensive strengths to generate expected goals and simulates league outcomes."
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
min_lambda = st.sidebar.slider("Minimum lambda (to keep Poisson valid)", 0.01, 0.50, 0.05, 0.01)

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
    st.error("Could not load fixtures. Make sure **out-2.csv** is present or uploaded.")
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

# Ensure types
for c in [
    "Home Attacking Strength","Home Defensive Strength",
    "Away Attacking Strength","Away Defensive Strength",
    "Home Position in the League","Away Position in the League",
    "Home Pts","Away Pts"
]:
    fixtures[c] = pd.to_numeric(fixtures[c], errors="coerce")

# -----------------------------
# Build current table from file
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

    # In case teams appear multiple times, take modal position & modal points
    pos_mode = teams_df.groupby("Team")["Current Position"].agg(lambda s: int(s.mode().iloc[0]))
    pts_mode = teams_df.groupby("Team")["Pts"].agg(lambda s: float(s.mode().iloc[0]))

    current = pd.DataFrame({
        "Team": pos_mode.index,
        "Current Position": pos_mode.values,
        "Pts": pts_mode.values
    })
    return current

current_table = build_current_table(fixtures)

# -----------------------------
# Lambda computation
# -----------------------------
def compute_lambdas(row, home_multiplier: float, away_multiplier: float, min_lam: float):
    # User-specified logic:
    # Home_lambda = (Home Attacking Strength + Home Defensive Strength) * 1.1
    # Away_lambda = (Away Attacking Strength + Away Defensive Strength) * 0.9
    home_lam = (row["Home Attacking Strength"] + row["Home Defensive Strength"]) * home_multiplier
    away_lam = (row["Away Attacking Strength"] + row["Away Defensive Strength"]) * away_multiplier

    # Poisson lambda must be non-negative; clamp to small minimum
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

    # rank_counts[team][rank-1] counts how often team finishes at that rank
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

        # Sort by points desc; tie-break by better current position (lower is better), then name
        sorted_teams = sorted(teams, key=lambda t: (-pts[t], base_pos[t], t))

        for rank, team in enumerate(sorted_teams, start=1):
            rank_counts[team][rank - 1] += 1

    # Simulated position = most frequent (mode) rank
    sim_pos = {t: int(np.argmax(rank_counts[t]) + 1) for t in teams}

    # Also compute expected simulated rank (mean) for a richer output
    exp_rank = {t: float(np.dot(np.arange(1, len(teams) + 1), rank_counts[t] / rank_counts[t].sum())) for t in teams}

    output = current_df[["Team", "Current Position"]].copy()
    output["Simulated Position"] = output["Team"].map(sim_pos).astype(int)
    output["Expected Sim Rank"] = output["Team"].map(exp_rank).astype(float)
    output["Δ"] = output["Current Position"] - output["Simulated Position"]

    output = output.sort_values("Current Position").reset_index(drop=True)
    return output, rank_counts

# Run
output_table, rank_counts = run_simulation(
    fixtures, current_table, n_sims, int(seed), float(home_adv), float(away_adv), float(min_lambda)
)

# -----------------------------
# Layout
# -----------------------------
col_left, col_right = st.columns([1.15, 0.85], gap="large")

# -----------------------------
# Pretty table styling
# -----------------------------

def delta_badge(delta: int) -> str:
    if delta > 0:
        return f"⬆️ +{delta}"  # moved up
    if delta < 0:
        return f"⬇️ {delta}"  # moved down
    return "—"

styled = output_table.copy()
styled["Movement"] = styled["Δ"].apply(delta_badge)

# Format expected rank to 1 decimal
styled["Expected Sim Rank"] = styled["Expected Sim Rank"].map(lambda x: f"{x:.1f}")

# Reorder / rename for display
styled = styled[["Current Position", "Team", "Simulated Position", "Expected Sim Rank", "Movement"]]
styled.columns = ["Current", "Club", "Simulated", "Exp. Sim Rank", "Movement"]

# Pandas Styler for a clean, "table" look

def style_table(df: pd.DataFrame):
    def movement_color(val):
        if isinstance(val, str) and val.startswith("⬆️"):
            return "color: #0b6e4f; font-weight: 700;"  # green
        if isinstance(val, str) and val.startswith("⬇️"):
            return "color: #b00020; font-weight: 700;"  # red
        return "color: #666;"

    def highlight_positions(s):
        # subtle background for top 4 + relegation zone
        out = []
        for i, v in enumerate(s):
            # s is a series; we only use index to map row
            out.append("")
        return out

    sty = (
        df.style
        .set_properties(**{"font-size": "14px"})
        .set_table_styles([
            {"selector": "th", "props": [("background-color", "#111827"), ("color", "white"), ("font-weight", "700")]},
            {"selector": "td", "props": [("padding", "8px 10px")]},
            {"selector": "tr:nth-child(even) td", "props": [("background-color", "#f8fafc")]},
            {"selector": "tr:hover td", "props": [("background-color", "#eef2ff")]},
        ])
        .applymap(movement_color, subset=["Movement"])
    )

    # Color bands for positions
    def row_band(row):
        cur = int(row["Current"])
        # Top 4 (UCL-ish)
        if 1 <= cur <= 4:
            return ["border-left: 4px solid #2563eb;" for _ in row]
        # 5-7 (Europe-ish)
        if 5 <= cur <= 7:
            return ["border-left: 4px solid #16a34a;" for _ in row]
        # 18-20 (relegation-ish)
        if 18 <= cur <= 20:
            return ["border-left: 4px solid #dc2626;" for _ in row]
        return ["border-left: 4px solid transparent;" for _ in row]

    sty = sty.apply(row_band, axis=1)

    # Align numbers
    sty = sty.set_properties(subset=["Current", "Simulated"], **{"text-align": "center", "font-weight": "600"})
    sty = sty.set_properties(subset=["Exp. Sim Rank"], **{"text-align": "center"})
    return sty

with col_left:
    st.subheader("📊 Current vs Simulated League Positions")
    st.write(
        "The table shows each club's **current position** (from the input file) and the **most likely simulated position** "
        "(mode across simulations), plus an **expected simulated rank** (mean)."
    )

    st.dataframe(
        style_table(styled),
        use_container_width=True,
        hide_index=True,
        height=740
    )

    st.download_button(
        "⬇️ Download output_table (CSV)",
        data=output_table[["Team","Current Position","Simulated Position"]].to_csv(index=False).encode("utf-8"),
        file_name="output_table.csv",
        mime="text/csv"
    )

# -----------------------------
# Sankey graph: current -> simulated positions
# -----------------------------


def make_sankey(df: pd.DataFrame):
    # Nodes = ALL teams (left = current order, right = simulated order)
    teams = df["Team"].tolist()

    # Sort teams for left and right sides
    left_sorted = df.sort_values("Current Position")["Team"].tolist()
    right_sorted = df.sort_values("Simulated Position")["Team"].tolist()

    # Labels = team names (no “Current” or “Sim”)
    labels = left_sorted + right_sorted

    # Create mapping to indices
    left_index = {team: i for i, team in enumerate(left_sorted)}
    right_index = {team: i for i, team in enumerate(right_sorted)}

    source = []
    target = []
    value = []
    link_color = []

    for _, row in df.iterrows():
        team = row["Team"]

        source.append(left_index[team])
        target.append(len(left_sorted) + right_index[team])
        value.append(1)

        # Color movement
        if row["Simulated Position"] < row["Current Position"]:
            link_color.append("rgba(22,163,74,0.6)")   # green → moved up
        elif row["Simulated Position"] > row["Current Position"]:
            link_color.append("rgba(220,38,38,0.6)")   # red → moved down
        else:
            link_color.append("rgba(148,163,184,0.4)") # grey

    # Position nodes (vertical alignment)
    n = len(teams)
    x = [0.05] * n + [0.95] * n
    y_positions = np.linspace(0.02, 0.98, n)
    y = list(y_positions) + list(y_positions)

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="fixed",
                
                node=dict(
                    pad=12,
                    thickness=18,
                    line=dict(color="rgba(0,0,0,0.2)", width=0.5),

                    label=labels,

                    x=x,
                    y=y,

                    # ✅ SOLID COLORS (no transparency)
                    color=["#c7d2fe"] * n + ["#e9d5ff"] * n,
                ),

                link=dict(
                    source=source,
                    target=target,
                    value=value,
                    color=link_color
                ),
            )
        ]
    )

    # ✅ CRITICAL: remove white "shadow/glow" effect by forcing font color
    
    fig.update_layout(
        title="Sankey: Team Movement (Current → Simulated)",
        font=dict(size=14, color="black"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        height=750
    )


    return fig


with col_right:
    st.subheader("🔗 Position Flow (Sankey)")
    st.write("Each ribbon represents a club flowing from its **current rank** to its **simulated rank**.")
    sankey_fig = make_sankey(output_table)
    st.plotly_chart(sankey_fig, use_container_width=True)

    st.markdown("---")
    st.subheader("🧾 Simulation Summary")
    moved_up = int((output_table["Δ"] > 0).sum())
    moved_down = int((output_table["Δ"] < 0).sum())
    unchanged = int((output_table["Δ"] == 0).sum())

    c1, c2, c3 = st.columns(3)
    c1.metric("Moved up", moved_up)
    c2.metric("Moved down", moved_down)
    c3.metric("Unchanged", unchanged)

    st.caption(
        "Tie-breaks: Points (desc), then better current position, then alphabetical. "
        "Lambdas are clamped to the chosen minimum to keep Poisson rates valid when strengths produce negative values."
    )

