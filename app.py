import pm4py
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output

# ── load ───────────────────────────────────────────────────────────────────
raw_full = pm4py.convert_to_dataframe(pm4py.read_xes(r"data\SepsisCases-EventLog.xes"))

# tag each case with its outcome (last release-type activity)
def get_outcome(case_df):
    releases = case_df[case_df["concept:name"].str.startswith("Release")]
    if len(releases) == 0:
        returns = case_df[case_df["concept:name"] == "Return ER"]
        return "Return ER" if len(returns) > 0 else "No discharge"
    last = releases.sort_values("time:timestamp").iloc[-1]["concept:name"]
    if last in ["Release C", "Release D", "Release E"]:
        return "Release C/D/E"
    return last

case_outcomes = (
    raw_full.groupby("case:concept:name")
    .apply(get_outcome)
    .rename("outcome")
)

# build main dataframe
raw = raw_full[["case:concept:name", "concept:name", "org:group", 
                "time:timestamp"]].copy()
raw.columns = ["case_id", "activity", "role", "timestamp"]
raw = raw.join(case_outcomes, on="case_id")
raw = raw[raw["role"] != "?"]
raw = raw.dropna(subset=["activity", "role"])
raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
case_start = raw.groupby("case_id")["timestamp"].min().rename("case_start")
raw = raw.join(case_start, on="case_id")
raw["rel_time"] = (raw["timestamp"] - raw["case_start"]).dt.total_seconds()

OUTCOMES = ["All"] + sorted(raw["outcome"].unique().tolist())

# ── helper: build everything from a filtered dataframe ────────────────────
def build_grid(df, min_events):
    role_counts = df["role"].value_counts()
    activity_counts = df["activity"].value_counts()
    df = df[df["role"].isin(role_counts[role_counts >= min_events].index)]
    df = df[df["activity"].isin(activity_counts[activity_counts >= min_events].index)]

    activity_order = (
        df.groupby("activity")["rel_time"].mean().sort_values().index.tolist()
    )
    role_order = (
        df.groupby("role")["rel_time"].mean().sort_values().index.tolist()
    )

    freq = (
        df.groupby(["activity", "role"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=activity_order, columns=role_order, fill_value=0)
    )

    act_idx  = {a: i for i, a in enumerate(activity_order)}
    role_idx = {r: i for i, r in enumerate(role_order)}

    paths = []
    for _, case_df in df.groupby("case_id"):
        case_df = case_df.sort_values("timestamp")
        coords = [
            (act_idx[row.activity], role_idx[row.role])
            for row in case_df.itertuples()
            if row.activity in act_idx and row.role in role_idx
        ]
        if coords:
            paths.append(coords)

    return activity_order, role_order, freq, paths

def build_figure(min_events, opacity, outcome="All", conformance=None):
    if conformance is None:
        conformance = ["high", "mid", "low"]

    df = raw.copy()
    if outcome != "All":
        valid_cases = df[df["outcome"] == outcome]["case_id"].unique()
        df = df[df["case_id"].isin(valid_cases)]

    activity_order, role_order, freq, paths = build_grid(df, min_events)

    fig = go.Figure()

    # heatmap
    fig.add_trace(go.Heatmap(
        z=freq.values,
        x=role_order,
        y=activity_order,
        colorscale="Blues",
        showscale=True,
        opacity=0.4,
        hovertemplate="Activity: %{y}<br>Role: %{x}<br>Count: %{z}<extra></extra>",
        colorbar=dict(title="Frequency", thickness=12, len=0.4,
                      y=0.2, yanchor="bottom")
    ))

    def diagonal_score(path):
        if len(path) < 2:
            return 1.0
        forward = sum(
            1 for i in range(1, len(path))
            if path[i][0] >= path[i-1][0]
        )
        return forward / (len(path) - 1)

    scores = [diagonal_score(p) for p in paths]

    op = opacity / 100
    high_xs, high_ys = [], []
    mid_xs,  mid_ys  = [], []
    low_xs,  low_ys  = [], []

    for path, score in zip(paths, scores):
        if len(path) < 2:
            continue
        xs = [role_order[c] for _, c in path] + [None]
        ys = [activity_order[r] for r, _ in path] + [None]
        if score >= 0.85:
            high_xs += xs
            high_ys += ys
        elif score >= 0.6:
            mid_xs += xs
            mid_ys += ys
        else:
            low_xs += xs
            low_ys += ys

    n_high = sum(1 for s in scores if s >= 0.85)
    n_mid  = sum(1 for s in scores if 0.6 <= s < 0.85)
    n_low  = sum(1 for s in scores if s < 0.6)

    if "high" in conformance and high_xs:
        fig.add_trace(go.Scatter(
            x=high_xs, y=high_ys, mode="lines",
            line=dict(color=f"rgba(30,100,200,{op})", width=1),
            hoverinfo="skip", showlegend=True,
            name=f"High conformance (≥85%) — {n_high} cases"
        ))
    if "mid" in conformance and mid_xs:
        fig.add_trace(go.Scatter(
            x=mid_xs, y=mid_ys, mode="lines",
            line=dict(color=f"rgba(240,140,0,{op})", width=1),
            hoverinfo="skip", showlegend=True,
            name=f"Mid conformance (60–85%) — {n_mid} cases"
        ))
    if "low" in conformance and low_xs:
        fig.add_trace(go.Scatter(
            x=low_xs, y=low_ys, mode="lines",
            line=dict(color=f"rgba(200,40,40,{op})", width=1),
            hoverinfo="skip", showlegend=True,
            name=f"Low conformance (<60%) — {n_low} cases"
        ))

    fig.update_layout(
        dragmode="pan",
        xaxis=dict(
            title="Role (sorted by mean time)",
            tickangle=-45,
            side="top",
            showgrid=True,
            gridcolor="rgba(0,0,0,0.08)",
            categoryorder="array",
            categoryarray=role_order,
        ),
        yaxis=dict(
            title="Activity (sorted by mean time)",
            autorange="reversed",
            showgrid=True,
            gridcolor="rgba(0,0,0,0.08)",
            categoryorder="array",
            categoryarray=activity_order,
        ),
        legend=dict(
            orientation="v",
            x=1.02, y=1,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.1)",
            borderwidth=1,
            font=dict(size=12)
        ),
        plot_bgcolor="white",
        paper_bgcolor="white",
        margin=dict(l=160, r=260, t=140, b=40),
        height=None,
        autosize=True,
    )

    return fig

# ── app layout ─────────────────────────────────────────────────────────────
app = Dash(__name__)

app.layout = html.Div([

    html.Div([
        html.H3("Controls", style={
            "fontSize": "15px",
            "fontWeight": "500",
            "marginBottom": "1.5rem",
        }),

        html.Label("Min events threshold", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.3rem"
        }),
        dcc.Slider(
            id="min-events-slider",
            min=1, max=500, step=1, value=10,
            marks={1: "1", 100: "100", 200: "200", 500: "500"},
            tooltip={"placement": "bottom", "always_visible": True},
        ),

        html.Div(style={"marginBottom": "2rem"}),

        html.Label("Path opacity", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.3rem"
        }),
        dcc.Slider(
            id="opacity-slider",
            min=1, max=50, step=1, value=8,
            marks={1: "1%", 25: "25%", 50: "50%"},
            tooltip={"placement": "bottom", "always_visible": True},
        ),

        html.Div(style={"marginBottom": "2rem"}),

        html.Label("Filter by outcome", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.5rem"
        }),
        dcc.Dropdown(
            id="outcome-dropdown",
            options=[{"label": o, "value": o} for o in OUTCOMES],
            value="All",
            clearable=False,
            style={"fontSize": "13px"}
        ),

        html.Div(style={"marginBottom": "2rem"}),

        html.Label("Conformance filter", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.5rem"
        }),
        dcc.Checklist(
            id="conformance-filter",
            options=[
                {"label": " High (≥85%)",  "value": "high"},
                {"label": " Mid (60–85%)", "value": "mid"},
                {"label": " Low (<60%)",   "value": "low"},
            ],
            value=["high", "mid", "low"],
            labelStyle={"display": "block", "fontSize": "13px",
                        "marginBottom": "0.3rem", "cursor": "pointer"},
        ),

    ], style={
        "width": "220px",
        "minWidth": "220px",
        "padding": "1.5rem 1rem",
        "borderRight": "1px solid #eee",
        "background": "#fafafa",
        "overflowY": "auto",
    }),

    html.Div([
        html.H2("Activities × Roles Grid — Sepsis Event Log", style={
            "fontSize": "18px",
            "fontWeight": "500",
            "margin": "0 0 0.5rem 0",
        }),
        dcc.Graph(
        id="grid-plot",
        style={"height": "calc(100vh - 60px)"},
        config={
            "scrollZoom": True,
            "displayModeBar": True,
            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
            "displaylogo": False,
        }
    ),
    ], style={
        "flex": "1",
        "padding": "1rem 1.5rem",
        "minWidth": "0",
        "display": "flex",
        "flexDirection": "column",
    }),

], style={
    "display": "flex",
    "flexDirection": "row",
    "height": "100vh",
    "overflow": "hidden",
    "fontFamily": "sans-serif",
})


# ── callback ───────────────────────────────────────────────────────────────
@app.callback(
    Output("grid-plot", "figure"),
    Input("min-events-slider", "value"),
    Input("opacity-slider", "value"),
    Input("outcome-dropdown", "value"),
    Input("conformance-filter", "value"),
)
def update(min_events, opacity, outcome, conformance):
    return build_figure(min_events, opacity, outcome, conformance)


if __name__ == "__main__":
    app.run(debug=True)