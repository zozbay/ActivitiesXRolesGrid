import pm4py
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output, State, callback_context
from collections import Counter



# ── dataset registry ───────────────────────────────────────────────────────
# each dataset declares its file, role column, and how to derive an outcome
def derive_outcome(case_df):
    """Generic outcome = the last activity of the case."""
    last = case_df.sort_values("time:timestamp").iloc[-1]["concept:name"]
    return last


def derive_outcome_bpic2012(case_df):
    acts = set(case_df["concept:name"])
    if "A_APPROVED" in acts:
        return "Approved"
    elif "A_DECLINED" in acts:
        return "Declined"
    elif "A_CANCELLED" in acts:
        return "Cancelled"
    elif "O_CANCELLED" in acts:
        return "Offer Cancelled"
    else:
        return "In Progress"
    


DATASETS = {
    "Sepsis": {
        "path": r"data\SepsisCases-EventLog.xes",
        "role_col": "org:group",
        "exclude_roles": ["?"],
        "title": "Sepsis Event Log",
        "terminal_outcomes": ["Release A", "Release B", "Release C", 
                          "Release D", "Return ER"],
    },
    "Domestic Declarations": {
        "path": r"data\DomesticDeclarations.xes",
        "role_col": "org:role",
        "exclude_roles": [],
        "title": "BPI 2020 Domestic Declarations",
        "terminal_outcomes": [
            "Payment Handled",
            "Declaration REJECTED by EMPLOYEE",
            "Declaration SAVED by EMPLOYEE",
            "Declaration REJECTED by MISSING",
            "Declaration REJECTED by ADMINISTRATION",
            "Declaration REJECTED by SUPERVISOR",
        ],
    },
    "BPIC 2012": {
        "path": r"data\BPI_Challenge_2012.xes",
        "role_col": "org:resource",
        "exclude_roles": ["112"],
        "title": "BPIC 2012 Loan Application",
        "terminal_outcomes": ["Approved", "Declined", "Cancelled", "Offer Cancelled"],
        "outcome_fn": derive_outcome_bpic2012,
        "lifecycle_filter": "COMPLETE",
        "rename_activities": {
            "W_Completeren aanvraag":           "W_Complete application",
            "W_Nabellen offertes":              "W_Call incomplete offers",
            "W_Nabellen incomplete dossiers":   "W_Call incomplete files",
            "W_Valideren aanvraag":             "W_Validate application",
            "W_Afhandelen leads":               "W_Handle leads",
            "W_Beoordelen fraude":              "W_Assess fraud",
            "W_Wijzigen contractgegevens":      "W_Modify contract data",
        },
    },
}



def load_dataset(key):
    cfg = DATASETS[key]
    full = pm4py.convert_to_dataframe(pm4py.read_xes(cfg["path"]))

    # optional lifecycle filter
    if cfg.get("lifecycle_filter") and "lifecycle:transition" in full.columns:
        full = full[full["lifecycle:transition"] == cfg["lifecycle_filter"]]

    # optional activity renaming
    if cfg.get("rename_activities"):
        full["concept:name"] = full["concept:name"].replace(cfg["rename_activities"])


    role_col = cfg["role_col"]

    # outcome per case = last activity
    outcome_fn = cfg.get("outcome_fn", derive_outcome)
    outcomes = (
        full.groupby("case:concept:name")
        .apply(outcome_fn)
        .rename("outcome")
    )

    df = full[["case:concept:name", "concept:name", role_col, "time:timestamp"]].copy()
    df.columns = ["case_id", "activity", "role", "timestamp"]
    df = df.join(outcomes, on="case_id")

    df = df[~df["role"].isin(cfg["exclude_roles"])]
    df = df.dropna(subset=["activity", "role"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    case_start = df.groupby("case_id")["timestamp"].min().rename("case_start")
    df = df.join(case_start, on="case_id")
    df["rel_time"] = (df["timestamp"] - df["case_start"]).dt.total_seconds()

    terminal = cfg.get("terminal_outcomes")
    if terminal is not None:
        df["outcome"] = df["outcome"].where(df["outcome"].isin(terminal), other="Other")
        has_other = (df["outcome"] == "Other").any()
        outcomes_list = sorted(terminal) + (["Other"] if has_other else [])
    else:
        # auto-detect: last activity in >= 5 cases
        last_acts = (
            full.groupby("case:concept:name")
            .apply(lambda d: d.sort_values("time:timestamp").iloc[-1]["concept:name"])
            .value_counts()
        )
        valid = last_acts[last_acts >= 5].index.tolist()
        outcomes_list = sorted(valid)

    return df, outcomes_list


# cache loaded datasets so switching back is instant
_CACHE = {}
def get_dataset(key):
    if key not in _CACHE:
        _CACHE[key] = load_dataset(key)
    return _CACHE[key]



_DFG_CACHE = {}

def get_dfg(key, min_events, sort_by, percentile=0.90):
    cache_key = (key, min_events, sort_by, percentile)
    if cache_key in _DFG_CACHE:
        return _DFG_CACHE[cache_key]
    raw, _ = get_dataset(key)
    _, _, _, paths, _ = build_grid(raw.copy(), min_events, sort_by)
    dfg = Counter()
    for path in paths:
        for i in range(len(path) - 1):
            dfg[(path[i], path[i+1])] += 1
    sorted_vals = sorted(dfg.values())
    idx = int(len(sorted_vals) * percentile)
    idx = min(idx, len(sorted_vals) - 1)  # guard against out of bounds
    freq_threshold = sorted_vals[idx] if sorted_vals else 1
    _DFG_CACHE[cache_key] = (dfg, freq_threshold)
    return dfg, freq_threshold



_SEQUENCE_CACHE = {}

def get_case_sequences(dataset):
    if dataset in _SEQUENCE_CACHE:
        return _SEQUENCE_CACHE[dataset]
    raw, _ = get_dataset(dataset)
    sequences = {}
    for case_id, case_df in raw.groupby("case_id"):
        case_df = case_df.sort_values("timestamp")
        sequences[case_id] = list(zip(case_df["activity"], case_df["role"], case_df["rel_time"]))
    _SEQUENCE_CACHE[dataset] = sequences
    return sequences


_GRID_CACHE = {}

def get_grid(key, min_events, sort_by):
    cache_key = (key, min_events, sort_by)
    if cache_key in _GRID_CACHE:
        return _GRID_CACHE[cache_key]
    raw, _ = get_dataset(key)
    result = build_grid(raw.copy(), min_events, sort_by)
    _GRID_CACHE[cache_key] = result
    return result




DEFAULT_DATASET = "Sepsis"

# ── helper ==> build everything from a filtered dataframe ────────────────────
def build_grid(df, min_events, sort_by="mean"):
    role_counts = df["role"].value_counts()
    activity_counts = df["activity"].value_counts()
    df = df[df["role"].isin(role_counts[role_counts >= min_events].index)]
    df = df[df["activity"].isin(activity_counts[activity_counts >= min_events].index)]

    if sort_by == "freq":
        activity_order = activity_counts[activity_counts >= min_events].sort_values(ascending=False).index.tolist()
        role_order     = role_counts[role_counts >= min_events].sort_values(ascending=False).index.tolist()
        activity_order = [a for a in activity_order if a in df["activity"].values]
        role_order     = [r for r in role_order     if r in df["role"].values]
    else:
        agg = getattr(df.groupby("activity")["rel_time"], sort_by)
        activity_order = agg().sort_values().index.tolist()
        agg = getattr(df.groupby("role")["rel_time"], sort_by)
        role_order = agg().sort_values().index.tolist()

    freq = (
        df.groupby(["activity", "role"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=activity_order, columns=role_order, fill_value=0)
    )

    act_idx  = {a: i for i, a in enumerate(activity_order)}
    role_idx = {r: i for i, r in enumerate(role_order)}

    paths = []
    case_ids_for_paths = []
    for case_id, case_df in df.groupby("case_id"):
        case_df = case_df.sort_values("timestamp")
        coords = [
            (act_idx[row.activity], role_idx[row.role])
            for row in case_df.itertuples()
            if row.activity in act_idx and row.role in role_idx
        ]
        if coords:
            paths.append(coords)
            case_ids_for_paths.append(case_id)

    return activity_order, role_order, freq, paths, case_ids_for_paths



def compute_chain_timing(dataset, valid_case_ids, chain, f_act, f_role):
    sequences = get_case_sequences(dataset)

    if len(chain) >= 2:
        acts = [c["activity"] for c in chain]
        roles = [c["role"] for c in chain]
        durations, starts, remainings = [], [], []
        for case_id in valid_case_ids:
            seq = sequences.get(case_id, [])
            for i in range(len(seq) - len(chain) + 1):
                window = seq[i:i+len(chain)]
                if [w[0] for w in window] == acts and [w[1] for w in window] == roles:
                    chain_start_t = window[0][2]
                    chain_end_t   = window[-1][2]
                    case_end_t    = seq[-1][2]
                    durations.append(chain_end_t - chain_start_t)
                    remainings.append(case_end_t - chain_end_t)
                    starts.append(chain_start_t)
                    break
        if durations:
            return (sum(durations) / len(durations),
                    sum(starts) / len(starts),
                    sum(remainings) / len(remainings))
        return None, None, None

    elif f_act and f_role:
        starts, remainings = [], []
        for case_id in valid_case_ids:
            seq = sequences.get(case_id, [])
            case_end_t = seq[-1][2] if seq else None
            for a, r, t in seq:
                if a == f_act and r == f_role:
                    starts.append(t)
                    if case_end_t is not None:
                        remainings.append(case_end_t - t)
                    break
        if starts:
            avg_remaining = sum(remainings) / len(remainings) if remainings else None
            return None, sum(starts) / len(starts), avg_remaining
        return None, None, None
    return None, None, None


def format_seconds(s):
    if s is None:
        return "—"
    minutes = s / 60
    if minutes < 60:
        return f"{minutes:.1f} min"
    hours = s / 3600
    if hours < 24:
        return f"{hours:.1f} hours"
    days = s / 86400
    return f"{days:.1f} days"


def build_figure(dataset, min_events, opacity, outcome=None, conformance=None,
                 focus=None, show_dots=True, use_color=True, sort_by="mean",
                 color_by_outcome=False, show_loops=False, loops_only=False, loop_opacity=40):
    if conformance is None:
        conformance = ["high", "mid", "low"]
    if focus is None:
        focus = {"chain": []}

    raw, _ = get_dataset(dataset)
    df = raw.copy()
    if outcome:
        valid_cases = df[df["outcome"].isin(outcome)]["case_id"].unique()
        df = df[df["case_id"].isin(valid_cases)]
    else:
        # explicitly empty = user deselected all
        df = df.iloc[0:0]

    # full grid from cache (all cases, for axis order and full paths)
    activity_order, role_order, freq, all_paths, all_case_ids = get_grid(dataset, min_events, sort_by)

    


    n_act = len(activity_order)
    n_roles = len(role_order)

    # ── resolve chain ──────────────────────────────────────────────────────
    chain  = focus.get("chain", [])
    f_act  = focus.get("f_act")
    f_role = focus.get("f_role")

    chain_idxs = []
    for cell in chain:
        a, r = cell.get("activity"), cell.get("role")
        if a in activity_order and r in role_order:
            chain_idxs.append((activity_order.index(a), role_order.index(r)))


    def matches_chain(path):
        if len(chain) <= 1:
            # single cell / row / col mode
            if f_act and f_role:
                ai = activity_order.index(f_act) if f_act in activity_order else None
                ri = role_order.index(f_role) if f_role in role_order else None
                if ai is None or ri is None:
                    return True
                return (ai, ri) in path
            elif f_act:
                ai = activity_order.index(f_act) if f_act in activity_order else None
                if ai is None:
                    return True
                return any(r == ai for r, _ in path)
            elif f_role:
                ri = role_order.index(f_role) if f_role in role_order else None
                if ri is None:
                    return True
                return any(c == ri for _, c in path)
            return True  # nothing selected

        # multi-dot consecutive match
        n = len(chain_idxs)
        if n == 0:
            return True
        for i in range(len(path) - n + 1):
            match = True
            for j in range(n):
                if path[i+j] != chain_idxs[j]:
                    match = False
                    break
            if match:
                return True
        return False


    

    #-------------------------------------------------------------------------------------------------------------------------------------


    # Alignment-inspired conformance scoring (diagonal score)

    def grid_move_score(path):
    
    # Alignment-inspired conformance score based on grid path geometry.
    
    # Each consecutive transition in a case path is classified by analogy
    # to alignment move types:
    
    #   Synchronous move  (Δact > 0, Δrole > 0) → cost 0.0  (best)
    #   Log-only move     (Δact = 0, Δrole ≠ 0) → cost 0.5
    #   Model-only move   (Δact > 0, Δrole = 0) → cost 0.5
    #   Backward move     (Δact < 0, any)        → cost 1.0  (loop/deviation)
    #   Self-loop         (Δact = 0, Δrole = 0)  → cost 1.0  (no progress)


    # Score = 1 - mean(transition costs)
    # Range: [0.0, 1.0], higher is better.
    
        if len(path) < 2:
            return 1.0

        costs = []
        for i in range(len(path) - 1):
            act_curr,  role_curr  = path[i]
            act_next,  role_next  = path[i + 1]

            d_act  = act_next  - act_curr
            d_role = role_next - role_curr

            if d_act > 0 and d_role > 0:
                cost = 0.0   # synchronous --> diagonal, both axes progress
            elif d_act < 0:
                cost = 1.0   # backward --> loop or severe deviation
            elif d_act == 0 and d_role == 0:
                cost = 1.0   # self-loop --> repeated identical cell
            elif d_act == 0 and d_role != 0:
                cost = 0.5   # log-only --> role changes, activity stays
            else:  # d_act > 0 and d_role == 0
                cost = 0.5   # model-only --> activity advances, role stays

            costs.append(cost)

        return 1.0 - (sum(costs) / len(costs))
   


    # ── DFG based conformance ──────────────────────────────────────────────

    dfg, freq_threshold = get_dfg(dataset, min_events, sort_by, percentile=0.90)

    def dfg_score(path):
        if len(path) < 2:
            return 1.0
        transitions = [(path[i], path[i+1]) for i in range(len(path) - 1)]
        conforming = sum(1 for t in transitions if dfg.get(t, 0) >= freq_threshold)
        return conforming / len(transitions)



    def combined_score(path):
        return 0.5 * grid_move_score(path) + 0.5 * dfg_score(path)


    #-------------------------------------------------------------------------------------------------------------------------------------



    # filter to selected outcomes
    valid_case_ids_outcome = set(df["case_id"].unique())
    paths = [p for p, cid in zip(all_paths, all_case_ids) if cid in valid_case_ids_outcome]
    case_ids_for_paths = [cid for cid in all_case_ids if cid in valid_case_ids_outcome]

    

    # compute scores once, will reuse everywhere
    path_scores = [combined_score(p) for p in paths]



    #-------------------------------------------------------------------------------------------------------------------------------------



    # ── loop analysis ──────────────────────────────────────────────────────
    def has_loop(path):
        return len(path) != len(set(path))


    t_high, t_mid = 0.75, 0.5

    def score_bucket(path):
        s = combined_score(path)
        if s >= t_high:  return "high"
        elif s >= t_mid: return "mid"
        else:            return "low"


    keep_mask = [
        (("high" if s >= t_high else "mid" if s >= t_mid else "low") in conformance) and matches_chain(p)
        for p, s in zip(paths, path_scores)
    ]
    filtered_case_ids = set(cid for cid, keep in zip(case_ids_for_paths, keep_mask) if keep)
    paths = [p for p, keep in zip(paths, keep_mask) if keep]

    # recompute freq from the fully filtered paths (outcome + conformance + chain)
    if not paths:
        freq_filtered = pd.DataFrame(
            np.zeros((len(activity_order), len(role_order)), dtype=int),
            index=activity_order, columns=role_order
        )
    else:
        freq_data = np.zeros((len(activity_order), len(role_order)), dtype=int)
        for path in paths:
            for ai, ri in path:
                freq_data[ai, ri] += 1
        freq_filtered = pd.DataFrame(freq_data, index=activity_order, columns=role_order)


    avg_duration, avg_start, avg_remaining = compute_chain_timing(dataset, filtered_case_ids, chain, f_act, f_role)


    filtered_scores = [s for s, keep in zip(path_scores, keep_mask) if keep]
    loop_paths = []
    for path, s in zip(paths, filtered_scores):
        if s >= t_high and "high" in conformance:
            loop_paths.append(path)
        elif t_mid <= s < t_high and "mid" in conformance:
            loop_paths.append(path)
        elif s < t_mid and "low" in conformance:
            loop_paths.append(path)

    
    cell_loop_counts = Counter()
    for path in loop_paths:
        visited = Counter(path)
        for cell, cnt in visited.items():
            if cnt > 1:
                cell_loop_counts[cell] += 1

    if loops_only:
        paths = [p for p in paths if has_loop(p)]

    # loop transition segments (backward moves) from conformance-filtered paths
    loop_seg_xs, loop_seg_ys = [], []
    for path in loop_paths:
        visited_so_far = set()
        for i in range(len(path) - 1):
            cell = path[i]
            next_cell = path[i+1]
            visited_so_far.add(cell)
            if next_cell in visited_so_far:
                loop_seg_xs += [role_order[cell[1]], role_order[next_cell[1]], None]
                loop_seg_ys += [activity_order[cell[0]], activity_order[next_cell[0]], None]

    fig = go.Figure()

    # ── heatmap ────────────────────────────────────────────────────────────
    fig.add_trace(go.Heatmap(
        z=freq_filtered.values,
        x=role_order,
        y=activity_order,
        colorscale="Blues",
        zmin=0,
        zmax=max(freq_filtered.values.max(), 1),
        showscale=True,
        opacity=0.4,
        hovertemplate="Activity: %{y}<br>Role: %{x}<br>Count: %{z}<extra></extra>",
        colorbar=dict(title="Frequency", thickness=12, len=0.4,
                      y=0.2, yanchor="bottom")
    ))


    op = opacity / 100
    lop = loop_opacity / 100
    GREEN = f"rgba(40,160,80,{op})"

    def bucket_paths(path_list, scores_list):
        h_xs, h_ys, m_xs, m_ys, l_xs, l_ys = [], [], [], [], [], []
        scores = []
        for path, s in zip(path_list, scores_list):
            if len(path) < 2:
                continue
            scores.append(s)
            xs = [role_order[c] for _, c in path] + [None]
            ys = [activity_order[r] for r, _ in path] + [None]
            if s >= t_high:
                h_xs += xs; h_ys += ys
            elif s >= t_mid:
                m_xs += xs; m_ys += ys
            else:
                l_xs += xs; l_ys += ys
        return h_xs, h_ys, m_xs, m_ys, l_xs, l_ys, scores

    h_xs, h_ys, m_xs, m_ys, l_xs, l_ys, scored = bucket_paths(paths, filtered_scores)

    n_high = sum(1 for s in scored if s >= t_high)
    n_mid  = sum(1 for s in scored if t_mid <= s < t_high)
    n_low  = sum(1 for s in scored if s < t_mid)

    OUTCOME_COLORS = {
        "Release A":  (6,  152, 70),    # green
        "Release B":   (50,  150, 220),  # blue 
        "Release C":  (153, 10,  17),   # red 
        "Release D":  (53,  10, 152),  # purple 
        "Return ER":   (227, 159, 182), # pink 
        "Other":      (120, 120, 120),  # gray
        # BPIC 2012
        "Approved":       (6,  152, 70),    # green 
        "Declined":       (153, 10,  17),   # red
        "Cancelled":      (50,  150, 220),  # blue
        "Offer Cancelled":(53,  10, 152),   # purple 
        "In Progress":    (120, 120, 120),  # gray
        # Domestic Declarations
        "Payment Handled":                      (6,  152, 70),    # green 
        "Declaration REJECTED by EMPLOYEE":     (153, 10,  17),   # red  
        "Declaration SAVED by EMPLOYEE":         (50,  150, 220),  # blue 
        "Declaration REJECTED by ADMINISTRATION":(53,  10, 152),  # purple 
        "Declaration REJECTED by SUPERVISOR":  (227, 159, 182), # pink
        "Declaration REJECTED by MISSING":      (120, 120, 120),  # gray
    }
    FALLBACK_COLORS = [
        (80,  180, 50),
        (200, 200, 20),
        (20,  200, 200),
    ]

    if color_by_outcome:
        _, outcomes_list_full = get_dataset(dataset)
        outcomes_to_color = outcome if outcome else outcomes_list_full

        for idx, oc in enumerate(outcomes_to_color):
            # filter raw to this outcome's cases only
            oc_case_ids = raw[raw["outcome"] == oc]["case_id"].unique()
            oc_df = df[df["case_id"].isin(oc_case_ids)] if outcome else raw[raw["case_id"].isin(oc_case_ids)].copy()

            oc_case_ids_set = set(oc_case_ids)
            oc_paths = [p for p, cid in zip(all_paths, all_case_ids) if cid in oc_case_ids_set]
            oc_paths = [p for p in oc_paths if score_bucket(p) in conformance]
            oc_paths = [p for p in oc_paths if matches_chain(p)]

            if oc in OUTCOME_COLORS:
                rc, gc, bc = OUTCOME_COLORS[oc]
            else:
                rc, gc, bc = FALLBACK_COLORS[idx % len(FALLBACK_COLORS)]
            color = f"rgba({rc},{gc},{bc},{op:.3f})"

            oc_xs, oc_ys = [], []
            for path in oc_paths:
                if len(path) < 2:
                    continue
                oc_xs += [role_order[c] for _, c in path] + [None]
                oc_ys += [activity_order[r] for r, _ in path] + [None]

            if oc_xs:
                fig.add_trace(go.Scatter(
                    x=oc_xs, y=oc_ys, mode="lines",
                    line=dict(color=color, width=1),
                    hoverinfo="skip", showlegend=True,
                    name=f"{oc} — {len(oc_paths)} cases",
                    xaxis="x", yaxis="y",
                ))
    else:
        # normal conformance coloring
        if "low" in conformance and l_xs:
            fig.add_trace(go.Scatter(
                x=l_xs, y=l_ys, mode="lines",
                line=dict(color=f"rgba(176,79,110,{op})" if use_color else GREEN, width=1), #217,99,137
                hoverinfo="skip", showlegend=True,
                name=f"Low conformance (<{t_mid:.2f}) — {n_low} cases",
                legendrank=3
            ))
        if "mid" in conformance and m_xs:
            fig.add_trace(go.Scatter(
                x=m_xs, y=m_ys, mode="lines",
                line=dict(color=f"rgba(99,137,217,{op})" if use_color else GREEN, width=1),
                hoverinfo="skip", showlegend=True,
                name=f"Mid conformance ({t_mid:.2f}–{t_high:.2f}) — {n_mid} cases",
                legendrank=2
            ))
        if "high" in conformance and h_xs:
            fig.add_trace(go.Scatter(
                x=h_xs, y=h_ys, mode="lines",
                line=dict(color=f"rgba(137,217,99,{op})" if use_color else GREEN, width=1), #176, 79, 110 rgba(137,217,99
                hoverinfo="skip", showlegend=True,
                name=f"High conformance (≥{t_high:.2f}) — {n_high} cases",
                legendrank=1
            ))


    # ── loop transition lines ──────────────────────────────────────────────
    if show_loops and loop_seg_xs:
        fig.add_trace(go.Scatter(
            x=loop_seg_xs, y=loop_seg_ys, mode="lines+markers",
            line=dict(color=f"rgba(242,103,74,{lop:.3f})", width=1.5),
            marker=dict(
                symbol="arrow", size=20,
                color=f"rgba(220,80,20,{lop:.3f})",
                angleref="previous",
                standoff=8,
            ),
            hoverinfo="skip", showlegend=True,
            name="Loop transitions",
            xaxis="x", yaxis="y",
        ))
    
    # ── intersection dots ──────────────────────────────────────────────────
    chain_set = set(chain_idxs)

     # highlight the active cell dot (single mode) or full chain (multi)
    if len(chain) <= 1 and f_act and f_role and f_act in activity_order and f_role in role_order:
        chain_set = {(activity_order.index(f_act), role_order.index(f_role))}
    else:
        chain_set = set(chain_idxs)


    chain_pos_map = {}
    for pos, ci in enumerate(chain_idxs):
        if ci not in chain_pos_map:
            chain_pos_map[ci] = pos + 1

    if show_dots:
        dot_x, dot_y, dot_cd, dot_colors, dot_sizes = [], [], [], [], []
        for ai_, a in enumerate(activity_order):
            for ri_, r in enumerate(role_order):
                c = int(freq.iloc[ai_, ri_])
                if c > 0:
                    dot_x.append(ri_)
                    dot_y.append(ai_)
                    dot_cd.append(["dot", a, r, c])
                    in_chain = (ai_, ri_) in chain_set
                    dot_colors.append("#E8A317" if in_chain else "rgba(70,70,70,0.40)")
                    max_freq = freq.values.max() if freq.values.max() > 0 else 1
                    raw_size = 4 + min(c / max_freq * 12, 12)
                    dot_sizes.append(12 if in_chain else raw_size)

        fig.add_trace(go.Scatter(
            x=dot_x, y=dot_y, mode="markers",
            marker=dict(size=dot_sizes, color=dot_colors, line=dict(width=0)),
            customdata=dot_cd,
            hovertemplate=("Activity: %{customdata[1]}"
                           "<br>Role: %{customdata[2]}"
                           "<br>Count: %{customdata[3]}"
                           "<br><i>click to add to chain</i><extra></extra>"),
            xaxis="x2", yaxis="y2", showlegend=False,
        ))

        # loop intensity rings
        if show_loops and cell_loop_counts:
            max_loops = max(cell_loop_counts.values()) if cell_loop_counts else 1
            ring_x, ring_y, ring_sizes, ring_colors, ring_cd = [], [], [], [], []
            for (ai_, ri_), loop_cnt in cell_loop_counts.items():
                if ai_ < len(activity_order) and ri_ < len(role_order):
                    ring_x.append(ri_)
                    ring_y.append(ai_)
                    ring_sizes.append(10 + (loop_cnt / max_loops) * 16)
                    intensity = loop_cnt / max_loops
                    ring_colors.append(f"rgba(220,50,50,{lop * (0.3 + intensity * 0.7):.2f})")
                    ring_cd.append(loop_cnt)

            fig.add_trace(go.Scatter(
                x=ring_x, y=ring_y, mode="markers",
                marker=dict(
                    size=ring_sizes,
                    color="rgba(0,0,0,0)",          # transparent fill
                    line=dict(width=2, color=ring_colors),
                    symbol="circle",
                ),
                hovertemplate="Loop cell<br>%{customdata} cases loop here<extra></extra>",
                customdata=ring_cd,
                xaxis="x2", yaxis="y2",
                showlegend=True, name="Loop intensity",
            ))

        # numbered labels on chain dots
        if chain_idxs:
            fig.add_trace(go.Scatter(
                x=[ci[1] for ci in chain_idxs],
                y=[ci[0] for ci in chain_idxs],
                mode="text",
                text=[str(i+1) for i in range(len(chain_idxs))],
                textfont=dict(size=9, color="white", family="sans-serif"),
                textposition="middle center",
                xaxis="x2", yaxis="y2",
                showlegend=False, hoverinfo="skip",
            ))

        # connector line between chained dots
        if len(chain_idxs) >= 2:
            conn_x = [ci[1] for ci in chain_idxs]
            conn_y = [ci[0] for ci in chain_idxs]
            fig.add_trace(go.Scatter(
                x=conn_x, y=conn_y, mode="lines+markers",
                line=dict(color="#E8A317", width=2.5, dash="dot"),
                marker=dict(size=0),
                xaxis="x2", yaxis="y2",
                showlegend=False, hoverinfo="skip",
            ))


    # ── row + col circles (lit for any cell in chain) ──────────────────────
    CIRCLE_OFF = 0.7
    LIT   = "#E8A317"
    UNLIT = "rgba(120,120,120,0.55)"


    def row_lit(a):
        if len(chain) > 1:
            return a in {c["activity"] for c in chain}
        return a == f_act

    def col_lit(r):
        if len(chain) > 1:
            return r in {c["role"] for c in chain}
        return r == f_role

    row_symbols = ["circle" if row_lit(a) else "circle-open" for a in activity_order]
    row_colors  = [LIT if row_lit(a) else UNLIT for a in activity_order]
    fig.add_trace(go.Scatter(
        x=[-CIRCLE_OFF] * n_act, y=list(range(n_act)), mode="markers",
        marker=dict(size=11, symbol=row_symbols, color=row_colors,
                    line=dict(width=1.4, color="#999")),
        customdata=[["row", a, ""] for a in activity_order],
        hovertemplate="Activity: %{customdata[1]}<extra></extra>",
        xaxis="x2", yaxis="y2", showlegend=False,
    ))

    col_symbols = ["circle" if col_lit(r) else "circle-open" for r in role_order]
    col_colors  = [LIT if col_lit(r) else UNLIT for r in role_order]
    fig.add_trace(go.Scatter(
        x=list(range(n_roles)), y=[-CIRCLE_OFF] * n_roles, mode="markers",
        marker=dict(size=11, symbol=col_symbols, color=col_colors,
                    line=dict(width=1.4, color="#999")),
        customdata=[["col", "", r] for r in role_order],
        hovertemplate="Role: %{customdata[2]}<extra></extra>",
        xaxis="x2", yaxis="y2", showlegend=False,
    ))

    # ── layout ─────────────────────────────────────────────────────────────
    PAD = 1.2
    x_range = [-PAD, n_roles - 0.5]
    y_range = [n_act - 0.5, -PAD]

    _SORT_LABELS = {"mean": "mean time", "median": "median time",
                    "min": "min time", "freq": "frequency"}
    _axis_label = _SORT_LABELS.get(sort_by, "mean time")

    fig.update_layout(
        dragmode="pan",
        xaxis=dict(
            title=f"Role (sorted by {_axis_label})",
            tickangle=-45, side="top",
            showgrid=True, gridcolor="rgba(0,0,0,0.08)",
            categoryorder="array", categoryarray=role_order,
            range=x_range,
        ),
        yaxis=dict(
            title=f"Activity (sorted by {_axis_label})",
            showgrid=True, gridcolor="rgba(0,0,0,0.08)",
            categoryorder="array", categoryarray=activity_order,
            range=y_range,
        ),
        xaxis2=dict(overlaying="x", side="top", range=x_range,
                    showgrid=False, showticklabels=False, zeroline=False),
        yaxis2=dict(overlaying="y", range=y_range,
                    showgrid=False, showticklabels=False, zeroline=False),
        legend=dict(
            orientation="v", x=1.02, y=1, xanchor="left", yanchor="top",
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="rgba(0,0,0,0.1)", borderwidth=1,
            font=dict(size=12)
        ),
        plot_bgcolor="white", paper_bgcolor="white",
        margin=dict(l=160, r=260, t=120, b=40),
        height=None, autosize=True,
    )

    return fig, avg_duration, avg_start, avg_remaining, len(paths)

# ── app layout ─────────────────────────────────────────────────────────────
app = Dash(__name__)

app.layout = html.Div([

    # ── left sidebar ───────────────────────────────────────────────────────
    html.Div([
        html.H3("Controls", style={
            "fontSize": "15px",
            "fontWeight": "500",
            "marginBottom": "1.5rem",
        }),

        html.Label("Dataset", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.3rem"
        }),
        dcc.Dropdown(
            id="dataset-dropdown",
            options=[{"label": k, "value": k} for k in DATASETS],
            value=DEFAULT_DATASET,
            clearable=False,
            style={"fontSize": "13px"}
        ),

        html.Div(style={"marginBottom": "2rem"}),

        html.Label("Min events threshold", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.3rem"
        }),
        dcc.Slider(
            id="min-events-slider",
            min=1, max=1000, step=1, value=10,
            marks={1: "1", 250: "250", 500: "500", 750: "750", 1000: "1000"},
            tooltip={"placement": "bottom", "always_visible": True},
        ),

        html.Div(style={"marginBottom": "2rem"}),

        html.Label("Path opacity", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.3rem"
        }),
        dcc.Slider(
            id="opacity-slider",
            min=1, max=50, step=1, value=2,
            marks={1: "1%", 25: "25%", 50: "50%"},
            tooltip={"placement": "bottom", "always_visible": True},
        ),

        

        html.Div(style={"marginBottom": "2rem"}),

        html.Label("Axis sort by", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.3rem"
        }),
        dcc.Dropdown(
            id="sort-dropdown",
            options=[
                {"label": "Mean time",   "value": "mean"},
                {"label": "Median time", "value": "median"},
                {"label": "Min time",    "value": "min"},
                {"label": "Frequency",   "value": "freq"},
            ],
            value="mean",
            clearable=False,
            style={"fontSize": "13px"},
        ),


        html.Div(style={"marginBottom": "1.5rem"}),

        html.Label("Filter by outcome", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.5rem"
        }),
        dcc.Dropdown(
            id="outcome-dropdown",
            options=[],
            value=[],
            multi=True,
            placeholder="All outcomes shown...",
            style={"fontSize": "12px"},
        ),

        html.Div(style={"marginBottom": "0.5rem"}),
        dcc.Checklist(
            id="outcome-color-toggle",
            options=[{"label": " Color by outcome", "value": "colored"}],
            value=[],
            labelStyle={"fontSize": "13px", "cursor": "pointer"},
        ),

        


        html.Div(style={"marginBottom": "1.5rem"}),

        html.Label("Filter by conformance", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.5rem"
        }),
        dcc.Checklist(
            id="conformance-filter",
            options=[
                {"label": " High Conformance",  "value": "high"},
                {"label": " Medium Conformance", "value": "mid"},
                {"label": " Low Conformance",   "value": "low"},
            ],
            value=["high", "mid", "low"],
            labelStyle={"display": "block", "fontSize": "13px",
                        "marginBottom": "0.3rem", "cursor": "pointer"},
        ),

        html.Div(style={"marginBottom": "1rem"}),

        dcc.Checklist(
            id="conformance-color-toggle",
            options=[{"label": " Color by conformance", "value": "colored"}],
            value=[],
            labelStyle={"fontSize": "13px", "cursor": "pointer"},
        ),


        html.Div(style={"marginBottom": "1.5rem"}),


        dcc.Checklist(
            id="loop-view-toggle",
            options=[{"label": " Show loop intensity", "value": "loops"}],
            value=[],
            labelStyle={"fontSize": "13px", "cursor": "pointer"},
        ),

        html.Div(style={"marginBottom": "0.5rem"}),

        dcc.Checklist(
            id="loop-cases-only",
            options=[{"label": " Looping cases only", "value": "looping"}],
            value=[],
            labelStyle={"fontSize": "13px", "cursor": "pointer"},
        ),

        html.Div(style={"marginBottom": "1.5rem"}),

        html.Label("Loop opacity", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.3rem"
        }),
        dcc.Slider(
            id="loop-opacity-slider",
            min=1, max=100, step=1, value=3,
            marks={1: "1%", 50: "50%", 100: "100%"},
            tooltip={"placement": "bottom", "always_visible": True},
        ),


        html.Div(style={
            "marginTop": "auto",
            "paddingTop": "1.5rem",
            "borderTop": "1px solid #ddd",
            "marginBottom": "0.5rem",
        }),

        html.Label("Selected chain", style={
            "fontSize": "13px", "color": "#555",
            "display": "block", "marginBottom": "0.5rem",
            "fontWeight": "500",
        }),
        html.Div(id="focus-display", style={
            "minHeight": "20px", "marginBottom": "0.8rem"
        }),
        html.Div(id="timing-display", style={
            "fontSize": "12px", "color": "#555", "marginTop": "0.4rem"
        }),
        html.Button("Clear focus", id="clear-focus-btn", n_clicks=0, style={
            "fontSize": "12px", "padding": "3px 10px", "marginTop": "0.4rem","cursor": "pointer"
        }),


        dcc.Store(id="focus-store", data={"chain": [], "f_act": None, "f_role": None}),

    ], style={
        "width": "220px",
        "minWidth": "220px",
        "padding": "1.5rem 1rem",
        "borderRight": "1px solid #eee",
        "background": "#fafafa",
        "overflowY": "auto",
        "display": "flex",
        "flexDirection": "column",
    }),

    # ── main graph area ────────────────────────────────────────────────────
    html.Div([
        html.Div([
            html.H2(id="dataset-title", style={
                "fontSize": "20px",
                "fontWeight": "500",
                "margin": "0",
            }),
            html.Div(id="dataset-stats", style={
                "display": "flex", "gap": "0.4rem", "alignItems": "center",
            }),
        ], style={
            "display": "flex",
            "alignItems": "center",
            "justifyContent": "space-between",  
            "marginTop": "1rem",                
            "marginBottom": "0.5rem",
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


def _focus_label(chain, f_act=None, f_role=None):
    if not chain and not f_act and not f_role:
        return [html.Div("No focus", style={"fontSize": "12px", "color": "#999"})]

    if len(chain) <= 1:
        parts = []
        if f_act and f_role:
            parts.append(html.Div(f"Cell: {f_act} × {f_role}",
                style={"fontSize": "12px", "color": "#B8860B", "marginBottom": "2px"}))
        elif f_act:
            parts.append(html.Div(f"Activity: {f_act} (all roles)",
                style={"fontSize": "12px", "color": "#B8860B"}))
        elif f_role:
            parts.append(html.Div(f"Role: {f_role} (all activities)",
                style={"fontSize": "12px", "color": "#B8860B"}))
        return parts

    return [html.Div(f"{i+1}) {c['activity']} × {c['role']}", style={
        "fontSize": "12px", "color": "#B8860B", "marginBottom": "2px"
    }) for i, c in enumerate(chain)]


def _timing_label(chain, avg_duration, avg_start, avg_remaining):
    if avg_duration is not None:
        return html.Div([
            html.Div(f"Avg. chain duration: {format_seconds(avg_duration)}",
                     style={"fontSize": "12px", "color": "#555"}),
            html.Div(f"Avg. remaining time: {format_seconds(avg_remaining)}",
                     style={"fontSize": "12px", "color": "#555", "marginTop": "2px"}),
        ])
    elif avg_start is not None:
        parts = [
            html.Div(f"Occurs on avg.: {format_seconds(avg_start)} into case",
                     style={"fontSize": "12px", "color": "#555"}),
        ]
        if avg_remaining is not None:
            parts.append(html.Div(f"Avg. remaining time: {format_seconds(avg_remaining)}",
                     style={"fontSize": "12px", "color": "#555", "marginTop": "2px"}))
        return html.Div(parts)
    return html.Div("", style={"fontSize": "12px"})


def get_dataset_stats(key):
    raw, _ = get_dataset(key)
    return {
        "activities": raw["activity"].nunique(),
        "roles": raw["role"].nunique(),
        "cases": raw["case_id"].nunique(),
    }

def _stat_badges(stats, n_displayed):
    def pill(label, value, bg, border, fg):
        return html.Div([
            html.Span(f"{value:,}", style={"fontWeight": "600", "marginRight": "4px", "color": fg}),
            html.Span(label, style={"color": fg}),
        ], style={
            "fontSize": "15px", "background": bg,
            "border": f"1px solid {border}", "borderRadius": "12px",
            "padding": "3px 10px",
        })
    return [
        pill("cases",      stats["cases"],      "#eaf1fb", "#c3d6f0", "#3b6fb0"),  # blue
        pill("activities", stats["activities"], "#e7f3ec", "#bcdfc8", "#237a49"),  # green
        pill("roles",      stats["roles"],      "#fbeaee", "#f0c6d5", "#bc566d"),  # purple
        pill("displayed",  n_displayed,         "#f4eecd", "#e0cd6d", "#906921"),  # highlighted, last
    ]


@app.callback(
    Output("focus-store", "data"),
    Output("focus-display", "children"),
    Input("grid-plot", "clickData"),
    Input("clear-focus-btn", "n_clicks"),
    Input("dataset-dropdown", "value"),
    State("focus-store", "data"),
    prevent_initial_call=True,
)
def update_focus(click_data, clear_clicks, dataset, current):
    if current is None:
        current = {"chain": [], "f_act": None, "f_role": None}
    chain = current.get("chain", [])
    f_act  = current.get("f_act")
    f_role = current.get("f_role")
    trig = callback_context.triggered[0]["prop_id"] if callback_context.triggered else ""

    if "clear-focus-btn" in trig or "dataset-dropdown" in trig:
        return {"chain": [], "f_act": None, "f_role": None}, _focus_label([], None, None)

    if "grid-plot" in trig and click_data:
        cd = click_data["points"][0].get("customdata")
        if not cd:
            return current, _focus_label(chain, f_act, f_role)
        kind = cd[0]

        if kind == "dot":
            # chain mode for 2+ clicks, single cell for first
            clicked = {"activity": cd[1], "role": cd[2]}
            found_idx = None
            for i, c in enumerate(chain):
                if c == clicked:
                    found_idx = i
                    break
            if found_idx is not None:
                new_chain = chain[:found_idx]
            else:
                new_chain = chain + [clicked]

            if len(new_chain) == 0:
                return {"chain": [], "f_act": None, "f_role": None}, _focus_label([], None, None)
            elif len(new_chain) == 1:
                a, r = new_chain[0]["activity"], new_chain[0]["role"]
                return {"chain": new_chain, "f_act": a, "f_role": r}, _focus_label(new_chain, a, r)
            else:
                return {"chain": new_chain, "f_act": None, "f_role": None}, _focus_label(new_chain, None, None)

        elif kind == "row" and len(chain) <= 1:
            clicked_act = cd[1]
            if f_act == clicked_act:
                # drop activity, keep role
                new_act = None
            else:
                # set new activity, keep current role
                new_act = clicked_act
            new_role = f_role
            # update chain to reflect
            if new_act and new_role:
                new_chain = [{"activity": new_act, "role": new_role}]
            elif new_act or new_role:
                new_chain = chain  # keep chain as is for label
            else:
                new_chain = []
            return {"chain": new_chain, "f_act": new_act, "f_role": new_role}, _focus_label(new_chain, new_act, new_role)

        elif kind == "col" and len(chain) <= 1:
            clicked_role = cd[2]
            if f_role == clicked_role:
                # drop role, keep activity
                new_role = None
            else:
                new_role = clicked_role
            new_act = f_act
            if new_act and new_role:
                new_chain = [{"activity": new_act, "role": new_role}]
            elif new_act or new_role:
                new_chain = chain
            else:
                new_chain = []
            return {"chain": new_chain, "f_act": new_act, "f_role": new_role}, _focus_label(new_chain, new_act, new_role)

    return current, _focus_label(chain, f_act, f_role)

# ── callback ───────────────────────────────────────────────────────────────
@app.callback(
    Output("grid-plot", "figure"),
    Output("outcome-dropdown", "options"),
    Output("outcome-dropdown", "value"),
    Output("dataset-title", "children"),
    Output("dataset-stats", "children"),
    Output("timing-display", "children"),
    Input("dataset-dropdown", "value"),
    Input("min-events-slider", "value"),
    Input("opacity-slider", "value"),
    Input("outcome-dropdown", "value"),
    Input("conformance-filter", "value"),
    Input("focus-store", "data"),
    Input("conformance-color-toggle", "value"),
    Input("sort-dropdown", "value"),
    Input("outcome-color-toggle", "value"),
    Input("loop-view-toggle", "value"),
    Input("loop-cases-only", "value"),
    Input("loop-opacity-slider", "value"),
)
def update(dataset, min_events, opacity, outcome, conformance, focus,
           color_toggle, sort_by, outcome_color,
           loop_view, loop_cases_only, loop_opacity):
    _, outcomes_list = get_dataset(dataset)
    trigger = callback_context.triggered[0]["prop_id"] if callback_context.triggered else ""
    if "dataset-dropdown" in trigger or not trigger:
        outcome = outcomes_list
    options = [{"label": o, "value": o} for o in outcomes_list]
    title = f"Activities × Roles Grid | {DATASETS[dataset]['title']}"
    
    use_color = "colored" in (color_toggle or [])
    color_by_outcome = "colored" in (outcome_color or [])
    
    show_loops = "loops" in (loop_view or [])
    loops_only = "looping" in (loop_cases_only or [])
    fig, avg_duration, avg_start, avg_remaining, n_displayed = build_figure(dataset, min_events, opacity, outcome, conformance,
                       focus, use_color=use_color, sort_by=sort_by,
                       color_by_outcome=color_by_outcome,
                       show_loops=show_loops, loops_only=loops_only, loop_opacity=loop_opacity)
    
    stats_badges = _stat_badges(get_dataset_stats(dataset), n_displayed)

    chain = focus.get("chain", [])
    timing_text = _timing_label(chain, avg_duration, avg_start, avg_remaining)

    return fig, options, outcome, title, stats_badges, timing_text

if __name__ == "__main__":
    app.run(debug=True)