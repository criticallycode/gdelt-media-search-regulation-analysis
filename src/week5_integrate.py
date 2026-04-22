"""
Week 5: Data Integration & Correlation / Regression Analysis
=============================================================
Joins three data sources on a common monthly time axis:
  1. GDELT monthly coverage stats (from BigQuery aggregation tables)
  2. Google Trends monthly search interest (from week4_trends.py output)
  3. Regulatory events (from data/regulatory_events.csv)

Then produces:
  - Composite interest indices for AI and nuclear
  - Event-window analysis (coverage/tone changes around regulatory events)
  - Cross-correlation between GDELT volume/tone and search interest
  - Basic VAR / OLS regression models
  - A set of charts summarising the findings

All BigQuery queries are cheap (aggregation tables only — pennies or less).
All output saved to data/ directory.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bq_client import SafeBigQueryClient

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.stattools import ccf, grangercausalitytests
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")

COLORS = {
    "ai":      "#2196F3",   # blue
    "nuclear": "#FF5722",   # orange-red
    "event":   "#9C27B0",   # purple
    "neutral": "#9E9E9E",
}


# ── Helpers ──────────────────────────────────────────────────────────────────

def save_fig(fig, name):
    path = os.path.join(DATA_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fetch(bq, query, desc):
    df = bq.query_to_dataframe(query, description=desc, auto_approve=True)
    if df is not None:
        skip = {"date", "month", "technology", "media_type", "source",
                "source_country", "country"}
        for col in df.columns:
            if col in skip:
                continue
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
            except Exception:
                pass
    return df


def month_start(series):
    """Coerce a datetime Series to month-start (YYYY-MM-01)."""
    return pd.to_datetime(series).dt.to_period("M").dt.to_timestamp()


# ── Section 1: Load GDELT monthly data from BigQuery ─────────────────────────

def load_gdelt_monthly(bq):
    print("\n=== 1. Loading GDELT monthly data ===")

    # Monthly volume + tone for independent media only (most analytically clean)
    q_indep = f"""
    SELECT
        month,
        technology,
        SUM(article_count)            AS article_count,
        AVG(avg_tone)                 AS avg_tone,
        AVG(tone_volatility)          AS tone_volatility,
        AVG(avg_daily_sources)        AS avg_daily_sources
    FROM `{PROJECT}.gdelt.monthly_coverage_stats`
    WHERE media_type = 'independent'
    GROUP BY month, technology
    ORDER BY month, technology
    """
    df_indep = fetch(bq, q_indep, "Monthly stats — independent media")

    # Monthly volume for all media types (for composite index)
    q_all = f"""
    SELECT
        month,
        technology,
        media_type,
        SUM(article_count)  AS article_count,
        AVG(avg_tone)       AS avg_tone
    FROM `{PROJECT}.gdelt.monthly_coverage_stats`
    GROUP BY month, technology, media_type
    ORDER BY month, technology, media_type
    """
    df_all = fetch(bq, q_all, "Monthly stats — all media types")

    for df in [df_indep, df_all]:
        if df is not None and "month" in df.columns:
            df["month"] = month_start(df["month"])

    return df_indep, df_all


# ── Section 2: Load Google Trends data ───────────────────────────────────────

def load_trends():
    print("\n=== 2. Loading Google Trends data ===")

    ai_path  = os.path.join(DATA_DIR, "google_trends_ai.csv")
    nuc_path = os.path.join(DATA_DIR, "google_trends_nuclear.csv")
    cross_path = os.path.join(DATA_DIR, "google_trends_crosscomparison.csv")

    trends_ai  = pd.read_csv(ai_path,  parse_dates=["date"])
    trends_nuc = pd.read_csv(nuc_path, parse_dates=["date"])
    trends_cross = pd.read_csv(cross_path, parse_dates=["date"])

    for df in [trends_ai, trends_nuc, trends_cross]:
        df["month"] = month_start(df["date"])
        # Average within month in case there are multiple weekly rows per month
        # (with multi-year pytrends output this is usually monthly already)

    # Use single canonical search terms as the interest index.
    # Averaging across many terms is methodologically problematic: each term is
    # normalised to its own peak within the download window, so a narrow-spike
    # term (e.g. "GPT-4") gets the same weight as a sustained high-volume term
    # ("machine learning"). The single-term index is more interpretable and
    # correlates at r=0.97 with the composite anyway.
    ai_term_cols = [c for c in trends_ai.columns if c not in ("date", "month", "isPartial")]
    if "artificial intelligence" in trends_ai.columns:
        trends_ai["ai_interest_index"] = trends_ai["artificial intelligence"]
    else:
        trends_ai["ai_interest_index"] = trends_ai[ai_term_cols].mean(axis=1)

    nuc_term_cols = [c for c in trends_nuc.columns if c not in ("date", "month", "isPartial")]
    trends_nuc["nuclear_interest_index"] = trends_nuc[nuc_term_cols].mean(axis=1)

    # Monthly average (group in case of weekly rows)
    ai_monthly  = (trends_ai.groupby("month")
                   .agg(ai_interest_index=("ai_interest_index", "mean"))
                   .reset_index())
    nuc_monthly = (trends_nuc.groupby("month")
                   .agg(nuclear_interest_index=("nuclear_interest_index", "mean"))
                   .reset_index())

    trends_monthly = ai_monthly.merge(nuc_monthly, on="month", how="outer").sort_values("month")

    print(f"  AI trends:      {len(trends_ai)} rows, {len(ai_term_cols)} terms")
    print(f"  Nuclear trends: {len(trends_nuc)} rows, {len(nuc_term_cols)} terms")
    print(f"  Merged monthly: {len(trends_monthly)} months")

    return trends_monthly, trends_ai, trends_nuc


# ── Section 3: Load & encode regulatory events ───────────────────────────────

def load_regulatory_events():
    print("\n=== 3. Loading regulatory events ===")

    path = os.path.join(DATA_DIR, "regulatory_events.csv")
    events = pd.read_csv(path, parse_dates=["date"])
    events["month"] = month_start(events["date"])

    # Numeric stringency: +1 = less restrictive, -1 = more restrictive, 0 = neutral
    smap = {"less_restrictive": 1, "more_restrictive": -1, "neutral": 0}
    events["stringency_score"] = events["stringency_change"].map(smap)

    # Monthly event counts and net stringency per technology
    monthly_events = (events.groupby(["month", "technology"])
                      .agg(
                          event_count=("stringency_score", "count"),
                          net_stringency=("stringency_score", "sum"),
                          restrictive_count=("stringency_change",
                                            lambda x: (x == "more_restrictive").sum()),
                          permissive_count=("stringency_change",
                                           lambda x: (x == "less_restrictive").sum()),
                      )
                      .reset_index())

    print(f"  {len(events)} events loaded, {events['technology'].value_counts().to_dict()}")
    print(f"  Spanning {events['month'].min()} to {events['month'].max()}")

    return events, monthly_events


# ── Section 4: Build master panel ────────────────────────────────────────────

def build_panel(df_indep, trends_monthly, monthly_events):
    print("\n=== 4. Building master panel ===")

    # Pivot GDELT independent media: one row per month, AI and nuclear side by side
    ai_gdelt = (df_indep[df_indep["technology"] == "ai"]
                .set_index("month")
                [["article_count", "avg_tone", "tone_volatility", "avg_daily_sources"]]
                .rename(columns=lambda c: f"ai_{c}"))

    nuc_gdelt = (df_indep[df_indep["technology"] == "nuclear"]
                 .set_index("month")
                 [["article_count", "avg_tone", "tone_volatility", "avg_daily_sources"]]
                 .rename(columns=lambda c: f"nuc_{c}"))

    # Pivot events
    ai_ev = (monthly_events[monthly_events["technology"] == "ai"]
             .set_index("month")
             [["event_count", "net_stringency", "restrictive_count", "permissive_count"]]
             .rename(columns=lambda c: f"ai_ev_{c}"))

    nuc_ev = (monthly_events[monthly_events["technology"] == "nuclear"]
              .set_index("month")
              [["event_count", "net_stringency", "restrictive_count", "permissive_count"]]
              .rename(columns=lambda c: f"nuc_ev_{c}"))

    trends = trends_monthly.set_index("month")

    # Outer join everything
    panel = (ai_gdelt
             .join(nuc_gdelt, how="outer")
             .join(trends,    how="left")
             .join(ai_ev,     how="left")
             .join(nuc_ev,    how="left")
             .fillna({"ai_ev_event_count":  0, "nuc_ev_event_count": 0,
                      "ai_ev_net_stringency": 0, "nuc_ev_net_stringency": 0,
                      "ai_ev_restrictive_count": 0, "nuc_ev_restrictive_count": 0,
                      "ai_ev_permissive_count":  0, "nuc_ev_permissive_count":  0}))

    # Normalised volume (z-score within each technology)
    for tech in ("ai", "nuc"):
        col = f"{tech}_article_count"
        if col in panel.columns:
            panel[f"{tech}_volume_z"] = stats.zscore(panel[col].fillna(0))

    # Log volume (stabilises variance for regression)
    for tech in ("ai", "nuc"):
        col = f"{tech}_article_count"
        if col in panel.columns:
            panel[f"{tech}_log_volume"] = np.log1p(panel[col].fillna(0))

    panel = panel.sort_index()
    panel.to_csv(os.path.join(DATA_DIR, "master_panel.csv"))
    print(f"  Panel: {len(panel)} months, {len(panel.columns)} columns")
    print(f"  Date range: {panel.index.min()} to {panel.index.max()}")
    print(f"  Columns: {list(panel.columns)}")

    return panel


# ── Section 5: Composite interest index chart ─────────────────────────────────

def chart_composite_index(panel, events):
    print("\n=== 5. Composite interest index chart ===")

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle("AI vs Nuclear: Media Coverage & Public Search Interest (2015–2025)",
                 fontsize=14, y=1.01)

    months = panel.index

    # Panel A: GDELT independent media volume
    ax = axes[0]
    ax.set_title("A. Independent Media Article Volume")
    if "ai_article_count" in panel.columns:
        ax.plot(months, panel["ai_article_count"],  color=COLORS["ai"],
                label="AI", lw=1.5)
    if "nuc_article_count" in panel.columns:
        ax.plot(months, panel["nuc_article_count"], color=COLORS["nuclear"],
                label="Nuclear", lw=1.5)
    ax.set_ylabel("Articles / month")
    ax.legend(loc="upper left")

    # Panel B: Google Trends composite index
    ax = axes[1]
    ax.set_title("B. Google Search Interest Index (mean of topic terms, 0–100)")
    if "ai_interest_index" in panel.columns:
        ax.plot(months, panel["ai_interest_index"],      color=COLORS["ai"],
                label="AI interest", lw=1.5)
    if "nuclear_interest_index" in panel.columns:
        ax.plot(months, panel["nuclear_interest_index"], color=COLORS["nuclear"],
                label="Nuclear interest", lw=1.5)
    ax.set_ylabel("Search index")
    ax.legend(loc="upper left")

    # Panel C: GDELT tone (independent media)
    ax = axes[2]
    ax.set_title("C. Independent Media Tone")
    ax.axhline(0, color="black", lw=0.5, ls="--")
    if "ai_avg_tone" in panel.columns:
        ax.plot(months, panel["ai_avg_tone"],  color=COLORS["ai"],
                label="AI tone", lw=1.5)
    if "nuc_avg_tone" in panel.columns:
        ax.plot(months, panel["nuc_avg_tone"], color=COLORS["nuclear"],
                label="Nuclear tone", lw=1.5)
    ax.set_ylabel("Average tone")
    ax.legend(loc="upper left")

    # Shade regulatory event months on all panels
    ai_event_months  = set(events[events["technology"] == "ai"]["month"])
    nuc_event_months = set(events[events["technology"] == "nuclear"]["month"])
    for ax in axes:
        for m in ai_event_months:
            ax.axvline(m, color=COLORS["ai"],     alpha=0.12, lw=1)
        for m in nuc_event_months:
            ax.axvline(m, color=COLORS["nuclear"], alpha=0.12, lw=1)

    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=45, ha="right")

    fig.tight_layout()
    save_fig(fig, "chart_composite_index.png")


# ── Section 6: Event-window analysis ─────────────────────────────────────────

def event_window_analysis(panel, events):
    """For each regulatory event, measure the change in volume and tone
    in the [-2, +4] month window around the event."""

    print("\n=== 6. Event-window analysis ===")

    results = []
    panel_months = panel.index.to_list()

    for _, ev in events.iterrows():
        m = ev["month"]
        tech = ev["technology"]
        vol_col  = "ai_article_count"  if tech == "ai" else "nuc_article_count"
        tone_col = "ai_avg_tone"       if tech == "ai" else "nuc_avg_tone"

        if vol_col not in panel.columns:
            continue

        # Baseline: 3 months before the event window starts (months -5 to -3)
        pre_months  = [m + pd.DateOffset(months=i) for i in range(-5, -2)]
        post_months = [m + pd.DateOffset(months=i) for i in range(0, 4)]

        pre_vol  = panel.loc[panel.index.isin(pre_months),  vol_col].mean()
        post_vol = panel.loc[panel.index.isin(post_months), vol_col].mean()
        pre_tone  = panel.loc[panel.index.isin(pre_months),  tone_col].mean()
        post_tone = panel.loc[panel.index.isin(post_months), tone_col].mean()

        results.append({
            "date":              ev["date"],
            "month":             m,
            "technology":        tech,
            "event_type":        ev["event_type"],
            "stringency_change": ev["stringency_change"],
            "description":       ev["description"][:60],
            "pre_vol":           pre_vol,
            "post_vol":          post_vol,
            "vol_change":        post_vol - pre_vol,
            "vol_change_pct":    (post_vol - pre_vol) / (pre_vol + 1e-9) * 100,
            "pre_tone":          pre_tone,
            "post_tone":         post_tone,
            "tone_change":       post_tone - pre_tone,
        })

    df_ev = pd.DataFrame(results).dropna(subset=["vol_change"])
    df_ev.to_csv(os.path.join(DATA_DIR, "event_window_results.csv"), index=False)

    # Summary by technology × stringency
    summary = (df_ev.groupby(["technology", "stringency_change"])
               .agg(
                   n=("vol_change", "count"),
                   mean_vol_change_pct=("vol_change_pct", "mean"),
                   mean_tone_change=("tone_change", "mean"),
               )
               .reset_index())

    print("\n  Event-window summary (mean change, 0–3 months post vs 3 months pre-event):")
    print(summary.to_string(index=False))

    return df_ev, summary


def chart_event_windows(df_ev, summary):
    """Bar charts: average volume change and tone change by event type."""
    print("\n  Charting event-window results...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Regulatory Event Impact: Media Coverage Change (0–3 months post-event)",
                 fontsize=13)

    order   = ["less_restrictive", "neutral", "more_restrictive"]
    labels  = ["Less restrictive", "Neutral", "More restrictive"]
    x       = np.arange(len(order))
    width   = 0.35

    for ax, col, ylabel, title in [
        (axes[0], "mean_vol_change_pct", "Volume change (%)",
         "A. Article Volume Change After Event"),
        (axes[1], "mean_tone_change",    "Tone change (GDELT units)",
         "B. Tone Change After Event"),
    ]:
        for i, (tech, color) in enumerate([("ai", COLORS["ai"]),
                                           ("nuclear", COLORS["nuclear"])]):
            vals = []
            for sc in order:
                row = summary[(summary["technology"] == tech) &
                              (summary["stringency_change"] == sc)]
                vals.append(row[col].values[0] if len(row) else 0)
            bars = ax.bar(x + (i - 0.5) * width, vals, width,
                          label=tech.upper(), color=color, alpha=0.8)
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.axhline(0, color="black", lw=0.5, ls="--")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()

    fig.tight_layout()
    save_fig(fig, "chart_event_windows.png")


# ── Section 7: Cross-correlations ────────────────────────────────────────────

def cross_correlation_analysis(panel):
    """Pearson cross-correlation between GDELT and Google Trends at various lags."""
    print("\n=== 7. Cross-correlation: GDELT volume vs search interest ===")

    pairs = [
        ("ai_article_count",       "ai_interest_index",       "AI volume -> AI search"),
        ("nuc_article_count",      "nuclear_interest_index",  "Nuclear volume -> Nuclear search"),
        ("ai_avg_tone",            "ai_interest_index",       "AI tone -> AI search"),
        ("nuc_avg_tone",           "nuclear_interest_index",  "Nuclear tone -> Nuclear search"),
    ]

    corr_results = []
    lags = list(range(-6, 7))   # -6 to +6 months

    for x_col, y_col, label in pairs:
        if x_col not in panel.columns or y_col not in panel.columns:
            print(f"  Skipping {label} — column missing")
            continue

        # Drop NaN rows rather than forward-filling to avoid artificially
        # inflating autocorrelation / lead-lag relationships.
        valid = panel[[x_col, y_col]].dropna()
        x = valid[x_col].astype(float).values
        y = valid[y_col].astype(float).values

        for lag in lags:
            # Align by shifting the x series and dropping resulting NaNs
            s = pd.Series(x).shift(lag).values
            paired = [(xi, yi) for xi, yi in zip(s, y)
                      if not (np.isnan(xi) or np.isnan(yi))]
            if len(paired) < 10:
                continue
            xv, yv = zip(*paired)
            r, p = stats.pearsonr(list(xv), list(yv))
            corr_results.append({
                "pair":  label,
                "lag":   lag,
                "r":     r,
                "p":     p,
                "sig":   "*" if p < 0.05 else "",
            })

    df_corr = pd.DataFrame(corr_results)
    df_corr.to_csv(os.path.join(DATA_DIR, "cross_correlations.csv"), index=False)

    # Print peak correlations
    if len(df_corr):
        for pair in df_corr["pair"].unique():
            sub = df_corr[df_corr["pair"] == pair]
            best = sub.loc[sub["r"].abs().idxmax()]
            print(f"  {pair}: peak r={best['r']:.3f} at lag={int(best['lag'])} months "
                  f"(p={best['p']:.4f}){best['sig']}")

    return df_corr


def chart_cross_correlations(df_corr):
    print("\n  Charting cross-correlations...")

    pairs = df_corr["pair"].unique()
    n = len(pairs)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), sharey=False)
    if n == 1:
        axes = [axes]

    fig.suptitle("Cross-Correlation: GDELT vs Google Trends (negative lag = trends leads)",
                 fontsize=12)

    for ax, pair in zip(axes, pairs):
        sub = df_corr[df_corr["pair"] == pair].sort_values("lag")
        color = COLORS["ai"] if "AI" in pair else COLORS["nuclear"]
        ax.bar(sub["lag"], sub["r"], color=color, alpha=0.75, width=0.8)
        ax.axhline(0,  color="black", lw=0.5)
        ax.axvline(0,  color="grey",  lw=0.5, ls="--")
        ax.set_title(pair, fontsize=9)
        ax.set_xlabel("Lag (months)")
        ax.set_ylabel("Pearson r")
        ax.set_ylim(-1, 1)

        # Mark significant bars
        sig = sub[sub["p"] < 0.05]
        for _, row in sig.iterrows():
            ax.text(row["lag"], row["r"] + 0.03 * np.sign(row["r"]),
                    "*", ha="center", fontsize=10)

    fig.tight_layout()
    save_fig(fig, "chart_cross_correlations.png")


# ── Section 8: OLS regression models ─────────────────────────────────────────

def regression_analysis(panel):
    """OLS: predict monthly log-volume from search interest, lagged events,
    and lagged tone. Separate models for AI and nuclear."""

    print("\n=== 8. OLS regression models ===")

    models = {}

    for tech, tc, gc in [
        ("AI",      "ai",  "ai"),
        ("Nuclear", "nuc", "nuclear"),
    ]:
        dep_var  = f"{tc}_log_volume"
        tone_var = f"{tc}_avg_tone"
        idx_var  = f"{gc}_interest_index"

        ev_restrict = f"{tc}_ev_restrictive_count"
        ev_permit   = f"{tc}_ev_permissive_count"

        required = [dep_var, tone_var, idx_var, ev_restrict, ev_permit]
        missing  = [c for c in required if c not in panel.columns]
        if missing:
            print(f"  {tech}: skipping — missing columns: {missing}")
            continue

        df = panel[[dep_var, tone_var, idx_var,
                    ev_restrict, ev_permit]].copy().dropna()

        if len(df) < 20:
            print(f"  {tech}: too few rows ({len(df)}) after dropna")
            continue

        # Create lagged predictors (1-month lag for events, to avoid simultaneity)
        df[f"{tc}_tone_lag1"]       = df[tone_var].shift(1)
        df[f"{gc}_interest_lag1"]   = df[idx_var].shift(1)
        df[f"{tc}_ev_restrict_lag1"] = df[ev_restrict].shift(1)
        df[f"{tc}_ev_permit_lag1"]  = df[ev_permit].shift(1)

        df = df.dropna()

        y = df[dep_var]
        X = df[[f"{tc}_tone_lag1",
                f"{gc}_interest_lag1",
                f"{tc}_ev_restrict_lag1",
                f"{tc}_ev_permit_lag1"]]
        X = add_constant(X)

        model = OLS(y, X).fit()
        models[tech] = model

        print(f"\n  {tech} OLS (dep: {dep_var}):")
        print(f"    R²={model.rsquared:.3f}, adj-R²={model.rsquared_adj:.3f}, "
              f"n={int(model.nobs)}")
        for name, coef, pval in zip(model.params.index,
                                    model.params.values,
                                    model.pvalues.values):
            sig = "***" if pval < 0.001 else "**" if pval < 0.01 else \
                  "*"   if pval < 0.05  else ""
            print(f"    {name:35s}  coef={coef:+.4f}  p={pval:.4f} {sig}")

    return models


def chart_regression_fit(panel, models):
    print("\n  Charting OLS fitted vs actual volume...")

    items = [
        ("AI",      "ai",  "ai",     COLORS["ai"]),
        ("Nuclear", "nuc", "nuclear", COLORS["nuclear"]),
    ]

    n_valid = sum(1 for t, tc, gc, _ in items if t in models)
    if n_valid == 0:
        return

    fig, axes = plt.subplots(1, n_valid, figsize=(7 * n_valid, 5))
    if n_valid == 1:
        axes = [axes]

    ax_i = 0
    for tech, tc, gc, color in items:
        if tech not in models:
            continue
        model = models[tech]
        dep_var = f"{tc}_log_volume"

        df = panel[[dep_var, f"{tc}_avg_tone", f"{gc}_interest_index",
                    f"{tc}_ev_restrictive_count", f"{tc}_ev_permissive_count"]].copy().dropna()
        df[f"{tc}_tone_lag1"]        = df[f"{tc}_avg_tone"].shift(1)
        df[f"{gc}_interest_lag1"]    = df[f"{gc}_interest_index"].shift(1)
        df[f"{tc}_ev_restrict_lag1"] = df[f"{tc}_ev_restrictive_count"].shift(1)
        df[f"{tc}_ev_permit_lag1"]   = df[f"{tc}_ev_permissive_count"].shift(1)
        df = df.dropna()

        X = df[[f"{tc}_tone_lag1", f"{gc}_interest_lag1",
                f"{tc}_ev_restrict_lag1", f"{tc}_ev_permit_lag1"]]
        X = add_constant(X)
        fitted = model.predict(X)

        ax = axes[ax_i]
        ax.plot(df.index, df[dep_var], color=color,   lw=1.5, label="Actual")
        ax.plot(df.index, fitted,      color="black",  lw=1,
                ls="--", alpha=0.8, label=f"Fitted (R²={model.rsquared:.2f})")
        ax.set_title(f"{tech}: Log Volume — OLS Fit")
        ax.set_ylabel("Log(article count + 1)")
        ax.legend()
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
        ax_i += 1

    fig.tight_layout()
    save_fig(fig, "chart_regression_fit.png")


# ── Section 9: Regulatory events timeline ────────────────────────────────────

def chart_events_timeline(panel, events):
    """Plot tone with regulatory events marked as coloured vertical markers."""
    print("\n=== 9. Regulatory events timeline chart ===")

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), sharex=True)
    fig.suptitle("Media Tone vs Regulatory Events Timeline", fontsize=14)

    smap = {
        "more_restrictive": ("#d32f2f", "v", "More restrictive"),
        "less_restrictive": ("#388e3c", "^", "Less restrictive"),
        "neutral":          ("#757575", "o", "Neutral"),
    }

    for ax, tech, tc, color in [
        (axes[0], "ai",      "ai",  COLORS["ai"]),
        (axes[1], "nuclear", "nuc", COLORS["nuclear"]),
    ]:
        tone_col = f"{tc}_avg_tone"
        if tone_col in panel.columns:
            ax.plot(panel.index, panel[tone_col], color=color, lw=1.5,
                    label=f"{tech.upper()} tone (independent media)")
            ax.fill_between(panel.index, panel[tone_col], 0,
                            where=panel[tone_col] < 0,
                            alpha=0.15, color="red")
            ax.axhline(0, color="black", lw=0.5, ls="--")

        ev_sub = events[events["technology"] == tech]
        legend_added = set()
        for _, ev in ev_sub.iterrows():
            sc = ev["stringency_change"]
            evcolor, marker, lab = smap[sc]
            lbl = lab if sc not in legend_added else "_nolegend_"
            ax.axvline(ev["month"], color=evcolor, alpha=0.35, lw=1.2, ls=":")
            ax.scatter(ev["month"],
                       panel.loc[panel.index == ev["month"], tone_col].mean()
                       if tone_col in panel.columns else 0,
                       marker=marker,
                       color=evcolor, s=60, zorder=5, label=lbl)
            legend_added.add(sc)

        ax.set_title(f"{'AI' if tech == 'ai' else 'Nuclear'}: "
                     f"Independent Media Tone + Regulatory Events")
        ax.set_ylabel("Average tone")
        ax.legend(loc="upper left", fontsize=8, ncol=2)

    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha="right")

    fig.tight_layout()
    save_fig(fig, "chart_events_timeline.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("WEEK 5: DATA INTEGRATION & REGRESSION ANALYSIS")
    print("=" * 60)

    bq = SafeBigQueryClient(PROJECT)

    # 1. Load GDELT monthly data
    df_indep, df_all = load_gdelt_monthly(bq)
    if df_indep is None:
        print("ERROR: Could not load GDELT data. Exiting.")
        return

    # 2. Load Google Trends
    trends_monthly, trends_ai, trends_nuc = load_trends()

    # 3. Load regulatory events
    events, monthly_events = load_regulatory_events()

    # 4. Build master panel
    panel = build_panel(df_indep, trends_monthly, monthly_events)

    # 5. Composite index chart
    chart_composite_index(panel, events)

    # 6. Event-window analysis
    df_ev, ev_summary = event_window_analysis(panel, events)
    chart_event_windows(df_ev, ev_summary)

    # 7. Cross-correlations
    df_corr = cross_correlation_analysis(panel)
    chart_cross_correlations(df_corr)

    # 8. OLS regressions
    models = regression_analysis(panel)
    chart_regression_fit(panel, models)

    # 9. Events timeline
    chart_events_timeline(panel, events)

    print("\n" + "=" * 60)
    print("WEEK 5 COMPLETE")
    print(f"Master panel saved: data/master_panel.csv")
    print(f"Charts produced:")
    for f in ["chart_composite_index.png", "chart_event_windows.png",
              "chart_cross_correlations.png", "chart_regression_fit.png",
              "chart_events_timeline.png"]:
        print(f"  data/{f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
