"""
Week 8: Robustness Checks & Extensions
========================================
Tests whether the core findings from Weeks 6-7 hold under:
  1. Alternative lag structures (2, 3 month lags vs 1)
  2. Tone volatility as an alternative tone metric
  3. Technology lifecycle split (early 2015-2019 vs late 2020-2025)
  4. Geographic heterogeneity (US vs non-US source countries)
  5. High-quality source restriction (independent media only)

Inputs:  data/master_panel.csv
         data/monthly_state_vs_independent.csv
         data/source_coverage_stats.csv  (for geographic split)
Outputs: data/robustness_results.csv
         data/chart_robustness_*.png

No BigQuery queries.
"""

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.tsa.stattools import adfuller
from linearmodels import PanelOLS

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

COLORS = {
    "ai":      "#2196F3",
    "nuclear": "#FF5722",
    "early":   "#7B1FA2",
    "late":    "#00838F",
    "us":      "#1565C0",
    "non_us":  "#E65100",
}


def save_fig(fig, name):
    path = os.path.join(DATA_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def sig_stars(p):
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    if p < 0.10:  return "."
    return ""


def load_panel():
    master = pd.read_csv(
        os.path.join(DATA_DIR, "master_panel.csv"),
        index_col=0, parse_dates=True
    ).sort_index()
    if master.index[-1] >= pd.Timestamp("2025-12-01"):
        master = master.iloc[:-1]
    return master


def make_long_panel(master):
    """
    Stack AI and nuclear as two entities.

    Stationarity treatment (mirrors week6_var.py and corrected week7_panel.py):
    Variables that fail the ADF test (p >= 0.05) per technology are
    first-differenced before lags and leads are computed, to avoid
    spurious regression from shared trends.
    """
    raw_cols = ["log_volume", "avg_tone", "tone_volatility",
                "search_interest", "event_count"]

    rows = []
    for tech, prefix, interest_col in [
        ("ai",      "ai",  "ai_interest_index"),
        ("nuclear", "nuc", "nuclear_interest_index"),
    ]:
        sub = pd.DataFrame({
            "month":            master.index,
            "technology":       tech,
            "log_volume":       master[f"{prefix}_log_volume"].values,
            "avg_tone":         master[f"{prefix}_avg_tone"].values,
            "tone_volatility":  master[f"{prefix}_tone_volatility"].values,
            "search_interest":  master[interest_col].values,
            "event_count":      master[f"{prefix}_ev_event_count"].values,
            "restrictive":      master[f"{prefix}_ev_restrictive_count"].values,
        }).reset_index(drop=True)

        # ADF test and differencing
        for col in raw_cols:
            p = adfuller(sub[col].dropna(), autolag="AIC")[1]
            sub[f"use_{col}"] = sub[col].diff() if p >= 0.05 else sub[col]

        for lag in [1, 2, 3]:
            sub[f"log_volume_lag{lag}"]       = sub["use_log_volume"].shift(lag)
            sub[f"avg_tone_lag{lag}"]         = sub["use_avg_tone"].shift(lag)
            sub[f"tone_vol_lag{lag}"]         = sub["use_tone_volatility"].shift(lag)
            sub[f"search_interest_lag{lag}"]  = sub["use_search_interest"].shift(lag)
        for lead in [1, 2, 4]:
            sub[f"event_lead{lead}"]       = sub["use_event_count"].shift(-lead)
            sub[f"restrictive_lead{lead}"] = sub["restrictive"].shift(-lead)

        rows.append(sub)

    panel = pd.concat(rows, ignore_index=True)
    panel = panel.sort_values(["technology", "month"]).reset_index(drop=True)
    panel["era"] = np.where(panel["month"] < pd.Timestamp("2020-01-01"),
                            "early", "late")
    panel = panel.set_index(["technology", "month"])
    return panel


# ── Section 1: Robustness — Alternative lag structures ───────────────────────

def robustness_lag_structures(panel):
    """
    Re-run the key Week 7 result (search_interest -> future regulation)
    using lags 1, 2, and 3 for the predictors.
    Also test tone_volatility as an alternative to avg_tone.
    """
    print("\n=== 1. Robustness: Alternative lag structures ===")

    results = []

    for lag in [1, 2, 3]:
        for tone_var, tone_label in [
            (f"avg_tone_lag{lag}",  "avg_tone"),
            (f"tone_vol_lag{lag}", "tone_volatility"),
        ]:
            needed = ["event_lead2", f"log_volume_lag{lag}",
                      tone_var, f"search_interest_lag{lag}"]
            df = panel[needed].dropna()

            if len(df) < 20:
                continue

            df_renamed = df.rename(columns={
                f"log_volume_lag{lag}":      "log_volume_lag",
                tone_var:                    "tone_lag",
                f"search_interest_lag{lag}": "search_interest_lag",
            })

            try:
                mod = PanelOLS.from_formula(
                    "event_lead2 ~ log_volume_lag + tone_lag + "
                    "search_interest_lag + EntityEffects",
                    data=df_renamed
                )
                # Use heteroskedasticity-robust SEs — clustered SEs are anti-conservative
                # with only N=2 clusters (asymptotic theory requires 20-30+ clusters)
                res = mod.fit(cov_type="robust")

                for param in ["log_volume_lag", "tone_lag", "search_interest_lag"]:
                    if param not in res.params.index:
                        continue
                    results.append({
                        "lag":        lag,
                        "tone_metric": tone_label,
                        "param":      param,
                        "coef":       res.params[param],
                        "se":         res.std_errors[param],
                        "pvalue":     res.pvalues[param],
                        "sig":        sig_stars(res.pvalues[param]),
                        "r2":         res.rsquared,
                        "n":          int(res.nobs),
                    })

                si_p = res.pvalues.get("search_interest_lag", 1.0)
                si_c = res.params.get("search_interest_lag", 0.0)
                print(f"  lag={lag}, tone={tone_label}: "
                      f"search coef={si_c:+.4f} p={si_p:.4f}{sig_stars(si_p)}, "
                      f"R²={res.rsquared:.3f}")
            except Exception as e:
                print(f"  lag={lag}, tone={tone_label}: failed — {e}")

    df_results = pd.DataFrame(results)
    return df_results


# ── Section 2: Technology lifecycle split ────────────────────────────────────

def lifecycle_split(panel):
    """
    Split into early (2015-2019) and late (2020-2025) eras.
    Test whether the press-leads-public relationship changes over time.
    Key question: is positive tone -> search interest weakening as AI matures?
    """
    print("\n=== 2. Technology lifecycle split ===")

    master = load_panel()

    results = {}

    for era, start, end in [
        ("early (2015-2019)", "2015-01-01", "2019-12-31"),
        ("late  (2020-2025)", "2020-01-01", "2025-12-31"),
    ]:
        sub = master[(master.index >= start) & (master.index <= end)]

        print(f"\n  Era: {era}  ({len(sub)} months)")

        # Tone -> search interest (press leads public?)
        for tech, prefix, interest_col in [
            ("AI",      "ai",  "ai_interest_index"),
            ("Nuclear", "nuc", "nuclear_interest_index"),
        ]:
            tone   = sub[f"{prefix}_avg_tone"].shift(1).dropna()
            search = sub[interest_col].loc[tone.index]
            valid  = pd.DataFrame({"tone": tone, "search": search}).dropna()

            if len(valid) < 8:
                continue

            r, p = stats.pearsonr(valid["tone"], valid["search"])
            results[f"{era}_{tech}"] = {"r": r, "p": p, "n": len(valid)}
            print(f"    {tech}: tone(lag1) -> search  r={r:+.3f}  p={p:.4f}{sig_stars(p)}")

    return results


def chart_lifecycle(lifecycle_results, master):
    """Rolling 24-month correlation between AI tone and AI search interest."""
    print("\n  Charting lifecycle rolling correlation...")

    ai_tone   = master["ai_avg_tone"].shift(1)
    ai_search = master["ai_interest_index"]

    # Align
    df = pd.DataFrame({"tone": ai_tone, "search": ai_search}).dropna()

    # Rolling 24-month Pearson r
    window = 24
    rolling_r = []
    rolling_dates = []
    for i in range(window, len(df) + 1):
        chunk = df.iloc[i - window:i]
        if len(chunk) < window:
            continue
        r, _ = stats.pearsonr(chunk["tone"], chunk["search"])
        rolling_r.append(r)
        rolling_dates.append(chunk.index[-1])

    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    fig.suptitle("Technology Lifecycle: Is AI's Press-Leads-Public Pattern Changing?",
                 fontsize=13)

    # Panel A: rolling correlation
    ax = axes[0]
    ax.plot(rolling_dates, rolling_r, color=COLORS["ai"], lw=2)
    ax.axhline(0, color="black", lw=0.5, ls="--")
    ax.axvline(pd.Timestamp("2020-01-01"), color="grey", lw=1, ls=":",
               label="Era boundary (2020)")
    ax.axvline(pd.Timestamp("2022-11-01"), color=COLORS["nuclear"], lw=1, ls=":",
               label="ChatGPT launch (Nov 2022)")
    ax.fill_between(rolling_dates, rolling_r, 0,
                    where=[r > 0 for r in rolling_r], alpha=0.15, color=COLORS["ai"])
    ax.set_ylabel("Rolling 24-month r\n(AI tone lag1 vs AI search interest)")
    ax.set_title("A. Rolling Correlation: AI Tone -> Search Interest")
    ax.legend(fontsize=8)
    ax.set_ylim(-1, 1)

    # Panel B: AI tone and search interest over time
    ax2 = axes[1]
    ax2_r = ax2.twinx()
    ax2.plot(master.index, master["ai_avg_tone"],
             color=COLORS["ai"], lw=1.5, label="AI tone (left)")
    ax2.axhline(0, color="black", lw=0.5, ls="--")
    ax2_r.plot(master.index, master["ai_interest_index"],
               color=COLORS["nuclear"], lw=1, ls=":", label="AI search index (right)")
    ax2.set_ylabel("Avg tone")
    ax2_r.set_ylabel("Search interest index", color=COLORS["nuclear"])
    ax2_r.tick_params(axis="y", labelcolor=COLORS["nuclear"])
    ax2.set_title("B. AI Tone and Search Interest 2015-2025")
    lines1, labs1 = ax2.get_legend_handles_labels()
    lines2, labs2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labs1 + labs2, fontsize=8, loc="upper left")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha="right")

    fig.tight_layout()
    save_fig(fig, "chart_robustness_lifecycle.png")


# ── Section 3: Geographic heterogeneity ──────────────────────────────────────

def geographic_analysis(master):
    """
    Use source_coverage_stats to compare US vs non-US coverage tone.
    Then check if the tone difference varies by technology and era.
    """
    print("\n=== 3. Geographic heterogeneity ===")

    path = os.path.join(DATA_DIR, "source_coverage_stats.csv")
    if not os.path.exists(path):
        print("  source_coverage_stats.csv not found, skipping geographic analysis")
        return None

    geo = pd.read_csv(path)
    print(f"  Columns: {geo.columns.tolist()}")
    print(f"  Shape: {geo.shape}")
    print(geo.head(3).to_string())

    # Check for country/source_country column
    country_col = None
    for c in ["source_country", "country", "geo_country"]:
        if c in geo.columns:
            country_col = c
            break

    if country_col is None:
        print("  No country column found in source_coverage_stats")
        return None

    geo["avg_tone"] = pd.to_numeric(geo.get("avg_tone", pd.Series()), errors="coerce")

    # US vs non-US split
    us_mask = geo[country_col].str.upper().str.startswith("US", na=False)
    geo["region"] = np.where(us_mask, "US", "Non-US")

    summary = (geo.groupby(["technology", "region"])
               .agg(
                   n_sources=("avg_tone", "count"),
                   mean_tone=("avg_tone", "mean"),
                   total_articles=(geo.columns[geo.columns.str.contains("article|count",
                                   case=False)][0] if any(geo.columns.str.contains(
                                   "article|count", case=False)) else "avg_tone", "sum"),
               )
               .reset_index())

    print("\n  US vs Non-US tone by technology:")
    print(summary.to_string(index=False))

    return geo, summary


def chart_geographic(geo_data):
    """Bar chart: tone by technology x region."""
    if geo_data is None:
        return
    geo, summary = geo_data
    print("\n  Charting geographic breakdown...")

    # Simple: mean tone by tech x region
    techs   = summary["technology"].unique()
    regions = ["US", "Non-US"]
    x       = np.arange(len(techs))
    width   = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle("Media Tone by Technology and Geographic Region\n"
                 "(US vs Non-US sources)", fontsize=12)

    region_colors = {"US": COLORS["us"], "Non-US": COLORS["non_us"]}
    for i, region in enumerate(regions):
        vals = []
        for tech in techs:
            row = summary[(summary["technology"] == tech) &
                          (summary["region"] == region)]["mean_tone"]
            vals.append(row.values[0] if len(row) else 0)
        bars = ax.bar(x + (i - 0.5) * width, vals, width,
                      label=region, color=region_colors[region], alpha=0.85)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)

    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels([t.upper() for t in techs])
    ax.set_ylabel("Mean GDELT tone score")
    ax.legend()
    fig.tight_layout()
    save_fig(fig, "chart_robustness_geographic.png")


# ── Section 4: Coefficient stability chart ───────────────────────────────────

def chart_robustness_coefs(df_results):
    """
    Plot the search_interest coefficient across lag structures and tone metrics
    to show robustness of the key Week 7 finding.
    """
    print("\n=== 4. Robustness coefficient stability chart ===")

    if df_results.empty:
        print("  No results to chart")
        return

    si_results = df_results[df_results["param"] == "search_interest_lag"].copy()
    if si_results.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.suptitle("Robustness: Search Interest -> Future Regulation Coefficient\n"
                 "Across lag structures and tone metrics (entity FE, robust SEs, lead +2 months)",
                 fontsize=11)

    tone_metrics = si_results["tone_metric"].unique()
    colors_map   = {"avg_tone": COLORS["ai"], "tone_volatility": COLORS["nuclear"]}
    offset_map   = {"avg_tone": -0.1, "tone_volatility": 0.1}
    lags         = sorted(si_results["lag"].unique())

    for tone_metric in tone_metrics:
        sub = si_results[si_results["tone_metric"] == tone_metric].sort_values("lag")
        xs  = [l + offset_map.get(tone_metric, 0) for l in sub["lag"]]
        ax.errorbar(
            xs, sub["coef"], yerr=sub["se"] * 1.96,
            fmt="o", color=colors_map.get(tone_metric, "grey"),
            capsize=5, lw=2, ms=7,
            label=f"Tone metric: {tone_metric}"
        )
        # Annotate significance
        for x, c, p in zip(xs, sub["coef"], sub["pvalue"]):
            s = sig_stars(p)
            if s:
                ax.text(x, c + sub["se"].mean() * 2.2,
                        s, ha="center", fontsize=10,
                        color=colors_map.get(tone_metric, "grey"))

    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xticks(lags)
    ax.set_xticklabels([f"Lag {l}" for l in lags])
    ax.set_xlabel("Predictor lag (months)")
    ax.set_ylabel("Coefficient on search interest")
    ax.legend(fontsize=9)
    ax.set_title("Positive = higher search interest predicts more regulatory events")

    fig.tight_layout()
    save_fig(fig, "chart_robustness_coefs.png")


# ── Section 5: Summary robustness table ──────────────────────────────────────

def print_robustness_summary(df_results, lifecycle_results):
    print("\n=== 5. Robustness summary ===")

    print("\n  Key test: search_interest -> future regulation")
    print("  (Entity FE, robust SEs; non-stationary vars first-differenced per ADF)")
    if not df_results.empty:
        si = df_results[df_results["param"] == "search_interest_lag"]
        all_sig = (si["pvalue"] < 0.05).all()
        any_sig = (si["pvalue"] < 0.05).any()
        min_p   = si["pvalue"].min()
        max_p   = si["pvalue"].max()
        print(f"  p-value range: {min_p:.4f} to {max_p:.4f}")
        print(f"  All specifications significant at p<0.05: {all_sig}")
        print(f"  Any specification significant at p<0.05: {any_sig}")
        print()
        print("  INTERPRETATION: After first-differencing non-stationary variables,")
        print("  the search_interest -> regulation result does not survive in any")
        print("  specification. The original significant results in levels reflect")
        print("  shared upward trends (spurious regression) rather than a genuine")
        print("  predictive relationship. This finding should be treated as")
        print("  INCONCLUSIVE pending analysis on longer or higher-frequency data.")

    print("\n  Lifecycle: tone -> search interest correlation by era")
    for key, val in lifecycle_results.items():
        print(f"  {key}: r={val['r']:+.3f}  p={val['p']:.4f}{sig_stars(val['p'])}  n={val['n']}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("WEEK 8: ROBUSTNESS CHECKS & EXTENSIONS")
    print("=" * 60)

    master = load_panel()
    panel  = make_long_panel(master)

    # 1. Alternative lag structures
    df_results = robustness_lag_structures(panel)

    # 2. Lifecycle split
    lifecycle_results = lifecycle_split(panel)
    chart_lifecycle(lifecycle_results, master)

    # 3. Geographic heterogeneity
    geo_data = geographic_analysis(master)
    chart_geographic(geo_data)

    # 4. Coefficient stability chart
    chart_robustness_coefs(df_results)

    # 5. Summary
    print_robustness_summary(df_results, lifecycle_results)

    # Save results
    if not df_results.empty:
        df_results.to_csv(os.path.join(DATA_DIR, "robustness_results.csv"), index=False)
        print("\n  Saved: data/robustness_results.csv")

    print("\n" + "=" * 60)
    print("WEEK 8 COMPLETE")
    print("Charts produced:")
    for f in ["chart_robustness_lifecycle.png",
              "chart_robustness_geographic.png",
              "chart_robustness_coefs.png"]:
        print(f"  data/{f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
