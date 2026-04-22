"""
Week 6: Advanced Time Series Modeling
======================================
Vector Autoregression (VAR) models, Granger causality tests, and
Impulse Response Functions (IRFs) using the master panel built in Week 5.

Inputs:  data/master_panel.csv
Outputs: data/chart_var_granger_*.png
         data/chart_irf_*.png
         data/granger_results.csv
         data/var_summary.txt

All modeling done locally — no BigQuery queries needed.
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
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests, adfuller
from statsmodels.stats.stattools import durbin_watson

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

COLORS = {
    "ai":      "#2196F3",
    "nuclear": "#FF5722",
    "neutral": "#9E9E9E",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def save_fig(fig, name):
    path = os.path.join(DATA_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def adf_test(series, name):
    """Augmented Dickey-Fuller stationarity test."""
    clean = series.dropna()
    if len(clean) < 10:
        return None, None
    result = adfuller(clean, autolag="AIC")
    pval = result[1]
    stationary = pval < 0.05
    status = "stationary" if stationary else "NON-stationary"
    print(f"    {name:35s}  ADF p={pval:.4f}  ({status})")
    return pval, stationary


# ── Section 1: Load and prepare the master panel ──────────────────────────────

def load_panel():
    print("\n=== 1. Loading master panel ===")
    path = os.path.join(DATA_DIR, "master_panel.csv")
    panel = pd.read_csv(path, index_col=0, parse_dates=True)
    panel = panel.sort_index()

    # Drop the final month if it's December 2025 (likely incomplete data)
    if panel.index[-1] >= pd.Timestamp("2025-12-01"):
        panel = panel.iloc[:-1]

    print(f"  {len(panel)} months, {len(panel.columns)} columns")
    print(f"  Range: {panel.index[0].date()} to {panel.index[-1].date()}")
    return panel


# ── Section 2: Build VAR-ready datasets ──────────────────────────────────────

def build_var_datasets(panel):
    """
    For VAR we need stationary, complete series.
    We build two separate 4-variable systems:
      - AI system:      ai_log_volume, ai_avg_tone, ai_interest_index, ai_ev_event_count
      - Nuclear system: nuc_log_volume, nuc_avg_tone, nuclear_interest_index, nuc_ev_event_count

    Also a cross-system with both volume series + both interest indices.
    """
    print("\n=== 2. Preparing VAR datasets & stationarity tests ===")

    datasets = {}

    for tech, prefix, interest_col, label in [
        ("ai",      "ai",  "ai_interest_index",      "AI"),
        ("nuclear", "nuc", "nuclear_interest_index",  "Nuclear"),
    ]:
        vol_col    = f"{prefix}_log_volume"
        tone_col   = f"{prefix}_avg_tone"
        ev_col     = f"{prefix}_ev_event_count"

        needed = [vol_col, tone_col, interest_col, ev_col]
        missing = [c for c in needed if c not in panel.columns]
        if missing:
            print(f"  {label}: missing {missing}, skipping")
            continue

        df = panel[needed].copy()
        df.columns = ["log_volume", "tone", "search_interest", "event_count"]
        df = df.dropna()

        print(f"\n  {label} system ({len(df)} months):")
        print("  Stationarity (ADF test, H0=unit root):")

        stationarity = {}
        for col in df.columns:
            pval, is_stat = adf_test(df[col], col)
            stationarity[col] = is_stat

        # First-difference any non-stationary series
        needs_diff = [c for c, s in stationarity.items() if s is False]
        if needs_diff:
            print(f"  First-differencing: {needs_diff}")
            df_model = df.copy()
            for col in needs_diff:
                df_model[col] = df_model[col].diff()
            df_model = df_model.dropna()
            differenced = needs_diff
        else:
            df_model = df.copy()
            differenced = []

        datasets[tech] = {
            "label":       label,
            "df_raw":      df,
            "df_model":    df_model,
            "differenced": differenced,
            "prefix":      prefix,
            "interest_col": interest_col,
        }

    return datasets


# ── Section 3: VAR model selection and fitting ────────────────────────────────

def fit_var(dataset):
    """Select lag order by AIC and fit VAR."""
    label      = dataset["label"]
    df_model   = dataset["df_model"]

    print(f"\n  Fitting VAR for {label}...")

    model = VAR(df_model)

    # Select lag order using BIC (more conservative than AIC in small samples).
    # AIC over-selects lags with T~130, producing parameter-to-observation ratios
    # that exceed the rule-of-thumb of 0.10. BIC selects lag 2 for the AI system,
    # which gives params/obs = 25/128 = 0.20 — still heavy but substantially
    # better than AIC's lag 8 (params/obs = 0.65).
    lag_result = model.select_order(maxlags=8)
    best_lag   = lag_result.bic
    if best_lag == 0:
        best_lag = 1
    aic_lag = lag_result.aic
    print(f"  BIC-selected lag order: {best_lag}  (AIC would select: {aic_lag})")

    fitted = model.fit(best_lag)
    dataset["fitted"]    = fitted
    dataset["best_lag"]  = best_lag

    # Print R² for each equation (computed from resid vs actual)
    for col in df_model.columns:
        y_actual = df_model[col].values[best_lag:]
        y_fitted = fitted.fittedvalues[col].values
        ss_res = np.sum((y_actual - y_fitted) ** 2)
        ss_tot = np.sum((y_actual - y_actual.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
        print(f"    eq({col}): R²={r2:.3f}")

    return fitted


# ── Section 4: Granger causality tests ───────────────────────────────────────

def run_granger(dataset):
    """
    Run pairwise Granger causality using VARResults.test_causality().
    This uses the joint F-test within the fitted VAR system.
    """
    label    = dataset["label"]
    df_model = dataset["df_model"]
    fitted   = dataset.get("fitted")
    best_lag = dataset.get("best_lag", 2)

    if fitted is None:
        return []

    print(f"\n  Granger causality — {label} system:")

    cols    = list(df_model.columns)
    results = []

    for caused in cols:
        for causing in cols:
            if caused == causing:
                continue
            try:
                tc   = fitted.test_causality(caused, causing, kind="f")
                pval = tc.pvalue
                sig  = "***" if pval < 0.001 else "**" if pval < 0.01 else \
                       "*"   if pval < 0.05  else ""
                results.append({
                    "technology": label,
                    "causing":    causing,
                    "caused":     caused,
                    "min_p":      pval,
                    "sig":        sig,
                    "best_lag":   best_lag,
                })
                if pval < 0.1:
                    print(f"    {causing:20s} -> {caused:20s}  p={pval:.4f} {sig}")
                elif causing == "event_count" and caused == "search_interest":
                    # Always print the feedback-loop test for transparency
                    print(f"    {causing:20s} -> {caused:20s}  p={pval:.4f} (not significant at BIC lag)")
            except Exception as e:
                pass

    return results


def chart_granger_heatmap(all_granger, tech, label, color):
    """Heatmap of Granger p-values for one technology system."""
    rows = [r for r in all_granger if r["technology"] == label]
    if not rows:
        return

    df = pd.DataFrame(rows)
    cols = ["log_volume", "tone", "search_interest", "event_count"]
    nice = {"log_volume": "Log Volume", "tone": "Tone",
            "search_interest": "Search Interest", "event_count": "Event Count"}

    matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for _, row in df.iterrows():
        matrix.loc[row["caused"], row["causing"]] = row["min_p"]

    # Diagonal = NaN (self-causation not tested)
    for c in cols:
        matrix.loc[c, c] = np.nan

    fig, ax = plt.subplots(figsize=(7, 6))
    vals = matrix.values.astype(float)

    # Use a diverging colormap: green (significant) -> red (not significant)
    cmap = plt.cm.RdYlGn_r
    im = ax.imshow(vals, cmap=cmap, vmin=0, vmax=0.2, aspect="auto")

    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels([nice.get(c, c) for c in cols], rotation=30, ha="right")
    ax.set_yticklabels([nice.get(c, c) for c in cols])
    ax.set_xlabel("Causing variable (X)")
    ax.set_ylabel("Caused variable (Y)")
    ax.set_title(f"{label}: Granger Causality p-values\n"
                 f"(green = X Granger-causes Y, row = caused, col = causing)")

    for i in range(len(cols)):
        for j in range(len(cols)):
            v = matrix.iloc[i, j]
            if not np.isnan(v):
                sig = "***" if v < 0.001 else "**" if v < 0.01 else \
                      "*"   if v < 0.05  else  ""
                ax.text(j, i, f"{v:.3f}{sig}", ha="center", va="center",
                        fontsize=9, color="white" if v < 0.05 else "black")

    plt.colorbar(im, ax=ax, label="p-value")
    fig.tight_layout()
    save_fig(fig, f"chart_granger_{tech}.png")


# ── Section 5: Impulse Response Functions ─────────────────────────────────────

def chart_irf(dataset):
    """
    Plot IRFs: how does a 1-SD shock to each variable propagate
    over 12 months to the other variables?
    """
    label  = dataset["label"]
    fitted = dataset.get("fitted")
    if fitted is None:
        return

    tech = dataset["prefix"]

    print(f"\n  IRF chart for {label}...")

    cols      = list(dataset["df_model"].columns)
    nice      = {"log_volume": "Log Volume", "tone": "Tone",
                 "search_interest": "Search Interest", "event_count": "Event Count"}
    n_periods = 12

    try:
        irf = fitted.irf(n_periods)
    except Exception as e:
        print(f"  IRF failed: {e}")
        return

    n_vars = len(cols)
    fig, axes = plt.subplots(n_vars, n_vars,
                             figsize=(4 * n_vars, 3.5 * n_vars),
                             sharex=True)
    fig.suptitle(f"{label}: Impulse Response Functions\n"
                 f"(rows = response variable, cols = impulse shock)",
                 fontsize=13)

    impulse_color = COLORS.get("ai" if tech == "ai" else "nuclear", "#333")

    for i, response in enumerate(cols):
        for j, impulse in enumerate(cols):
            ax = axes[i][j]
            try:
                # irf.irfs shape: (periods+1, n_eq, n_eq)
                # index: [period, response_eq, impulse_eq]
                response_idx = cols.index(response)
                impulse_idx  = cols.index(impulse)
                y = irf.irfs[:, response_idx, impulse_idx]
                x = np.arange(len(y))

                ax.plot(x, y, color=impulse_color, lw=1.5)
                ax.axhline(0, color="black", lw=0.5, ls="--")
                ax.fill_between(x, y, 0,
                                where=(y > 0), alpha=0.15, color=impulse_color)
                ax.fill_between(x, y, 0,
                                where=(y < 0), alpha=0.15, color="red")

                # Add confidence bands if available
                try:
                    lower = irf.ci[:, 0, response_idx, impulse_idx]
                    upper = irf.ci[:, 1, response_idx, impulse_idx]
                    ax.fill_between(x, lower, upper, alpha=0.1, color=impulse_color)
                except Exception:
                    pass

            except Exception:
                pass

            if i == 0:
                ax.set_title(f"Shock: {nice.get(impulse, impulse)}", fontsize=8)
            if j == 0:
                ax.set_ylabel(nice.get(response, response), fontsize=8)
            ax.tick_params(labelsize=7)

    fig.tight_layout()
    save_fig(fig, f"chart_irf_{tech}.png")


# ── Section 6: Cross-system VAR (AI volume vs Nuclear volume) ─────────────────

def cross_system_var(panel):
    """
    A 4-variable VAR joining AI and Nuclear:
      ai_log_volume, nuc_log_volume, ai_interest_index, nuclear_interest_index
    Tests whether nuclear search interest Granger-causes AI coverage and vice versa.
    """
    print("\n=== 6. Cross-system VAR (AI vs Nuclear) ===")

    needed = ["ai_log_volume", "nuc_log_volume",
              "ai_interest_index", "nuclear_interest_index"]
    missing = [c for c in needed if c not in panel.columns]
    if missing:
        print(f"  Missing: {missing}. Skipping.")
        return None, []

    df = panel[needed].dropna().copy()
    df.columns = ["ai_volume", "nuc_volume", "ai_search", "nuc_search"]

    print(f"  {len(df)} months available")
    print("  Stationarity:")
    for col in df.columns:
        adf_test(df[col], col)

    # First-difference non-stationary series
    df_diff = df.diff().dropna()

    model  = VAR(df_diff)
    lag_r  = model.select_order(maxlags=6)
    best   = max(lag_r.bic, 1)
    fitted = model.fit(best)
    print(f"  BIC lag: {best}")

    # Key Granger tests using the fitted VAR's test_causality
    cross_results = []
    for caused, causing in [
        ("ai_volume",  "nuc_volume"),
        ("nuc_volume", "ai_volume"),
        ("ai_volume",  "nuc_search"),
        ("nuc_volume", "ai_search"),
    ]:
        try:
            tc   = fitted.test_causality(caused, causing, kind="f")
            pval = tc.pvalue
            sig  = "***" if pval < 0.001 else "**" if pval < 0.01 else \
                   "*"   if pval < 0.05  else ""
            print(f"  {causing:15s} -> {caused:15s}  p={pval:.4f} {sig}")
            cross_results.append({
                "technology": "cross",
                "causing": causing, "caused": caused,
                "min_p": pval, "sig": sig, "best_lag": best,
            })
        except Exception as e:
            print(f"  Error ({causing} -> {caused}): {e}")

    return fitted, cross_results


# ── Section 7: Summary chart — key findings ───────────────────────────────────

def chart_summary(all_granger, datasets, panel):
    """
    A single summary figure with 3 panels:
      A. Granger causality network (significant paths only)
      B. IRF: shock to search_interest -> log_volume response (AI vs Nuclear)
      C. Tone and search interest over time, overlaid
    """
    print("\n=== 7. Summary chart ===")

    fig = plt.figure(figsize=(16, 12))
    fig.suptitle("Week 6 Summary: VAR Analysis of AI vs Nuclear Media Coverage",
                 fontsize=14)

    # ── Panel A: Granger significance table ──────────────────────────────────
    ax_a = fig.add_subplot(2, 2, 1)
    ax_a.set_title("A. Granger Causality — Significant Links (p < 0.10)")
    ax_a.axis("off")

    sig_rows = [r for r in all_granger if r["min_p"] < 0.10]
    if sig_rows:
        table_data = [[r["technology"], r["causing"], r["caused"],
                       f"{r['min_p']:.4f}", r["sig"]]
                      for r in sorted(sig_rows, key=lambda x: x["min_p"])]
        tbl = ax_a.table(
            cellText=table_data,
            colLabels=["System", "Causing", "Caused", "p-value", "Sig"],
            loc="center", cellLoc="center"
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1, 1.5)
        # Colour significant rows
        for (row, col), cell in tbl.get_celld().items():
            if row > 0 and table_data[row - 1][4] != "":
                cell.set_facecolor("#e8f5e9")
    else:
        ax_a.text(0.5, 0.5, "No significant Granger links found\n(p < 0.10)",
                  ha="center", va="center", transform=ax_a.transAxes, fontsize=11)

    # ── Panel B: IRF — search interest shock -> volume ─────────────────────
    ax_b = fig.add_subplot(2, 2, 2)
    ax_b.set_title("B. IRF: Shock to Search Interest -> Log Volume Response")
    ax_b.axhline(0, color="black", lw=0.5, ls="--")
    ax_b.set_xlabel("Months after shock")
    ax_b.set_ylabel("Response (log volume)")

    for tech, color in [("ai", COLORS["ai"]), ("nuclear", COLORS["nuclear"])]:
        ds = datasets.get(tech)
        if ds is None or "fitted" not in ds:
            continue
        fitted = ds["fitted"]
        cols   = list(ds["df_model"].columns)
        try:
            irf = fitted.irf(12)
            resp_idx    = cols.index("log_volume")
            impulse_idx = cols.index("search_interest")
            y = irf.irfs[:, resp_idx, impulse_idx]
            x = np.arange(len(y))
            label = ds["label"]
            ax_b.plot(x, y, color=color, lw=2, label=label)
            ax_b.fill_between(x, y, 0, alpha=0.12, color=color)
        except Exception:
            pass
    ax_b.legend()

    # ── Panel C: Tone + search over time ───────────────────────────────────
    ax_c = fig.add_subplot(2, 1, 2)
    ax_c.set_title("C. Tone vs Search Interest Over Time (independent media)")

    months = panel.index
    ax_c.axhline(0, color="black", lw=0.5, ls="--")

    if "ai_avg_tone" in panel.columns:
        ax_c.plot(months, panel["ai_avg_tone"],  color=COLORS["ai"],
                  lw=1.5, label="AI tone", alpha=0.8)
    if "nuc_avg_tone" in panel.columns:
        ax_c.plot(months, panel["nuc_avg_tone"], color=COLORS["nuclear"],
                  lw=1.5, label="Nuclear tone", alpha=0.8)

    ax2 = ax_c.twinx()
    if "ai_interest_index" in panel.columns:
        ax2.plot(months, panel["ai_interest_index"],      color=COLORS["ai"],
                 lw=1, ls=":", alpha=0.6, label="AI search")
    if "nuclear_interest_index" in panel.columns:
        ax2.plot(months, panel["nuclear_interest_index"], color=COLORS["nuclear"],
                 lw=1, ls=":", alpha=0.6, label="Nuclear search")
    ax2.set_ylabel("Search interest index (0-100)", color="grey")
    ax2.tick_params(axis="y", labelcolor="grey")

    ax_c.set_ylabel("Average tone")
    ax_c.xaxis.set_major_locator(mdates.YearLocator())
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.setp(ax_c.xaxis.get_majorticklabels(), rotation=45, ha="right")

    # Combined legend
    lines1, labels1 = ax_c.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax_c.legend(lines1 + lines2, labels1 + labels2, loc="upper left",
                ncol=2, fontsize=9)

    fig.tight_layout()
    save_fig(fig, "chart_week6_summary.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("WEEK 6: ADVANCED TIME SERIES MODELING")
    print("=" * 60)

    panel = load_panel()

    # Build VAR-ready datasets
    datasets = build_var_datasets(panel)

    # Fit VAR and run Granger causality for each technology system
    all_granger = []
    for tech, dataset in datasets.items():
        fit_var(dataset)
        granger_rows = run_granger(dataset)
        all_granger.extend(granger_rows)
        chart_granger_heatmap(all_granger, tech, dataset["label"],
                              COLORS.get(tech, "#333"))
        chart_irf(dataset)

    # Cross-system VAR
    _, cross_results = cross_system_var(panel)
    all_granger.extend(cross_results)

    # Save Granger results table
    if all_granger:
        df_g = pd.DataFrame(all_granger)
        df_g.to_csv(os.path.join(DATA_DIR, "granger_results.csv"), index=False)
        print(f"\n  Granger results saved: data/granger_results.csv")

    # Summary chart
    chart_summary(all_granger, datasets, panel)

    print("\n" + "=" * 60)
    print("WEEK 6 COMPLETE")
    print("Charts produced:")
    for f in ["chart_granger_ai.png", "chart_granger_nuclear.png",
              "chart_irf_ai.png", "chart_irf_nuclear.png",
              "chart_week6_summary.png"]:
        print(f"  data/{f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
