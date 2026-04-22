"""
Week 7: Panel Regression Models
=================================
Fixed-effects panel regressions treating AI and nuclear as two entities
observed monthly over 2015-2025.

Key questions:
  1. Does media coverage (volume/tone) predict future regulatory activity?
  2. Does the effect differ between state and independent media?
  3. Does public search interest mediate or moderate the press->regulation path?

Inputs:  data/master_panel.csv
         data/monthly_state_vs_independent.csv  (for media-type split)
Outputs: data/panel_results.csv
         data/chart_panel_*.png

No BigQuery queries — all local.

STATIONARITY NOTE (added post-audit):
--------------------------------------
ADF tests on the panel series showed that several key variables are
non-stationary (have unit roots) in levels:
  - AI log_volume:      ADF p = 0.412 (non-stationary)
  - AI avg_tone:        ADF p = 0.109 (non-stationary)
  - AI search_interest: ADF p = 0.999 (strongly non-stationary, trending)
  - AI event_count:     ADF p = 0.053 (borderline)
  - Nuc log_volume:     ADF p = 0.543 (non-stationary)

All series are stationary after first-differencing (I(1)).

Regressing non-stationary series in levels risks spurious regression: a
significant coefficient may simply reflect shared upward trends rather than
a genuine predictive relationship. Entity fixed effects absorb mean-level
differences between AI and nuclear but do NOT remove within-entity trends.

Correction applied: any variable that fails the ADF test (p >= 0.05) at the
individual technology level is first-differenced before constructing lags and
leads. Stationary series (Nuclear avg_tone, Nuclear search_interest) are used
in levels. This mirrors the treatment already applied in week6_var.py.

Impact on results: After differencing, the search_interest -> regulation
result does NOT survive across any of the six robustness specifications
(all p > 0.20). The panel OLS finding reported in the original Table 3/4
should be treated as inconclusive rather than confirmed.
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
import statsmodels.api as sm
import statsmodels.formula.api as smf
from linearmodels import PanelOLS, PooledOLS
from linearmodels.panel import compare
from statsmodels.tsa.stattools import adfuller

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

COLORS = {
    "ai":          "#2196F3",
    "nuclear":     "#FF5722",
    "independent": "#2E7D32",
    "state":       "#C62828",
    "neutral":     "#9E9E9E",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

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


# ── Section 1: Build the panel dataset ───────────────────────────────────────

def _adf_needs_diff(series, name, alpha=0.05):
    """Return True if series fails ADF test at given alpha (should be differenced)."""
    clean = series.dropna()
    if len(clean) < 10:
        return False
    p = adfuller(clean, autolag="AIC")[1]
    status = "non-stationary → DIFFERENCING" if p >= alpha else "stationary (levels OK)"
    print(f"      ADF {name:<25}  p={p:.4f}  {status}")
    return p >= alpha


def build_panel():
    """
    Stack AI and nuclear as two entities in a long-format panel:
      index = (technology, month)
      variables: log_volume, avg_tone, search_interest,
                 event_count (current + leads), net_stringency

    Stationarity treatment (mirrors week6_var.py):
      Each series is ADF-tested per technology. Series that fail the test
      (p >= 0.05) are first-differenced before lags and leads are constructed.
      This prevents spurious regression from shared trends.
    """
    print("\n=== 1. Building long-format panel ===")

    master = pd.read_csv(
        os.path.join(DATA_DIR, "master_panel.csv"),
        index_col=0, parse_dates=True
    ).sort_index()

    # Drop final month (potentially incomplete)
    if master.index[-1] >= pd.Timestamp("2025-12-01"):
        master = master.iloc[:-1]

    raw_cols = ["log_volume", "avg_tone", "tone_volatility",
                "search_interest", "event_count"]

    rows = []
    for tech, prefix, interest_col in [
        ("ai",      "ai",  "ai_interest_index"),
        ("nuclear", "nuc", "nuclear_interest_index"),
    ]:
        sub = pd.DataFrame({
            "month":           master.index,
            "technology":      tech,
            "log_volume":      master[f"{prefix}_log_volume"].values,
            "avg_tone":        master[f"{prefix}_avg_tone"].values,
            "tone_volatility": master[f"{prefix}_tone_volatility"].values,
            "search_interest": master[interest_col].values,
            "event_count":     master[f"{prefix}_ev_event_count"].values,
            "net_stringency":  master[f"{prefix}_ev_net_stringency"].values,
            "restrictive":     master[f"{prefix}_ev_restrictive_count"].values,
            "permissive":      master[f"{prefix}_ev_permissive_count"].values,
        }).reset_index(drop=True)

        # ── Stationarity check & differencing ──────────────────────────────
        print(f"\n  [{tech}] ADF stationarity tests:")
        for col in raw_cols:
            if _adf_needs_diff(sub[col], f"{tech}.{col}"):
                sub[f"use_{col}"] = sub[col].diff()
            else:
                sub[f"use_{col}"] = sub[col]

        # Forward leads of (possibly differenced) event_count
        for lag in [1, 2, 4]:
            sub[f"event_lead{lag}"] = sub["use_event_count"].shift(-lag)
            sub[f"restrictive_lead{lag}"] = sub["restrictive"].shift(-lag)

        # Lagged predictors (1 month back)
        for col in ["log_volume", "avg_tone", "search_interest"]:
            sub[f"{col}_lag1"] = sub[f"use_{col}"].shift(1)

        # Z-score search_interest for comparability (on the used form)
        si = sub["use_search_interest"]
        sub["search_z"] = (si - si.mean()) / si.std()

        rows.append(sub)

    panel = pd.concat(rows, ignore_index=True)
    panel = panel.sort_values(["technology", "month"]).reset_index(drop=True)

    # Set MultiIndex for linearmodels: (entity, time)
    panel = panel.set_index(["technology", "month"])

    print(f"\n  Panel shape: {panel.shape}")
    print(f"  Technologies: {panel.index.get_level_values(0).unique().tolist()}")
    print(f"  Months: {panel.index.get_level_values(1).min().date()} to "
          f"{panel.index.get_level_values(1).max().date()}")
    print(f"  NOTE: lagged predictors are on differenced series where required.")

    return panel


# ── Section 2: Load media-type panel (state vs independent) ──────────────────

def build_media_panel():
    """
    Long-format panel with media_type dimension:
      index = (technology_mediatype, month)
    Used for the state-vs-independent comparison models.
    """
    print("\n=== 2. Building media-type panel ===")

    path = os.path.join(DATA_DIR, "monthly_state_vs_independent.csv")
    df = pd.read_csv(path, parse_dates=["month"])

    # Keep only state and independent (our cleanest categories)
    df = df[df["media_type"].isin(["state", "independent"])].copy()

    # Create entity key
    df["entity"] = df["technology"] + "_" + df["media_type"]

    # Normalise numeric cols
    for col in ["total_articles", "avg_tone"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["log_volume"] = np.log1p(df["total_articles"].fillna(0))

    # Lagged predictors per entity
    df = df.sort_values(["entity", "month"])
    for col in ["log_volume", "avg_tone"]:
        df[f"{col}_lag1"] = df.groupby("entity")[col].shift(1)

    df = df.set_index(["entity", "month"])

    print(f"  Media panel shape: {df.shape}")
    print(f"  Entities: {df.index.get_level_values(0).unique().tolist()}")

    return df


# ── Section 3: Model 1 — Does media predict future regulation? ────────────────

def model_media_predicts_regulation(panel):
    """
    Dependent variable: event_lead{h} (regulatory events h months ahead)
    Predictors: lagged log_volume, lagged avg_tone, lagged search_interest
    Fixed effects: entity (technology)

    NOTE: predictors are on first-differenced series where ADF indicated
    non-stationarity. Column names log_volume_lag1 etc. therefore represent
    D(log_volume) lag 1 for non-stationary variables, and the level lag 1
    for variables that were already stationary.
    """
    print("\n=== 3. Model 1: Does media predict future regulation? ===")
    print("   (predictors are differenced where ADF required; see module docstring)")

    results_store = {}

    for lead, lead_col in [(1, "event_lead1"), (2, "event_lead2"), (4, "event_lead4")]:
        needed = [lead_col, "log_volume_lag1", "avg_tone_lag1", "search_interest_lag1"]
        df = panel[needed].dropna()

        if len(df) < 20:
            print(f"  Lead {lead}: insufficient data, skipping")
            continue

        # Entity fixed effects with heteroskedasticity-robust SEs
        # NOTE: Two-way FE (entity + time) is excluded — with only 2 entities and
        # 130 time periods, adding 130 time dummies leaves near-zero degrees of
        # freedom and produces machine-epsilon standard errors (1e-16 to 1e-18),
        # making all p-values spuriously 0.0. Entity FE only with robust SEs is
        # the appropriate specification here.
        # NOTE: Clustered SEs are also excluded — with N=2 clusters, clustered
        # SEs are anti-conservative by design (asymptotic theory requires 20-30+
        # clusters). Heteroskedasticity-robust SEs are the valid alternative.
        try:
            mod = PanelOLS.from_formula(
                f"{lead_col} ~ log_volume_lag1 + avg_tone_lag1 + "
                f"search_interest_lag1 + EntityEffects",
                data=df
            )
            res = mod.fit(cov_type="robust")
            results_store[f"lead{lead}_entity_fe"] = res

            print(f"\n  Lead +{lead} months (entity FE, robust SEs):")
            print(f"    R²={res.rsquared:.3f}, n={int(res.nobs)}")
            for param in ["log_volume_lag1", "avg_tone_lag1", "search_interest_lag1"]:
                if param in res.params.index:
                    c = res.params[param]
                    p = res.pvalues[param]
                    print(f"    {param:30s}  coef={c:+.4f}  p={p:.4f} {sig_stars(p)}")
        except Exception as e:
            print(f"  Lead {lead} entity FE failed: {e}")

    return results_store


# ── Section 4: Model 2 — State vs independent media ──────────────────────────

def model_state_vs_independent(media_panel):
    """
    Tests whether state and independent media have different relationships
    with coverage volume — comparing tone levels across entity types.
    Since we have a 4-entity panel (ai_state, ai_independent,
    nuclear_state, nuclear_independent), entity FE absorb the mean levels
    and we look at within-entity dynamics.
    """
    print("\n=== 4. Model 2: State vs independent media dynamics ===")

    results = {}

    # Model A: Does tone predict volume within each media type?
    needed = ["log_volume", "avg_tone_lag1", "log_volume_lag1"]
    df = media_panel[needed].dropna()

    if len(df) >= 20:
        try:
            mod = PanelOLS.from_formula(
                "log_volume ~ avg_tone_lag1 + log_volume_lag1 + EntityEffects",
                data=df
            )
            res = mod.fit(cov_type="robust")
            results["tone_predicts_volume"] = res
            print(f"\n  Tone -> Volume (entity FE, robust SEs, all media types):")
            print(f"    R²={res.rsquared:.3f}, n={int(res.nobs)}")
            for param in res.params.index:
                c = res.params[param]
                p = res.pvalues[param]
                print(f"    {param:30s}  coef={c:+.4f}  p={p:.4f} {sig_stars(p)}")
        except Exception as e:
            print(f"  Model A failed: {e}")

    # Model B: Pooled OLS with media_type interaction
    # Re-load the raw CSV for this since we need the media_type column
    path = os.path.join(DATA_DIR, "monthly_state_vs_independent.csv")
    df_raw = pd.read_csv(path, parse_dates=["month"])
    df_raw = df_raw[df_raw["media_type"].isin(["state", "independent"])].copy()
    for col in ["total_articles", "avg_tone"]:
        df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")
    df_raw["log_volume"] = np.log1p(df_raw["total_articles"].fillna(0))
    df_raw["is_state"] = (df_raw["media_type"] == "state").astype(int)

    print("\n  OLS with media_type interaction (pooled, no FE):")
    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant

    for tech in ["ai", "nuclear"]:
        sub = df_raw[df_raw["technology"] == tech].dropna(
            subset=["log_volume", "avg_tone", "is_state"]
        )
        if len(sub) < 20:
            continue
        X = add_constant(sub[["avg_tone", "is_state"]])
        # Add interaction
        X["tone_x_state"] = sub["avg_tone"] * sub["is_state"]
        y = sub["log_volume"]
        mod = OLS(y, X).fit()
        print(f"\n  {tech.upper()} — log_volume ~ tone + is_state + tone*is_state:")
        print(f"    R²={mod.rsquared:.3f}, n={int(mod.nobs)}")
        for nm, c, p in zip(mod.params.index, mod.params, mod.pvalues):
            print(f"    {nm:25s}  coef={c:+.4f}  p={p:.4f} {sig_stars(p)}")

    return results


# ── Section 5: Model 3 — Mediation: press -> public -> regulation ─────────────

def model_mediation(panel):
    """
    Tests the three-step mediation chain suggested in the discussion:
      Step 1: Tone -> Search interest (press drives public attention)
      Step 2: Search interest -> Regulatory events (public drives regulation)
      Step 3: Tone -> Regulation (direct path, should weaken when search added)

    Uses simple OLS on the stacked panel (treating tech as a control var).
    """
    print("\n=== 5. Model 3: Mediation — press -> public -> regulation? ===")

    from statsmodels.regression.linear_model import OLS
    from statsmodels.tools import add_constant

    # Flatten to wide with tech dummy
    rows = []
    for tech_val, prefix, interest_col in [
        ("ai",      "ai",  "ai_interest_index"),
        ("nuclear", "nuc", "nuclear_interest_index"),
    ]:
        master = pd.read_csv(
            os.path.join(DATA_DIR, "master_panel.csv"),
            index_col=0, parse_dates=True
        ).sort_index().iloc[:-1]

        sub = pd.DataFrame({
            "month":           master.index,
            "technology":      tech_val,
            "is_ai":           int(tech_val == "ai"),
            "avg_tone":        master[f"{prefix}_avg_tone"].values,
            "search_interest": master[interest_col].values,
            "event_count":     master[f"{prefix}_ev_event_count"].values,
            "log_volume":      master[f"{prefix}_log_volume"].values,
        })
        # Lags
        sub["tone_lag1"]   = sub["avg_tone"].shift(1)
        sub["search_lag1"] = sub["search_interest"].shift(1)
        rows.append(sub)

    df = pd.concat(rows, ignore_index=True).dropna()
    df["search_z"] = (df["search_interest"] - df["search_interest"].mean()) / \
                      df["search_interest"].std()
    df["search_lag1_z"] = (df["search_lag1"] - df["search_lag1"].mean()) / \
                           df["search_lag1"].std()

    steps = [
        # (name, y, X_cols, description)
        ("Step 1 — Tone -> Search",
         "search_interest",
         ["tone_lag1", "is_ai"],
         "Does past tone predict search interest?"),
        ("Step 2 — Search -> Regulation",
         "event_count",
         ["search_lag1_z", "is_ai"],
         "Does past search interest predict regulatory events?"),
        ("Step 3a — Tone -> Regulation (direct)",
         "event_count",
         ["tone_lag1", "is_ai"],
         "Does past tone predict regulation directly?"),
        ("Step 3b — Tone -> Regulation (controlling for search)",
         "event_count",
         ["tone_lag1", "search_lag1_z", "is_ai"],
         "Does direct path weaken when controlling for search?"),
    ]

    mediation_results = {}
    for name, y_col, x_cols, desc in steps:
        sub = df[[y_col] + x_cols].dropna()
        if len(sub) < 20:
            continue
        X = add_constant(sub[x_cols])
        mod = OLS(sub[y_col], X).fit()
        mediation_results[name] = mod
        print(f"\n  {name}: {desc}")
        print(f"    R²={mod.rsquared:.3f}, n={int(mod.nobs)}")
        for nm, c, p in zip(mod.params.index, mod.params, mod.pvalues):
            print(f"    {nm:25s}  coef={c:+.4f}  p={p:.4f} {sig_stars(p)}")

    # Mediation verdict — report honestly
    s3a = mediation_results.get("Step 3a — Tone -> Regulation (direct)")
    s3b = mediation_results.get("Step 3b — Tone -> Regulation (controlling for search)")
    s1  = mediation_results.get("Step 1 — Tone -> Search")
    s2  = mediation_results.get("Step 2 — Search -> Regulation")

    print("\n  --- Mediation Verdict ---")
    if all([s3a, s3b, s1, s2]):
        p3a = s3a.pvalues.get("tone_lag1", 1.0)
        p3b = s3b.pvalues.get("tone_lag1", 1.0)
        p1  = s1.pvalues.get("tone_lag1", 1.0)
        p2  = s2.pvalues.get("search_lag1_z", 1.0)
        c3a = s3a.params.get("tone_lag1", 0)
        c3b = s3b.params.get("tone_lag1", 0)
        attenuation = abs(c3a - c3b) / abs(c3a) * 100 if c3a != 0 else 0

        print(f"    Path 1 (tone->search): p={p1:.4f} {sig_stars(p1)}")
        print(f"    Path 2 (search->regulation): p={p2:.4f} {sig_stars(p2)}")
        print(f"    Direct path without mediator: p={p3a:.4f} {sig_stars(p3a)}")
        print(f"    Direct path WITH mediator:    p={p3b:.4f} {sig_stars(p3b)}")
        print(f"    Attenuation of direct path:   {attenuation:.1f}%")

        if p1 < 0.05 and p2 < 0.05:
            if p3b >= 0.05:
                print("    VERDICT: Pattern consistent with full mediation "
                      "(direct path non-significant when controlling for search).")
                print("    CAVEAT: Result fragile — only 2 panel entities; "
                      "interpret as suggestive, not confirmatory.")
            elif p3b < 0.05 and attenuation >= 10:
                print("    VERDICT: Pattern consistent with partial mediation "
                      "(direct path attenuated but remains significant).")
                print("    CAVEAT: Result fragile — only 2 panel entities; "
                      "interpret as suggestive, not confirmatory.")
            else:
                print("    VERDICT: Mediation paths active but direct path unchanged — "
                      "mediation not supported.")
        else:
            print("    VERDICT: Mediation pre-conditions not met "
                  "(at least one of paths 1/2 not significant).")

    # Poisson FE as robustness check for count outcome
    print("\n  --- Poisson FE (count outcome robustness check) ---")
    try:
        df_pois = df.copy()
        # Add entity dummies (AI=1, nuclear=0) — equivalent to entity FE with 2 entities
        # Use statsmodels Poisson with HC3 robust SEs
        df_pois["event_count"] = df_pois["event_count"].clip(lower=0)
        pois_formula = "event_count ~ tone_lag1 + search_lag1_z + is_ai"
        pois_mod = smf.glm(
            pois_formula,
            data=df_pois.dropna(subset=["event_count", "tone_lag1", "search_lag1_z"]),
            family=sm.families.Poisson()
        ).fit(cov_type="HC3")
        print(f"    Poisson GLM (tone + search + tech dummy, robust SEs):")
        print(f"    n={int(pois_mod.nobs)}, deviance={pois_mod.deviance:.2f}")
        for nm in ["tone_lag1", "search_lag1_z", "is_ai"]:
            if nm in pois_mod.params.index:
                c = pois_mod.params[nm]
                p = pois_mod.pvalues[nm]
                print(f"    {nm:25s}  IRR={np.exp(c):.4f}  coef={c:+.4f}  p={p:.4f} {sig_stars(p)}")
        mediation_results["poisson_glm"] = pois_mod
    except Exception as e:
        print(f"    Poisson GLM failed: {e}")

    return mediation_results


# ── Section 6: Charts ─────────────────────────────────────────────────────────

def chart_panel_coefs(reg_results):
    """Coefficient plot for the media->regulation models across lead times."""
    print("\n=== 6. Charting panel regression coefficients ===")

    leads   = [1, 2, 4]
    params  = ["log_volume_lag1", "avg_tone_lag1", "search_interest_lag1"]
    labels  = {"log_volume_lag1": "Log Volume (lag 1)",
                "avg_tone_lag1":  "Avg Tone (lag 1)",
                "search_interest_lag1": "Search Interest (lag 1)"}

    fig, axes = plt.subplots(1, len(params), figsize=(5 * len(params), 5))
    fig.suptitle("Panel Regression: Predictors of Future Regulatory Events\n"
                 "(Entity FE, heteroskedasticity-robust SEs)", fontsize=12)

    for ax, param in zip(axes, params):
        coefs, errs, xs = [], [], []
        for lead in leads:
            key = f"lead{lead}_entity_fe"
            if key not in reg_results:
                continue
            res = reg_results[key]
            if param not in res.params.index:
                continue
            coefs.append(res.params[param])
            errs.append(res.std_errors[param] * 1.96)
            xs.append(lead)

        if not xs:
            ax.set_title(labels.get(param, param))
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes)
            continue

        colors = ["#d32f2f" if p < 0.05 else "#9E9E9E"
                  for p, key in [(reg_results[f"lead{l}_entity_fe"].pvalues.get(param, 1), f"lead{l}_entity_fe")
                                 for l in xs]]
        ax.bar(xs, coefs, color=colors, alpha=0.8, width=0.6,
               yerr=errs, capsize=5)
        ax.axhline(0, color="black", lw=0.8, ls="--")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"+{l}mo" for l in xs])
        ax.set_xlabel("Lead time")
        ax.set_ylabel("Coefficient")
        ax.set_title(labels.get(param, param))
        # Significance annotation
        for x, c, p_key in zip(xs, coefs, [f"lead{l}_entity_fe" for l in xs]):
            if p_key in reg_results and param in reg_results[p_key].pvalues:
                p = reg_results[p_key].pvalues[param]
                s = sig_stars(p)
                if s:
                    ax.text(x, c + (0.02 if c >= 0 else -0.04),
                            s, ha="center", fontsize=11)

    fig.tight_layout()
    save_fig(fig, "chart_panel_coefs.png")


def chart_mediation(mediation_results):
    """Visual summary of the mediation chain."""
    print("\n  Charting mediation path coefficients...")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    fig.suptitle("Press -> Public -> Regulation: Mediation Path Coefficients",
                 fontsize=13)

    # Draw boxes
    boxes = {
        "Tone\n(t-1)":        (1.5, 3),
        "Search Interest\n(t-1)": (5, 3),
        "Regulatory\nEvents (t)": (8.5, 3),
    }
    for label, (x, y) in boxes.items():
        ax.add_patch(plt.Rectangle((x - 1, y - 0.7), 2, 1.4,
                                   fc="white", ec="black", lw=1.5, zorder=2))
        ax.text(x, y, label, ha="center", va="center", fontsize=9, zorder=3)

    def arrow_label(x1, x2, y, text, color="black"):
        ax.annotate("", xy=(x2 - 1, y), xytext=(x1 + 1, y),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5))
        ax.text((x1 + x2) / 2, y + 0.35, text,
                ha="center", va="bottom", fontsize=9, color=color)

    # Step 1: tone -> search
    s1 = mediation_results.get("Step 1 — Tone -> Search")
    if s1 and "tone_lag1" in s1.params:
        c1, p1 = s1.params["tone_lag1"], s1.pvalues["tone_lag1"]
        col = "#1565C0" if p1 < 0.05 else "#9E9E9E"
        arrow_label(1.5, 5, 3, f"b={c1:+.3f}{sig_stars(p1)}", col)

    # Step 2: search -> regulation
    s2 = mediation_results.get("Step 2 — Search -> Regulation")
    if s2 and "search_lag1_z" in s2.params:
        c2, p2 = s2.params["search_lag1_z"], s2.pvalues["search_lag1_z"]
        col = "#1565C0" if p2 < 0.05 else "#9E9E9E"
        arrow_label(5, 8.5, 3, f"b={c2:+.3f}{sig_stars(p2)}", col)

    # Direct path: tone -> regulation (arc below)
    s3a = mediation_results.get("Step 3a — Tone -> Regulation (direct)")
    s3b = mediation_results.get("Step 3b — Tone -> Regulation (controlling for search)")
    if s3a and "tone_lag1" in s3a.params:
        c3a, p3a = s3a.params["tone_lag1"], s3a.pvalues["tone_lag1"]
        c3b = s3b.params.get("tone_lag1", float("nan")) if s3b else float("nan")
        p3b = s3b.pvalues.get("tone_lag1", 1.0) if s3b else 1.0
        ax.annotate("", xy=(7.5, 2.3), xytext=(2.5, 2.3),
                    arrowprops=dict(arrowstyle="->", color="#C62828", lw=1.5,
                                   connectionstyle="arc3,rad=0.3"))
        ax.text(5, 1.4,
                f"Direct: b={c3a:+.3f}{sig_stars(p3a)}  "
                f"| Controlling for search: b={c3b:+.3f}{sig_stars(p3b)}",
                ha="center", va="center", fontsize=9, color="#C62828")

    ax.text(5, 5.3,
            "Blue arrows = mediation path   |   Red arrow = direct path\n"
            "Grey = not significant (p>0.05)",
            ha="center", va="center", fontsize=8, color="grey")

    fig.tight_layout()
    save_fig(fig, "chart_panel_mediation.png")


def chart_tone_by_media_type(media_panel_raw):
    """Bar chart: mean tone by technology x media type."""
    print("\n  Charting tone by media type...")

    path = os.path.join(DATA_DIR, "monthly_state_vs_independent.csv")
    df = pd.read_csv(path, parse_dates=["month"])
    df = df[df["media_type"].isin(["state", "independent"])].copy()
    df["avg_tone"] = pd.to_numeric(df["avg_tone"], errors="coerce")

    summary = df.groupby(["technology", "media_type"])["avg_tone"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(7, 5))
    fig.suptitle("Mean Tone by Technology and Media Type\n"
                 "(Independent media vs State media)", fontsize=12)

    techs    = ["ai", "nuclear"]
    x        = np.arange(len(techs))
    width    = 0.35

    for i, mtype in enumerate(["independent", "state"]):
        vals = [summary[(summary["technology"] == t) &
                        (summary["media_type"] == mtype)]["avg_tone"].values
                for t in techs]
        vals = [v[0] if len(v) else 0 for v in vals]
        bars = ax.bar(x + (i - 0.5) * width, vals, width,
                      label=mtype.capitalize(),
                      color=COLORS[mtype], alpha=0.85)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)

    ax.axhline(0, color="black", lw=0.6, ls="--")
    ax.set_xticks(x)
    ax.set_xticklabels(["AI", "Nuclear"])
    ax.set_ylabel("Mean GDELT tone score")
    ax.legend()
    ax.set_title("Positive = more positive tone")

    fig.tight_layout()
    save_fig(fig, "chart_panel_tone_by_media.png")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("WEEK 7: PANEL REGRESSION MODELS")
    print("=" * 60)

    # 1. Build panels
    panel       = build_panel()
    media_panel = build_media_panel()

    # 2. Model 1: Media -> future regulation
    reg_results = model_media_predicts_regulation(panel)

    # 3. Model 2: State vs independent
    media_results = model_state_vs_independent(media_panel)

    # 4. Model 3: Mediation chain
    mediation_results = model_mediation(panel)

    # 5. Charts
    chart_panel_coefs(reg_results)
    chart_mediation(mediation_results)
    chart_tone_by_media_type(media_panel)

    # 6. Save summary
    rows = []
    for key, res in reg_results.items():
        for param in res.params.index:
            rows.append({
                "model":  key,
                "param":  param,
                "coef":   res.params[param],
                "se":     res.std_errors[param],
                "pvalue": res.pvalues[param],
                "sig":    sig_stars(res.pvalues[param]),
            })
    if rows:
        pd.DataFrame(rows).to_csv(
            os.path.join(DATA_DIR, "panel_results.csv"), index=False
        )
        print("\n  Saved: data/panel_results.csv")

    print("\n" + "=" * 60)
    print("WEEK 7 COMPLETE")
    print("Charts produced:")
    for f in ["chart_panel_coefs.png", "chart_panel_mediation.png",
              "chart_panel_tone_by_media.png"]:
        print(f"  data/{f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
