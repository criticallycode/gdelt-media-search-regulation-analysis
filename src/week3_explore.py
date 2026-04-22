"""
Week 3: Initial Exploratory Analysis
======================================
Runs cheap queries against the aggregated tables (pennies total),
then produces time series charts, correlation analysis, geographic
breakdown, source analysis, and spike/anomaly detection.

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
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

PROJECT = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")


# ── Helpers ──────────────────────────────────────────────────────────

def save_fig(fig, name):
    path = os.path.join(DATA_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def fetch(bq, query, desc):
    """Fetch a query as DataFrame, auto-approved (all are pennies)."""
    df = bq.query_to_dataframe(query, description=desc, auto_approve=True)
    if df is not None:
        # Force numeric columns — BQ sometimes returns object dtype
        skip = {"date", "month", "technology", "media_type", "source",
                "source_country", "country"}
        for col in df.columns:
            if col in skip:
                continue
            # Convert nullable Int64 / object cols to plain float64
            if hasattr(df[col], "astype"):
                try:
                    df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
                except Exception:
                    pass
    return df


# ── 1. Time Series Visualization ────────────────────────────────────

def time_series_analysis(bq):
    print("\n" + "=" * 60)
    print("1. TIME SERIES ANALYSIS")
    print("=" * 60)

    # 1a. Monthly article counts by technology
    q_volume = f"""
    SELECT
      DATE_TRUNC(date, MONTH) as month,
      technology,
      SUM(article_count) as total_articles
    FROM `{PROJECT}.gdelt.daily_coverage_stats`
    GROUP BY month, technology
    ORDER BY month, technology
    """
    df_vol = fetch(bq, q_volume, "Monthly volume by technology")
    df_vol.to_csv(os.path.join(DATA_DIR, "monthly_volume.csv"), index=False)

    # 1b. Monthly average tone by technology
    q_tone = f"""
    SELECT
      DATE_TRUNC(date, MONTH) as month,
      technology,
      AVG(avg_tone) as tone,
      STDDEV(avg_tone) as tone_volatility
    FROM `{PROJECT}.gdelt.daily_coverage_stats`
    GROUP BY month, technology
    ORDER BY month, technology
    """
    df_tone = fetch(bq, q_tone, "Monthly tone by technology")
    df_tone.to_csv(os.path.join(DATA_DIR, "monthly_tone.csv"), index=False)

    # 1c. State vs Independent comparison
    q_media = f"""
    SELECT
      DATE_TRUNC(date, MONTH) as month,
      technology,
      media_type,
      SUM(article_count) as total_articles,
      AVG(avg_tone) as avg_tone
    FROM `{PROJECT}.gdelt.daily_coverage_stats`
    WHERE media_type IN ('state', 'independent')
    GROUP BY month, technology, media_type
    ORDER BY month, technology, media_type
    """
    df_media = fetch(bq, q_media, "Monthly state vs independent")
    df_media.to_csv(os.path.join(DATA_DIR, "monthly_state_vs_independent.csv"), index=False)

    # ── Charts ──

    # Chart 1: Coverage volume over time
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for tech, ax in zip(["ai", "nuclear"], axes):
        sub = df_vol[df_vol["technology"] == tech]
        ax.plot(pd.to_datetime(sub["month"]), sub["total_articles"], linewidth=1.5)
        ax.set_title(f"{tech.upper()} — Monthly Article Count (sampled)")
        ax.set_ylabel("Articles")
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Coverage Volume Over Time (2015-2025)", fontsize=14, y=1.01)
    fig.tight_layout()
    save_fig(fig, "chart_volume_over_time.png")

    # Chart 2: Tone over time
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for tech, ax in zip(["ai", "nuclear"], axes):
        sub = df_tone[df_tone["technology"] == tech]
        months = pd.to_datetime(sub["month"])
        tone = sub["tone"]
        vol = sub["tone_volatility"].fillna(0)
        ax.plot(months, tone, linewidth=1.5, color="steelblue")
        ax.fill_between(months, tone - vol, tone + vol, alpha=0.2, color="steelblue")
        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title(f"{tech.upper()} — Monthly Average Tone (± 1 SD)")
        ax.set_ylabel("Tone")
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.suptitle("Sentiment Tone Over Time (2015-2025)", fontsize=14, y=1.01)
    fig.tight_layout()
    save_fig(fig, "chart_tone_over_time.png")

    # Chart 3: State vs Independent — volume
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for tech, ax in zip(["ai", "nuclear"], axes):
        for mtype, color in [("state", "red"), ("independent", "blue")]:
            sub = df_media[(df_media["technology"] == tech) & (df_media["media_type"] == mtype)]
            if len(sub) == 0:
                continue
            ax.plot(pd.to_datetime(sub["month"]), sub["total_articles"],
                    linewidth=1.5, color=color, label=mtype)
        ax.set_title(f"{tech.upper()} — State vs Independent Coverage Volume")
        ax.set_ylabel("Articles")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    save_fig(fig, "chart_state_vs_independent_volume.png")

    # Chart 4: State vs Independent — tone
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for tech, ax in zip(["ai", "nuclear"], axes):
        for mtype, color in [("state", "red"), ("independent", "blue")]:
            sub = df_media[(df_media["technology"] == tech) & (df_media["media_type"] == mtype)]
            if len(sub) == 0:
                continue
            ax.plot(pd.to_datetime(sub["month"]), sub["avg_tone"],
                    linewidth=1.5, color=color, label=mtype)
        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
        ax.set_title(f"{tech.upper()} — State vs Independent Average Tone")
        ax.set_ylabel("Tone")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    save_fig(fig, "chart_state_vs_independent_tone.png")

    return df_vol, df_tone, df_media


# ── 2. Correlation Analysis ─────────────────────────────────────────

def correlation_analysis(bq):
    print("\n" + "=" * 60)
    print("2. CORRELATION ANALYSIS")
    print("=" * 60)

    q = f"""
    SELECT
      date,
      technology,
      media_type,
      article_count,
      avg_tone,
      avg_polarity,
      unique_sources
    FROM `{PROJECT}.gdelt.daily_coverage_stats`
    WHERE media_type IN ('state', 'independent')
    ORDER BY date, technology, media_type
    """
    df = fetch(bq, q, "Daily data for correlations")
    df.to_csv(os.path.join(DATA_DIR, "daily_correlation_data.csv"), index=False)

    print("\n  Pearson correlations (Volume vs Tone):")
    print("  " + "-" * 55)
    results = []
    for tech in ["ai", "nuclear"]:
        td = df[df["technology"] == tech]
        if len(td) > 3:
            r, p = stats.pearsonr(td["article_count"], td["avg_tone"])
            print(f"  {tech:10s} overall     : r={r:+.3f}, p={p:.4f} {'***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else ''}")
            results.append({"tech": tech, "media_type": "all", "r": r, "p": p, "n": len(td)})

        for mtype in ["state", "independent"]:
            md = td[td["media_type"] == mtype]
            if len(md) > 3:
                r, p = stats.pearsonr(md["article_count"], md["avg_tone"])
                print(f"  {tech:10s} {mtype:12s}: r={r:+.3f}, p={p:.4f} {'***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else ''}")
                results.append({"tech": tech, "media_type": mtype, "r": r, "p": p, "n": len(md)})

    pd.DataFrame(results).to_csv(os.path.join(DATA_DIR, "correlations_volume_tone.csv"), index=False)

    # Volume vs polarity
    print("\n  Pearson correlations (Volume vs Polarity):")
    print("  " + "-" * 55)
    for tech in ["ai", "nuclear"]:
        td = df[df["technology"] == tech]
        for mtype in ["state", "independent"]:
            md = td[td["media_type"] == mtype]
            if len(md) > 3:
                r, p = stats.pearsonr(md["article_count"], md["avg_polarity"])
                print(f"  {tech:10s} {mtype:12s}: r={r:+.3f}, p={p:.4f} {'***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else ''}")

    # Volume vs source diversity
    print("\n  Pearson correlations (Volume vs Source Count):")
    print("  " + "-" * 55)
    for tech in ["ai", "nuclear"]:
        td = df[df["technology"] == tech]
        for mtype in ["state", "independent"]:
            md = td[td["media_type"] == mtype]
            if len(md) > 3:
                r, p = stats.pearsonr(md["article_count"], md["unique_sources"])
                print(f"  {tech:10s} {mtype:12s}: r={r:+.3f}, p={p:.4f}")

    # Scatter plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for i, tech in enumerate(["ai", "nuclear"]):
        for j, mtype in enumerate(["state", "independent"]):
            ax = axes[i][j]
            sub = df[(df["technology"] == tech) & (df["media_type"] == mtype)]
            if len(sub) == 0:
                continue
            ax.scatter(sub["article_count"], sub["avg_tone"],
                       alpha=0.3, s=10)
            ax.set_xlabel("Article Count")
            ax.set_ylabel("Avg Tone")
            ax.set_title(f"{tech.upper()} — {mtype}")
            ax.grid(True, alpha=0.3)
            # Add regression line
            if len(sub) > 3:
                slope, intercept, _, _, _ = stats.linregress(sub["article_count"], sub["avg_tone"])
                x_range = np.linspace(sub["article_count"].min(), sub["article_count"].max(), 100)
                ax.plot(x_range, slope * x_range + intercept, color="red", linewidth=1.5)
    fig.suptitle("Volume vs Tone — Scatter + Regression", fontsize=14)
    fig.tight_layout()
    save_fig(fig, "chart_volume_vs_tone_scatter.png")

    return df


# ── 3. Geographic Analysis ──────────────────────────────────────────

def geographic_analysis(bq):
    print("\n" + "=" * 60)
    print("3. GEOGRAPHIC ANALYSIS")
    print("=" * 60)

    q = f"""
    SELECT
      technology,
      source_country,
      media_type,
      SUM(article_count) as total_articles,
      AVG(avg_tone) as avg_tone,
      COUNT(DISTINCT date) as days_active
    FROM `{PROJECT}.gdelt.daily_coverage_stats`
    WHERE media_type IN ('state', 'independent')
      AND source_country != 'unknown'
    GROUP BY technology, source_country, media_type
    HAVING total_articles >= 100
    ORDER BY technology, total_articles DESC
    """
    df = fetch(bq, q, "Coverage by source country")
    df.to_csv(os.path.join(DATA_DIR, "geographic_coverage.csv"), index=False)

    print("\n  Top countries by article count:")
    for tech in ["ai", "nuclear"]:
        print(f"\n  {tech.upper()}:")
        sub = df[df["technology"] == tech].head(15)
        for _, row in sub.iterrows():
            print(f"    {row['source_country']:4s} ({row['media_type']:12s}): "
                  f"{row['total_articles']:>8,} articles, tone={float(row['avg_tone']):+.2f}")

    # Bar chart: top countries
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    for idx, tech in enumerate(["ai", "nuclear"]):
        ax = axes[idx]
        sub = df[df["technology"] == tech]
        # Pivot: country x media_type → total articles
        pivot = sub.pivot_table(index="source_country", columns="media_type",
                                values="total_articles", aggfunc="sum").fillna(0)
        pivot["total"] = pivot.sum(axis=1)
        pivot = pivot.nlargest(15, "total")
        pivot = pivot.drop(columns="total")
        pivot.plot(kind="barh", ax=ax, stacked=True,
                   color={"state": "red", "independent": "steelblue"})
        ax.set_title(f"{tech.upper()} — Top 15 Countries")
        ax.set_xlabel("Total Articles")
        ax.invert_yaxis()
    fig.tight_layout()
    save_fig(fig, "chart_geographic_coverage.png")

    return df


# ── 4. Source Analysis ──────────────────────────────────────────────

def source_analysis(bq):
    print("\n" + "=" * 60)
    print("4. SOURCE ANALYSIS")
    print("=" * 60)

    # Top sources
    q_top = f"""
    SELECT
      technology,
      media_type,
      source,
      country,
      total_articles,
      avg_tone,
      days_active
    FROM `{PROJECT}.gdelt.source_coverage_stats`
    WHERE media_type IN ('state', 'independent')
    ORDER BY technology, total_articles DESC
    LIMIT 200
    """
    df_top = fetch(bq, q_top, "Top sources by technology")
    df_top.to_csv(os.path.join(DATA_DIR, "top_sources.csv"), index=False)

    print("\n  Top 10 sources per technology/media_type:")
    for tech in ["ai", "nuclear"]:
        for mtype in ["state", "independent"]:
            sub = df_top[(df_top["technology"] == tech) & (df_top["media_type"] == mtype)].head(10)
            if len(sub) == 0:
                continue
            print(f"\n  {tech.upper()} — {mtype}:")
            for _, row in sub.iterrows():
                print(f"    {row['source']:30s} {row['total_articles']:>7,} articles  tone={float(row['avg_tone']):+.2f}")

    # Source diversity over time
    q_div = f"""
    SELECT
      DATE_TRUNC(date, MONTH) as month,
      technology,
      media_type,
      AVG(unique_sources) as avg_daily_unique_sources,
      AVG(source_concentration) as avg_herfindahl
    FROM `{PROJECT}.gdelt.daily_coverage_stats`
    WHERE media_type IN ('state', 'independent')
    GROUP BY month, technology, media_type
    ORDER BY month, technology, media_type
    """
    df_div = fetch(bq, q_div, "Source diversity over time")
    df_div.to_csv(os.path.join(DATA_DIR, "source_diversity.csv"), index=False)

    # Chart: source diversity
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    for tech, ax in zip(["ai", "nuclear"], axes):
        for mtype, color in [("state", "red"), ("independent", "blue")]:
            sub = df_div[(df_div["technology"] == tech) & (df_div["media_type"] == mtype)]
            if len(sub) == 0:
                continue
            ax.plot(pd.to_datetime(sub["month"]), sub["avg_daily_unique_sources"],
                    linewidth=1.5, color=color, label=mtype)
        ax.set_title(f"{tech.upper()} — Average Daily Unique Sources")
        ax.set_ylabel("Sources")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    save_fig(fig, "chart_source_diversity.png")

    return df_top, df_div


# ── 5. Event / Spike Detection ──────────────────────────────────────

def spike_detection(bq):
    print("\n" + "=" * 60)
    print("5. SPIKE & ANOMALY DETECTION")
    print("=" * 60)

    # Coverage spikes (z-score > 2)
    q_spikes = f"""
    WITH daily_stats AS (
      SELECT
        date,
        technology,
        media_type,
        article_count,
        avg_tone
      FROM `{PROJECT}.gdelt.daily_coverage_stats`
      WHERE media_type IN ('state', 'independent')
    ),
    summary_stats AS (
      SELECT
        technology,
        media_type,
        AVG(article_count) as mean_count,
        STDDEV(article_count) as stddev_count
      FROM daily_stats
      GROUP BY technology, media_type
    )
    SELECT
      d.date,
      d.technology,
      d.media_type,
      d.article_count,
      d.avg_tone,
      s.mean_count,
      ROUND((d.article_count - s.mean_count) / NULLIF(s.stddev_count, 0), 2) as z_score
    FROM daily_stats d
    JOIN summary_stats s
      ON d.technology = s.technology
      AND d.media_type = s.media_type
    WHERE (d.article_count - s.mean_count) / NULLIF(s.stddev_count, 0) > 2
    ORDER BY z_score DESC
    LIMIT 100
    """
    df_spikes = fetch(bq, q_spikes, "Coverage volume spikes (z>2)")
    df_spikes.to_csv(os.path.join(DATA_DIR, "coverage_spikes.csv"), index=False)

    print(f"\n  Found {len(df_spikes)} coverage spike days (z-score > 2)")
    for tech in ["ai", "nuclear"]:
        sub = df_spikes[df_spikes["technology"] == tech].head(10)
        if len(sub) == 0:
            continue
        print(f"\n  {tech.upper()} — Top volume spikes:")
        for _, row in sub.iterrows():
            print(f"    {row['date']}  {row['media_type']:12s}  "
                  f"articles={row['article_count']:>5}  z={float(row['z_score']):+.1f}  tone={float(row['avg_tone']):+.2f}")

    # Tone anomalies (|z-score| > 2)
    q_tone_anom = f"""
    WITH daily_stats AS (
      SELECT
        date,
        technology,
        media_type,
        article_count,
        avg_tone
      FROM `{PROJECT}.gdelt.daily_coverage_stats`
      WHERE media_type IN ('state', 'independent')
        AND article_count >= 10
    ),
    summary_stats AS (
      SELECT
        technology,
        media_type,
        AVG(avg_tone) as mean_tone,
        STDDEV(avg_tone) as stddev_tone
      FROM daily_stats
      GROUP BY technology, media_type
    )
    SELECT
      d.date,
      d.technology,
      d.media_type,
      d.article_count,
      ROUND(d.avg_tone, 3) as avg_tone,
      ROUND(s.mean_tone, 3) as mean_tone,
      ROUND((d.avg_tone - s.mean_tone) / NULLIF(s.stddev_tone, 0), 2) as tone_z_score
    FROM daily_stats d
    JOIN summary_stats s
      ON d.technology = s.technology
      AND d.media_type = s.media_type
    WHERE ABS((d.avg_tone - s.mean_tone) / NULLIF(s.stddev_tone, 0)) > 2
    ORDER BY tone_z_score ASC
    LIMIT 100
    """
    df_tone_anom = fetch(bq, q_tone_anom, "Tone anomalies (|z|>2)")
    df_tone_anom.to_csv(os.path.join(DATA_DIR, "tone_anomalies.csv"), index=False)

    print(f"\n  Found {len(df_tone_anom)} tone anomaly days")
    # Show most negative
    most_neg = df_tone_anom.head(10)
    if len(most_neg) > 0:
        print("\n  Most negative tone days:")
        for _, row in most_neg.iterrows():
            print(f"    {row['date']}  {row['technology']:8s} {row['media_type']:12s}  "
                  f"tone={float(row['avg_tone']):+.3f}  z={float(row['tone_z_score']):+.1f}  articles={row['article_count']}")

    # Chart: spikes on top of time series
    q_daily_all = f"""
    SELECT
      date,
      technology,
      SUM(article_count) as total_articles
    FROM `{PROJECT}.gdelt.daily_coverage_stats`
    GROUP BY date, technology
    ORDER BY date, technology
    """
    df_daily = fetch(bq, q_daily_all, "Daily totals for spike chart")

    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    for tech, ax in zip(["ai", "nuclear"], axes):
        sub = df_daily[df_daily["technology"] == tech].copy()
        sub["date"] = pd.to_datetime(sub["date"])
        ax.plot(sub["date"], sub["total_articles"], linewidth=0.8, color="steelblue", alpha=0.7)

        # Mark spikes
        spikes = df_spikes[df_spikes["technology"] == tech].copy()
        if len(spikes) > 0:
            spikes["date"] = pd.to_datetime(spikes["date"])
            # Merge to get total for that day
            merged = spikes.groupby("date").agg({"article_count": "sum"}).reset_index()
            ax.scatter(merged["date"], merged["article_count"],
                       color="red", s=20, zorder=5, label="Spike (z>2)")

        ax.set_title(f"{tech.upper()} — Daily Coverage with Spikes Highlighted")
        ax.set_ylabel("Articles")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    save_fig(fig, "chart_spikes_timeline.png")

    return df_spikes, df_tone_anom


# ── Main ─────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("WEEK 3: EXPLORATORY ANALYSIS")
    print("=" * 60)
    print("All queries run against small aggregation tables (pennies total).\n")

    bq = SafeBigQueryClient(max_cost_per_query=1.0)
    print(f"Connected to project: {bq.project_id}")

    # 1. Time series
    time_series_analysis(bq)

    # 2. Correlations
    correlation_analysis(bq)

    # 3. Geographic
    geographic_analysis(bq)

    # 4. Source analysis
    source_analysis(bq)

    # 5. Spike detection
    spike_detection(bq)

    # Summary
    bq.print_spending_summary()

    print("\nWeek 3 complete! Output files in data/:")
    print("  Charts:  chart_*.png")
    print("  Data:    *.csv")


if __name__ == "__main__":
    main()
