"""
Week 4: Google Trends Data Collection
=======================================
Pulls weekly search interest data from Google Trends for nuclear energy
and AI-related terms, 2015-2025. Saves to data/google_trends_*.csv.

Google Trends caveats:
  - Values are relative (0-100), not absolute search volumes
  - Requests are rate-limited — script sleeps between calls
  - Max 5 keywords per request
  - Multi-year ranges return weekly data (fine for our purposes)
  - To compare across separate requests we include a common anchor term

Run time: ~2-3 minutes (mostly sleep delays to avoid 429s)
"""

import os
import sys
import time
import pandas as pd
from pytrends.request import TrendReq

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

TIMEFRAME = "2015-01-01 2025-12-31"
GEO = ""          # Worldwide
SLEEP = 8         # Seconds between requests (conservative to avoid 429)


def build_pytrends():
    # retries=False avoids urllib3 v2 incompatibility with pytrends' method_whitelist arg
    return TrendReq(hl="en-US", tz=0, timeout=(10, 25), retries=False)


def fetch_batch(pt, keywords, label):
    """Fetch a single batch of up to 5 keywords. Returns DataFrame or None."""
    print(f"  Fetching: {keywords}")
    try:
        pt.build_payload(keywords, timeframe=TIMEFRAME, geo=GEO)
        df = pt.interest_over_time()
        if df.empty:
            print(f"    WARNING: empty result for {keywords}")
            return None
        if "isPartial" in df.columns:
            df = df.drop(columns=["isPartial"])
        print(f"    OK — {len(df)} weeks, cols: {list(df.columns)}")
        return df
    except Exception as e:
        print(f"    ERROR: {e}")
        return None


def merge_batches(frames, anchor=None):
    """
    Merge multiple batch DataFrames by outer-joining on date index.
    Each batch is already 0-100 relative to its own peak week — we keep
    that as-is. Cross-batch comparisons should use per-series normalization
    at analysis time, not here.
    """
    if not frames:
        return None
    merged = frames[0]
    for df in frames[1:]:
        # Drop anchor column from subsequent batches to avoid duplicates
        if anchor and anchor in df.columns:
            df = df.drop(columns=[anchor])
        merged = merged.join(df, how="outer")
    return merged


def collect_nuclear_trends(pt):
    print("\n--- NUCLEAR ENERGY TRENDS ---")
    batches = []

    # Batch 1: core volume terms (5 max per request)
    b1 = fetch_batch(pt, ["nuclear energy", "nuclear power", "nuclear reactor", "uranium", "nuclear waste"], "nuclear-core")
    if b1 is not None:
        batches.append(b1)
    time.sleep(SLEEP)

    # Batch 2: policy/sentiment terms
    b2 = fetch_batch(pt, ["nuclear plant", "nuclear safety", "small modular reactor", "nuclear energy", "nuclear phase out"], "nuclear-policy")
    if b2 is not None:
        batches.append(b2)
    time.sleep(SLEEP)

    # Batch 3: event-linked terms
    b3 = fetch_batch(pt, ["Fukushima", "Chernobyl", "nuclear accident", "nuclear energy", "nuclear power plant"], "nuclear-events")
    if b3 is not None:
        batches.append(b3)
    time.sleep(SLEEP)

    if not batches:
        print("  No nuclear data collected.")
        return None

    # Keep "nuclear energy" from first batch only to avoid duplicate column
    merged = merge_batches(batches, anchor="nuclear energy")
    out = os.path.join(DATA_DIR, "google_trends_nuclear.csv")
    merged.to_csv(out)
    print(f"  Saved: {out}  ({len(merged)} weeks, {len(merged.columns)} terms)")
    return merged


def collect_ai_trends(pt):
    print("\n--- AI TRENDS ---")
    batches = []

    # Batch 1: core AI concepts (drop bare "AI" — too ambiguous/dominant)
    b1 = fetch_batch(pt, ["artificial intelligence", "machine learning", "deep learning", "neural network", "generative AI"], "ai-core")
    if b1 is not None:
        batches.append(b1)
    time.sleep(SLEEP)

    # Batch 2: generative AI products
    b2 = fetch_batch(pt, ["ChatGPT", "GPT-4", "large language model", "artificial intelligence", "Gemini AI"], "ai-genai")
    if b2 is not None:
        batches.append(b2)
    time.sleep(SLEEP)

    # Batch 3: companies
    b3 = fetch_batch(pt, ["OpenAI", "Anthropic", "DeepSeek", "artificial intelligence", "Hugging Face"], "ai-companies")
    if b3 is not None:
        batches.append(b3)
    time.sleep(SLEEP)

    # Batch 4: regulation / risk terms
    b4 = fetch_batch(pt, ["AI regulation", "AI safety", "AI risk", "AI ethics", "artificial intelligence"], "ai-regulation")
    if b4 is not None:
        batches.append(b4)
    time.sleep(SLEEP)

    if not batches:
        print("  No AI data collected.")
        return None

    merged = merge_batches(batches, anchor="artificial intelligence")
    out = os.path.join(DATA_DIR, "google_trends_ai.csv")
    merged.to_csv(out)
    print(f"  Saved: {out}  ({len(merged)} weeks, {len(merged.columns)} terms)")
    return merged


def collect_cross_comparison(pt):
    """
    Single batch comparing nuclear vs AI head-to-head.
    No rescaling needed — all in same request so directly comparable.
    """
    print("\n--- CROSS-COMPARISON (nuclear vs AI head-to-head) ---")
    time.sleep(SLEEP)

    keywords = ["nuclear energy", "artificial intelligence", "ChatGPT", "nuclear power plant", "AI regulation"]
    df = fetch_batch(pt, keywords, "cross-comparison")
    if df is None:
        return None

    out = os.path.join(DATA_DIR, "google_trends_crosscomparison.csv")
    df.to_csv(out)
    print(f"  Saved: {out}")
    return df


def print_summary(df_nuclear, df_ai, df_cross):
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    if df_nuclear is not None:
        print(f"\nNuclear trends: {len(df_nuclear)} weeks")
        print(f"  Terms: {list(df_nuclear.columns)}")
        print(f"  Date range: {df_nuclear.index.min().date()} — {df_nuclear.index.max().date()}")
    if df_ai is not None:
        print(f"\nAI trends: {len(df_ai)} weeks")
        print(f"  Terms: {list(df_ai.columns)}")
        print(f"  Date range: {df_ai.index.min().date()} — {df_ai.index.max().date()}")
    if df_cross is not None:
        print(f"\nCross-comparison: {len(df_cross)} weeks")
        # Show mean interest for each term
        print("  Mean interest (0-100 scale):")
        for col in df_cross.columns:
            print(f"    {col:35s}: {df_cross[col].mean():.1f}")


def main():
    print("=" * 60)
    print("WEEK 4: GOOGLE TRENDS DATA COLLECTION")
    print("=" * 60)
    print(f"Timeframe: {TIMEFRAME}")
    print(f"Geography: Worldwide")
    print(f"Sleep between requests: {SLEEP}s")
    print()

    pt = build_pytrends()

    df_nuclear = collect_nuclear_trends(pt)
    df_ai = collect_ai_trends(pt)
    df_cross = collect_cross_comparison(pt)

    print_summary(df_nuclear, df_ai, df_cross)

    print("\nWeek 4 Trends complete. Output files:")
    print("  data/google_trends_nuclear.csv")
    print("  data/google_trends_ai.csv")
    print("  data/google_trends_crosscomparison.csv")


if __name__ == "__main__":
    main()
