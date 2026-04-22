"""
Week 1: Keyword Validation & Media Source Extraction
=====================================================
Tests nuclear energy and AI keyword filters against GDELT GKG data,
then extracts top media sources for manual classification.

NOTE: GDELT GKG is ~1.9 TB. Any query scanning V2Themes/AllNames costs ~$9.
We combine all validation into a single efficient query to minimize cost.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bq_client import SafeBigQueryClient
from filters import NUCLEAR_WHERE, AI_WHERE, TECHNOLOGY_CASE

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)


def validate_keywords_and_extract_sources(bq):
    """
    Single combined query that validates keywords AND extracts top sources.
    Scans one month (Jan 2024) to validate that filters return results.
    """
    query = f"""
    WITH matched_articles AS (
      SELECT
        SourceCommonName as source,
        {TECHNOLOGY_CASE} as technology,
        CAST(SPLIT(V2Tone, ',')[OFFSET(0)] AS FLOAT64) as tone
      FROM `gdelt-bq.gdeltv2.gkg`
      WHERE DATE >= 20240101000000
        AND DATE < 20240201000000
        AND (
          {NUCLEAR_WHERE}
          OR
          {AI_WHERE}
        )
    )

    SELECT
      technology,
      source,
      COUNT(*) as article_count,
      AVG(tone) as avg_tone
    FROM matched_articles
    WHERE technology IS NOT NULL AND technology != 'other'
    GROUP BY technology, source
    ORDER BY technology, article_count DESC
    """
    df = bq.query_to_dataframe(
        query,
        description="Combined keyword validation + source extraction (Jan 2024)",
        max_cost_override=12.0,
    )
    if df is None:
        return

    # Save full results
    out_all = os.path.join(DATA_DIR, "keyword_validation_jan2024.csv")
    df.to_csv(out_all, index=False)

    # Summary by technology
    print("\n--- Keyword Validation Results (January 2024) ---")
    for tech in df["technology"].unique():
        tech_df = df[df["technology"] == tech]
        total = tech_df["article_count"].sum()
        avg_tone = (tech_df["article_count"] * tech_df["avg_tone"]).sum() / total
        print(f"\n  {tech.upper()}:")
        print(f"    Total articles: {total:,}")
        print(f"    Unique sources: {len(tech_df):,}")
        print(f"    Weighted avg tone: {avg_tone:.3f}")
        print(f"    Top 15 sources:")
        for _, row in tech_df.head(15).iterrows():
            print(f"      {row['source']}: {row['article_count']:,} articles (tone: {row['avg_tone']:.2f})")

        if total < 1000:
            print(f"    WARNING: Count is low - consider broadening keywords")
        elif total > 100000:
            print(f"    WARNING: Count is high - consider narrowing keywords")
        else:
            print(f"    OK: Count is in expected range")

    # Save top sources for classification
    top_sources = (
        df.groupby("source")["article_count"]
        .sum()
        .reset_index()
        .sort_values("article_count", ascending=False)
        .head(500)
    )
    out_sources = os.path.join(DATA_DIR, "top_sources_jan2024.csv")
    top_sources.to_csv(out_sources, index=False)

    print(f"\n  Results saved to {out_all}")
    print(f"  Top 500 sources saved to {out_sources}")
    print(f"  Next: Review sources and classify them in src/media_sources.csv")


def main():
    print("=" * 60)
    print("WEEK 1: KEYWORD VALIDATION & SOURCE EXTRACTION")
    print("=" * 60)
    print("NOTE: GDELT GKG is ~1.9 TB. Each full-table query costs ~$9.")
    print("We combine everything into one efficient query.")
    print("=" * 60)

    bq = SafeBigQueryClient(max_cost_per_query=12.0)
    print(f"Connected to project: {bq.project_id}\n")

    validate_keywords_and_extract_sources(bq)

    bq.print_spending_summary()


if __name__ == "__main__":
    main()
