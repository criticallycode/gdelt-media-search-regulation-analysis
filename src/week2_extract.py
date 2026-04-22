"""
Week 2: Data Extraction & Aggregation
=======================================
Creates the main sampled dataset from GDELT GKG, then builds
daily, monthly, and source-level aggregation tables.

Run this after completing Week 1 validation and uploading media_sources.csv.

IMPORTANT: The main extraction query costs ~$10-12. You will be prompted
to approve before it runs.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from bq_client import SafeBigQueryClient
from filters import COMBINED_WHERE, TECHNOLOGY_CASE

from google.cloud import bigquery


def ensure_dataset(bq):
    """Create the gdelt dataset if it doesn't exist."""
    dataset_id = f"{bq.project_id}.gdelt"
    try:
        bq.client.get_dataset(dataset_id)
        print(f"Dataset {dataset_id} already exists.")
    except Exception:
        dataset = bigquery.Dataset(dataset_id)
        dataset.location = "US"
        bq.client.create_dataset(dataset)
        print(f"Created dataset {dataset_id}")


def table_exists(bq, table_name):
    """Check if a table already exists."""
    table_id = f"{bq.project_id}.gdelt.{table_name}"
    try:
        bq.client.get_table(table_id)
        return True
    except Exception:
        return False


def create_sampled_table(bq):
    """
    Create the main sampled coverage table from GDELT GKG.
    Samples every 7th day from 2015-2025, filtered to nuclear and AI topics.
    Estimated cost: $10-12.
    """
    if table_exists(bq, "tech_coverage_sampled"):
        print("Table tech_coverage_sampled already exists. Skipping creation.")
        print("Drop it manually in BigQuery console if you want to recreate.")
        return

    project = bq.project_id
    query = f"""
    CREATE TABLE `{project}.gdelt.tech_coverage_sampled`
    PARTITION BY date_parsed
    CLUSTER BY technology
    AS
    SELECT
      GKGRECORDID,
      DATE,
      DATE(PARSE_TIMESTAMP('%Y%m%d%H%M%S', CAST(DATE AS STRING))) as date_parsed,
      SourceCommonName,
      DocumentIdentifier,
      V2Themes,
      V2Tone,
      AllNames,
      V2Organizations,
      V2Persons,
      V2Locations,
      {TECHNOLOGY_CASE} as technology

    FROM `gdelt-bq.gdeltv2.gkg`
    WHERE DATE >= 20150101000000
      AND DATE < 20260101000000
      -- Every 7th day sampling (reduces cost by ~85%)
      AND MOD(CAST(SUBSTR(CAST(DATE AS STRING), 7, 2) AS INT64), 7) = 0
      AND {COMBINED_WHERE}
    """

    print("\n*** MAIN EXTRACTION QUERY ***")
    print("This creates the sampled dataset from GDELT (2015-2025).")
    print("Expected cost: $10-12 | Expected time: 60-90 seconds\n")

    result = bq.safe_query(query, description="Main sampled extraction (2015-2025)")
    if result is not None:
        print("Table created. Validating...")
        validate_sampled_table(bq)


def validate_sampled_table(bq):
    """Check the contents of the sampled table."""
    project = bq.project_id
    query = f"""
    SELECT
      technology,
      COUNT(*) as total_articles,
      MIN(date_parsed) as earliest_date,
      MAX(date_parsed) as latest_date,
      COUNT(DISTINCT SourceCommonName) as unique_sources
    FROM `{project}.gdelt.tech_coverage_sampled`
    GROUP BY technology
    """
    df = bq.query_to_dataframe(query, description="Validate sampled table", auto_approve=True)
    if df is not None:
        print("\nSampled table contents:")
        for _, row in df.iterrows():
            print(f"  {row['technology']}:")
            print(f"    Articles: {row['total_articles']:,}")
            print(f"    Date range: {row['earliest_date']} - {row['latest_date']}")
            print(f"    Unique sources: {row['unique_sources']:,}")


def create_daily_stats(bq):
    """Create daily aggregated statistics table."""
    if table_exists(bq, "daily_coverage_stats"):
        print("Table daily_coverage_stats already exists. Skipping.")
        return

    has_media_table = table_exists(bq, "media_classification")
    project = bq.project_id

    if has_media_table:
        media_join = f"""
        LEFT JOIN `{project}.gdelt.media_classification` m
          ON t.SourceCommonName = m.source"""
        media_type_col = "COALESCE(m.media_type, 'unknown') as media_type,"
        source_country_col = "COALESCE(m.country, 'unknown') as source_country,"
        group_by = "GROUP BY date, technology, media_type, source_country"
    else:
        print("  NOTE: media_classification table not found. Using 'unknown' for all.")
        print("  Run upload_media_sources.py later, then recreate this table.")
        media_join = ""
        media_type_col = "'unknown' as media_type,"
        source_country_col = "'unknown' as source_country,"
        group_by = "GROUP BY date, technology, media_type, source_country"

    query = f"""
    CREATE TABLE `{project}.gdelt.daily_coverage_stats` AS
    WITH base_stats AS (
      SELECT
        t.date_parsed as date,
        t.technology,
        {media_type_col}
        {source_country_col}

        -- Coverage volume
        COUNT(*) as article_count,
        COUNT(DISTINCT t.SourceCommonName) as unique_sources,

        -- Tone metrics (V2Tone field)
        AVG(CAST(SPLIT(t.V2Tone, ',')[OFFSET(0)] AS FLOAT64)) as avg_tone,
        STDDEV(CAST(SPLIT(t.V2Tone, ',')[OFFSET(0)] AS FLOAT64)) as tone_stddev,
        MIN(CAST(SPLIT(t.V2Tone, ',')[OFFSET(0)] AS FLOAT64)) as min_tone,
        MAX(CAST(SPLIT(t.V2Tone, ',')[OFFSET(0)] AS FLOAT64)) as max_tone,

        -- Positive/Negative scores
        AVG(CAST(SPLIT(t.V2Tone, ',')[OFFSET(1)] AS FLOAT64)) as avg_positive_score,
        AVG(CAST(SPLIT(t.V2Tone, ',')[OFFSET(2)] AS FLOAT64)) as avg_negative_score,

        -- Polarity
        AVG(CAST(SPLIT(t.V2Tone, ',')[OFFSET(3)] AS FLOAT64)) as avg_polarity,

        -- Activity and reference density
        AVG(CAST(SPLIT(t.V2Tone, ',')[OFFSET(4)] AS FLOAT64)) as avg_activity_density,
        AVG(CAST(SPLIT(t.V2Tone, ',')[OFFSET(5)] AS FLOAT64)) as avg_self_group_ref,

        -- Word count
        AVG(CAST(SPLIT(t.V2Tone, ',')[OFFSET(6)] AS FLOAT64)) as avg_wordcount

      FROM `{project}.gdelt.tech_coverage_sampled` t
      {media_join}
      WHERE t.technology IN ('nuclear', 'ai')
      {group_by}
    )
    SELECT
      *,
      -- Source concentration (Herfindahl-like): share of daily tech coverage
      POWER(
        article_count / SUM(article_count) OVER (PARTITION BY date, technology),
        2
      ) as source_concentration
    FROM base_stats
    """

    print("\n*** DAILY AGGREGATION ***")
    result = bq.safe_query(query, description="Create daily_coverage_stats")
    if result is not None:
        print("Created daily_coverage_stats. Validating...")
        validate_daily_stats(bq)


def validate_daily_stats(bq):
    """Validate the daily stats table."""
    project = bq.project_id
    query = f"""
    SELECT
      technology,
      media_type,
      COUNT(DISTINCT date) as days_covered,
      SUM(article_count) as total_articles,
      AVG(avg_tone) as overall_avg_tone
    FROM `{project}.gdelt.daily_coverage_stats`
    GROUP BY technology, media_type
    ORDER BY technology, media_type
    """
    df = bq.query_to_dataframe(query, description="Validate daily stats", auto_approve=True)
    if df is not None:
        print("\nDaily stats summary:")
        for _, row in df.iterrows():
            print(f"  {row['technology']} / {row['media_type']}:")
            print(f"    Days: {row['days_covered']}, Articles: {row['total_articles']:,}, Tone: {row['overall_avg_tone']:.3f}")


def create_monthly_stats(bq):
    """Create monthly aggregated table for long-term trend analysis."""
    if table_exists(bq, "monthly_coverage_stats"):
        print("Table monthly_coverage_stats already exists. Skipping.")
        return

    project = bq.project_id
    query = f"""
    CREATE TABLE `{project}.gdelt.monthly_coverage_stats` AS
    SELECT
      DATE_TRUNC(date, MONTH) as month,
      technology,
      media_type,
      source_country,

      SUM(article_count) as article_count,
      AVG(unique_sources) as avg_daily_sources,
      AVG(avg_tone) as avg_tone,
      STDDEV(avg_tone) as tone_volatility,
      AVG(avg_polarity) as avg_polarity,
      AVG(source_concentration) as avg_source_concentration

    FROM `{project}.gdelt.daily_coverage_stats`
    GROUP BY month, technology, media_type, source_country
    """

    result = bq.safe_query(query, description="Create monthly_coverage_stats")
    if result is not None:
        print("Created monthly_coverage_stats.")


def create_source_stats(bq):
    """Create source-level statistics table."""
    if table_exists(bq, "source_coverage_stats"):
        print("Table source_coverage_stats already exists. Skipping.")
        return

    has_media_table = table_exists(bq, "media_classification")
    project = bq.project_id

    if has_media_table:
        media_join = f"""
        LEFT JOIN `{project}.gdelt.media_classification` m
          ON t.SourceCommonName = m.source"""
        media_type_col = "COALESCE(m.media_type, 'unknown') as media_type,"
        country_col = "COALESCE(m.country, 'unknown') as country,"
        group_extra = ", media_type, country"
    else:
        media_join = ""
        media_type_col = "'unknown' as media_type,"
        country_col = "'unknown' as country,"
        group_extra = ", media_type, country"

    query = f"""
    CREATE TABLE `{project}.gdelt.source_coverage_stats` AS
    SELECT
      t.SourceCommonName as source,
      t.technology,
      {media_type_col}
      {country_col}

      COUNT(*) as total_articles,
      COUNT(DISTINCT t.date_parsed) as days_active,
      MIN(DATE) as first_article,
      MAX(DATE) as last_article,

      AVG(CAST(SPLIT(t.V2Tone, ',')[OFFSET(0)] AS FLOAT64)) as avg_tone,
      STDDEV(CAST(SPLIT(t.V2Tone, ',')[OFFSET(0)] AS FLOAT64)) as tone_stddev,
      AVG(CAST(SPLIT(t.V2Tone, ',')[OFFSET(6)] AS FLOAT64)) as avg_wordcount

    FROM `{project}.gdelt.tech_coverage_sampled` t
    {media_join}
    WHERE t.technology IN ('nuclear', 'ai')
    GROUP BY source, technology{group_extra}
    HAVING total_articles >= 10
    ORDER BY total_articles DESC
    """

    result = bq.safe_query(query, description="Create source_coverage_stats")
    if result is not None:
        print("Created source_coverage_stats.")


def main():
    print("=" * 60)
    print("WEEK 2: DATA EXTRACTION & AGGREGATION")
    print("=" * 60)

    bq = SafeBigQueryClient(max_cost_per_query=20.0)
    print(f"Connected to project: {bq.project_id}\n")

    # Ensure dataset exists
    ensure_dataset(bq)

    # Step 1: Main extraction (~$16)
    print("\n--- Step 1: Main Sampled Extraction ---")
    create_sampled_table(bq)

    if not table_exists(bq, "tech_coverage_sampled"):
        print("\nSampled table was not created. Cannot proceed with aggregation.")
        bq.print_spending_summary()
        return

    # Step 2: Daily aggregation (~$0.01)
    print("\n--- Step 2: Daily Aggregation ---")
    create_daily_stats(bq)

    # Step 3: Monthly aggregation (~$0.50)
    print("\n--- Step 3: Monthly Aggregation ---")
    create_monthly_stats(bq)

    # Step 4: Source-level stats (~$1)
    print("\n--- Step 4: Source-Level Statistics ---")
    create_source_stats(bq)

    # Summary
    bq.print_spending_summary()

    print("\nWeek 2 complete! Tables created:")
    print("  1. tech_coverage_sampled   (raw sampled data)")
    print("  2. daily_coverage_stats    (daily aggregates)")
    print("  3. monthly_coverage_stats  (monthly aggregates)")
    print("  4. source_coverage_stats   (per-source stats)")


if __name__ == "__main__":
    main()
