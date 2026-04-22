"""
Upload media source classifications to BigQuery.
Run this after you've classified sources in media_sources.csv.
"""

import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from bq_client import SafeBigQueryClient

from google.cloud import bigquery


def upload_media_sources(bq):
    """Upload the media_sources.csv to BigQuery as a reference table."""
    csv_path = os.path.join(os.path.dirname(__file__), "media_sources.csv")
    df = pd.read_csv(csv_path)

    print(f"Loaded {len(df)} classified sources from {csv_path}")
    print(f"  State: {len(df[df['media_type'] == 'state'])}")
    print(f"  Independent: {len(df[df['media_type'] == 'independent'])}")
    print(f"  Unknown: {len(df[df['media_type'] == 'unknown']) if 'unknown' in df['media_type'].values else 0}")

    table_id = f"{bq.project_id}.gdelt.media_classification"

    job_config = bigquery.LoadJobConfig(
        write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
        schema=[
            bigquery.SchemaField("source", "STRING"),
            bigquery.SchemaField("media_type", "STRING"),
            bigquery.SchemaField("country", "STRING"),
            bigquery.SchemaField("notes", "STRING"),
        ],
    )

    job = bq.client.load_table_from_dataframe(df, table_id, job_config=job_config)
    job.result()  # Wait for completion

    table = bq.client.get_table(table_id)
    print(f"\nUploaded to {table_id}: {table.num_rows} rows")


def main():
    print("=" * 60)
    print("UPLOAD MEDIA SOURCE CLASSIFICATIONS")
    print("=" * 60)

    bq = SafeBigQueryClient(max_cost_per_query=1.0)
    print(f"Connected to project: {bq.project_id}\n")

    # First, ensure the dataset exists
    dataset_id = f"{bq.project_id}.gdelt"
    try:
        bq.client.get_dataset(dataset_id)
        print(f"Dataset {dataset_id} exists.")
    except Exception:
        dataset = bigquery.Dataset(dataset_id)
        dataset.location = "US"
        bq.client.create_dataset(dataset)
        print(f"Created dataset {dataset_id}")

    upload_media_sources(bq)


if __name__ == "__main__":
    main()
