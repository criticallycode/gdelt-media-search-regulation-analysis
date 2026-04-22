"""
SafeBigQueryClient - Cost-controlled wrapper for BigQuery queries.
Performs dry-run cost estimates before executing, enforces per-query limits,
and tracks cumulative spending across the session.
"""

from google.cloud import bigquery
import os

DEFAULT_PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT", "your-project-id")


class SafeBigQueryClient:
    COST_PER_GB = 0.005  # $5 per TB = $0.005 per GB

    def __init__(self, project_id=None, max_cost_per_query=5.0):
        self.project_id = (
            project_id
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
            or DEFAULT_PROJECT_ID
        )

        if not self.project_id:
            raise ValueError(
                "No project ID found. Set GOOGLE_CLOUD_PROJECT env var, "
                "pass project_id, or configure gcloud."
            )

        self.client = bigquery.Client(project=self.project_id)
        self.max_cost_per_query = max_cost_per_query
        self.total_spent = 0.0
        self.query_log = []

    def estimate_cost(self, query):
        """Estimate query cost via dry run without actually executing."""
        job_config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
        query_job = self.client.query(query, job_config=job_config)

        bytes_processed = query_job.total_bytes_processed
        gb_processed = bytes_processed / (1024 ** 3)
        estimated_cost = gb_processed * self.COST_PER_GB

        return {
            "bytes": bytes_processed,
            "gb": round(gb_processed, 2),
            "cost": round(estimated_cost, 4),
        }

    def safe_query(self, query, description="", max_cost_override=None, auto_approve=False):
        """
        Run a query with cost estimation and optional user approval.

        Args:
            query: SQL query string
            description: Human-readable description of what this query does
            max_cost_override: Override the default per-query cost limit
            auto_approve: Skip confirmation prompt if True

        Returns:
            BigQuery RowIterator results, or None if cancelled/blocked
        """
        estimate = self.estimate_cost(query)
        cost_limit = max_cost_override or self.max_cost_per_query

        print(f"\n{'=' * 60}")
        if description:
            print(f"  Query: {description}")
        print(f"  Data to process: {estimate['gb']:.2f} GB")
        print(f"  Estimated cost:  ${estimate['cost']:.4f}")
        print(f"  Total spent:     ${self.total_spent:.4f}")
        print(f"{'=' * 60}")

        if estimate["cost"] > cost_limit:
            print(f"BLOCKED: Query cost ${estimate['cost']:.4f} exceeds limit ${cost_limit:.2f}")
            return None

        if not auto_approve and estimate["cost"] > 0.10:
            approval = input(f"Proceed with query costing ~${estimate['cost']:.2f}? (y/n): ")
            if approval.lower() != "y":
                print("Query cancelled by user.")
                return None

        print("Running query...")
        try:
            query_job = self.client.query(query)
            results = query_job.result()

            actual_bytes = query_job.total_bytes_processed
            actual_cost = (actual_bytes / (1024 ** 3)) * self.COST_PER_GB
            self.total_spent += actual_cost

            self.query_log.append({
                "description": description,
                "estimated_cost": estimate["cost"],
                "actual_cost": round(actual_cost, 4),
            })

            print(f"Query completed. Actual cost: ${actual_cost:.4f}")
            print(f"Cumulative spend: ${self.total_spent:.4f}\n")
            return results

        except Exception as e:
            print(f"Query failed: {e}")
            return None

    def query_to_dataframe(self, query, description="", **kwargs):
        """Run a safe query and return results as a pandas DataFrame."""
        results = self.safe_query(query, description=description, **kwargs)
        if results is None:
            return None
        return results.to_dataframe()

    def print_spending_summary(self):
        """Print a summary of all queries and total spending."""
        print(f"\n{'=' * 60}")
        print("SPENDING SUMMARY")
        print(f"{'=' * 60}")
        for i, entry in enumerate(self.query_log, 1):
            print(f"  {i}. {entry['description'] or 'unnamed'}: ${entry['actual_cost']:.4f}")
        print(f"{'=' * 60}")
        print(f"  TOTAL: ${self.total_spent:.4f}")
        print(f"{'=' * 60}\n")
