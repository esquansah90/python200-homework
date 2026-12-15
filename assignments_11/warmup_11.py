# Week 11: Cloud ETL Capstone

from prefect import task, get_run_logger


# Section 1: Prefect

# Question 1:
# What is the difference between @task and @flow?
# Would a Celsius-to-Fahrenheit conversion helper
# need to be a Prefect task?

# A @task represents an individual unit of work within
# a pipeline. Prefect can track its execution, record
# its state, capture logs, and retry it if it fails.

# A @flow organizes and coordinates tasks to create
# a complete workflow.

# A simple Celsius-to-Fahrenheit conversion does not
# need to be a Prefect task because it is a small,
# predictable calculation that does not involve an
# external service or require independent monitoring
# or retries. A regular Python function is sufficient.


# Question 2:
# Write the decorator for a task called call_api
# that retries three times with a 30-second delay.

@task(retries=3, retry_delay_seconds=30)
def call_api():
    pass


# Question 3:
# Extract and load_raw completed, transform failed,
# and load_enriched never ran. Where would you look
# to identify the problem?

# I would open the Prefect UI and select the failed
# flow run. I would then locate the transform task
# and examine its logs and traceback.

# The traceback would help me identify the exception
# type, error message, and line of code where the
# failure occurred. This would help me determine
# whether the problem came from the model, API,
# database, or another part of the transformation.

=
# Section 2: Production-Ready Patterns

# Question 1:
# Why use raise_for_status() instead of printing
# an error when an API returns HTTP 500?

# raise_for_status() raises an exception when the
# server returns an unsuccessful HTTP status such
# as 500.

# This allows Prefect to recognize that the task
# failed and retry it according to its configuration.

# Simply printing an error does not stop execution.
# The pipeline might continue processing invalid
# or incomplete data, causing downstream failures
# or incorrect database records.


# Question 2:
# Why use upsert instead of insert when restarting
# a pipeline that previously failed?

# Upsert allows the pipeline to insert new records
# or update existing records based on the date.

# If the pipeline is restarted after a failure,
# previously saved records can be updated instead
# of duplicated.

# A regular insert could cause duplicate records
# or primary key constraint errors. Upsert makes
# repeated pipeline runs safer and more reliable.


# Question 3:
# Write a Prefect task that uses get_run_logger()
# to log the number of enrichment records.

@task
def log_enrichment(enrichment_records):
    logger = get_run_logger()
    logger.info(f"Enrichment records: {len(enrichment_records)}")


# Question 4:
# How does the incremental check contribute to
# idempotency? What happens if it is removed?

# The incremental check identifies records that
# have already been enriched and processes only
# records that have not been completed.

# This helps make the pipeline idempotent because
# rerunning it does not unnecessarily change
# previously enriched records.

# Without this check, the pipeline would classify
# every record and send repeated requests to the
# OpenAI API. This would increase processing time
# and API costs.

# The LLM might also generate different summaries
# for the same weather conditions. Although upsert
# would prevent duplicate dates, existing summaries
# could still be overwritten.