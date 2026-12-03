# Week 9 Warmup Assignment

import os
from datetime import date
from dotenv import load_dotenv
from supabase import create_client


# Supabase Connection

# Q1
# Supabase-py needs the project URL and the anon API key
# to connect to a Supabase project.

# The project URL identifies the database project, while
# the API key allows the Python application to access it
# according to its permissions.

# These can be found in the Supabase dashboard under
# Project Settings and API settings.

# Credentials should not be hardcoded because they could
# be exposed when the code is uploaded to GitHub.
# Instead, they should be stored in a .env file that
# is excluded from version control using .gitignore.


# Q2

def get_client():
    load_dotenv()

    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")

    if not url or not key:
        raise ValueError("Missing Supabase URL or API key in .env file.")

    return create_client(url, key)


# Q3
# Row Level Security (RLS) is a database security feature
# that controls which rows a user can read, insert,
# update, or delete based on defined security policies.

# We disabled RLS for this course to simplify database
# operations and allow our Python scripts to read and
# write data without configuring security policies.

# In a real-world application, such as a banking or
# healthcare system, RLS should be enabled to ensure
# that users can only access records they are authorized
# to view or modify.


# CRUD Operations

# Q1

def insert_test_record(supabase):
    record = {
        "date": date.today().isoformat(),
        "temperature_2m_max": 18.5,
        "temperature_2m_min": 8.2,
        "precipitation_sum": 2.5,
        "wind_speed_10m_max": 15.0
    }

    response = supabase.table("weather_raw").insert(record).execute()

    print("Record inserted successfully!")
    print(response.data)


# The first execution successfully inserted a weather record.

# Running the function a second time produced error 23505
# because the date is the primary key and must be unique.

# To avoid this error, we can use upsert() instead of
# insert(), with date as the conflict column.
# This will insert a new record if the date does not exist
# or update the existing record if the date already exists.

# Q2

def get_records_by_date_range(supabase, start, end):
    response = (
        supabase.table("weather_raw")
        .select("*")
        .gte("date", start)
        .lte("date", end)
        .execute()
    )

    return response.data

# Q3

# insert() adds a new record to the database but produces
# an error if the primary key already exists.

# upsert() inserts a new record if the primary key does
# not exist or updates the record if it already exists.

# An example of using insert() is registering a new
# customer whose customer ID must be unique.

# An example of using upsert() is loading daily weather
# data repeatedly without creating duplicate records.

def safe_upsert(supabase, records):
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print(f"Rows affected: {len(response.data)}")

# Idempotency

# Q1

# Idempotency means that running the same operation
# multiple times produces the same intended final result.

# It is important in data pipelines because pipelines
# may fail due to network issues, server errors, or
# other unexpected problems.

# For example, if a pipeline needs to load 365 weather
# records but crashes after inserting 200 records,
# restarting it with insert() could cause duplicate
# records or primary key errors.

# Using upsert() allows the pipeline to update the
# existing 200 records and insert the remaining 165
# records without creating duplicates.

# This makes the pipeline more reliable and allows
# it to recover safely from failures.

# Run and Test Functions

if __name__ == "__main__":
    supabase = get_client()

    records = get_records_by_date_range(
        supabase, "2026-11-01", "2026-11-30"
    )

    print("Records within the date range:")
    print(records)

    safe_upsert(supabase, records)