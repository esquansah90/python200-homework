# Week 9 Project Assignment
# Historical Weather Data Pipeline
# Location: Charlotte, North Carolina

import requests
from warmup_09 import get_client

# Extract

def fetch_weather_data():
    url = "https://archive-api.open-meteo.com/v1/archive"

    params = {
        "latitude": 35.23,
        "longitude": -80.84,
        "start_date": "2023-01-01",
        "end_date": "2023-12-31",
        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "precipitation_sum",
            "wind_speed_10m_max"
        ],
        "timezone": "America/New_York"
    }

    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()

    data = response.json()

    print("Weather data fetched successfully!")
    print(f"Location: Charlotte, North Carolina")
    print(f"Number of days: {len(data['daily']['time'])}")

    return data

# Transform

def transform_weather_data(data):
    daily = data["daily"]

    records = []

    for i in range(len(daily["time"])):
        record = {
            "date": daily["time"][i],
            "temperature_2m_max": daily["temperature_2m_max"][i],
            "temperature_2m_min": daily["temperature_2m_min"][i],
            "precipitation_sum": daily["precipitation_sum"][i],
            "wind_speed_10m_max": daily["wind_speed_10m_max"][i]
        }

        records.append(record)

    print(f"Total records transformed: {len(records)}")

    print("First record:")
    print(records[0])

    print("Last record:")
    print(records[-1])

    return records

# Expected number of records: 365 because 2023
# was not a leap year.
#
# Actual number of records transformed: 365.
# The expected and actual counts match.
# No daily records were missing during transformation.


# Load

def load_weather_data(supabase, records):
    response = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    print(f"Records loaded into Supabase: {len(response.data)}")

# Idempotency Test

def count_records(supabase):
    response = (
        supabase.table("weather_raw")
        .select("*", count="exact")
        .limit(1)
        .execute()
    )

    return response.count

# Idempotency test results:
# Total rows before loading: 366
# Total rows after loading: 366
#
# Running the pipeline again did not create duplicate
# records because upsert() uses date as the conflict column.
#
# The table contains 365 historical weather records
# and one test record from the warmup assignment.
#
# The unchanged row count confirms that the pipeline
# can be rerun without creating duplicate records.

# Verification

def verify_weather_data(supabase):
    total_rows = count_records(supabase)

    earliest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=False)
        .limit(1)
        .execute()
    )

    latest = (
        supabase.table("weather_raw")
        .select("date")
        .order("date", desc=True)
        .limit(1)
        .execute()
    )

    july_fourth = (
        supabase.table("weather_raw")
        .select("*")
        .eq("date", "2023-07-04")
        .execute()
    )

    print("\n--- Data Verification ---")
    print(f"Total rows: {total_rows}")
    print(f"Earliest date: {earliest.data[0]['date']}")
    print(f"Latest date: {latest.data[0]['date']}")

    print("Weather record for July 4, 2023:")

    if july_fourth.data:
        print(july_fourth.data[0])
    else:
        print("No record found for July 4, 2023.")


# Run and Test Functions

if __name__ == "__main__":
    supabase = get_client()

    print(f"Total rows before loading: {count_records(supabase)}")

    weather_data = fetch_weather_data()

    records = transform_weather_data(weather_data)

    load_weather_data(supabase, records)

    print(f"Total rows after loading: {count_records(supabase)}")

    verify_weather_data(supabase)

# video: https://youtu.be/TnlGCjCvXug