# Week 11: Cloud ETL Capstone

import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow

from weather_model import WeatherClassifier


# Configuration

BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")

# Initialize API clients
supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_KEY"]
)

openai_client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"]
)

# Machine learning model path
MODEL_PATH = BASE_DIR / "models" / "weather_classifier.pkl"

# Weather API configuration
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"

CITY = "Charlotte"
LATITUDE = 35.23
LONGITUDE = -80.84

START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

FEATURES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "precipitation_sum",
    "wind_speed_10m_max"
]

# Task 1: Extract weather data

@task(retries=2, retry_delay_seconds=10)
def extract():
    print(f"Extracting weather data for {CITY}...")

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": ",".join(FEATURES),
        "timezone": "America/New_York"
    }

    response = requests.get(
        WEATHER_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    daily = response.json()["daily"]

    records = []

    for i, date in enumerate(daily["time"]):
        record = {"date": date}

        for feature in FEATURES:
            record[feature] = daily[feature][i]

        records.append(record)

    print(f"Extracted {len(records)} weather records.")

    return records

# Task 2: Load raw weather data

@task(retries=2, retry_delay_seconds=5)
def load_raw(records):
    print("Loading raw weather records into Supabase...")

    result = (
        supabase.table("weather_raw")
        .upsert(records, on_conflict="date")
        .execute()
    )

    loaded_count = len(result.data)

    print(f"Upserted {loaded_count} raw weather records.")

    return loaded_count

# LLM prompt configuration

SYSTEM_PROMPT = (
    "You are a running weather assistant. "
    "Write exactly one sentence recommending whether "
    "a person should run outdoors based on the weather "
    "conditions and machine learning prediction provided. "
    "Keep the recommendation practical, specific, and "
    "consistent with the prediction. "
    "Do not invent weather conditions."
)


def make_user_message(record, prediction):
    recommendation = (
        "Good for running"
        if prediction.label == "good"
        else "Not ideal for running"
    )

    return (
        f"Date: {record['date']}\n"
        f"Maximum temperature: "
        f"{record['temperature_2m_max']} degrees Celsius\n"
        f"Minimum temperature: "
        f"{record['temperature_2m_min']} degrees Celsius\n"
        f"Precipitation: {record['precipitation_sum']} mm\n"
        f"Maximum wind speed: "
        f"{record['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {recommendation}\n"
        f"Probability of good running conditions: "
        f"{prediction.probability:.0%}"
    )

# Task 3: Transform weather records

@task
def transform(records):
    print("Starting weather transformation...")

    # Retrieve dates that have already been enriched
    existing_records = (
        supabase.table("weather_enriched")
        .select("date")
        .execute()
        .data
    )

    existing_dates = {
        record["date"] for record in existing_records
    }

    # Process only records that have not been enriched
    new_records = [
        record for record in records
        if record["date"] not in existing_dates
    ]

    print(f"Total input records: {len(records)}")
    print(f"Existing enriched dates: {len(existing_dates)}")
    print(f"Records skipped: {len(records) - len(new_records)}")
    print(f"New records to process: {len(new_records)}")

    if not new_records:
        print("No new records require enrichment.")
        return []

    # Load the machine learning model
    classifier = WeatherClassifier(str(MODEL_PATH))

    # Generate machine learning predictions
    predictions = classifier.predict(new_records)

    enrichment_records = []

    # Combine ML predictions with LLM recommendations
    for i, (record, prediction) in enumerate(
        zip(new_records, predictions), start=1
    ):
        good_for_running = prediction.label == "good"

        confidence = round(
            float(prediction.probability), 4
        )

        try:
            response = openai_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": make_user_message(
                            record, prediction
                        )
                    }
                ],
                max_tokens=100
            )

            summary = response.choices[0].message.content

            summary = (
                (summary or "").strip()
                or "Recommendation unavailable."
            )

        except Exception as error:
            print(f"LLM error for {record['date']}: {error}")
            summary = "Recommendation unavailable."

        # Create the enriched record
        enrichment_records.append({
            "date": record["date"],
            "good_for_running": good_for_running,
            "confidence": confidence,
            "llm_summary": summary
        })

        # Report progress every 50 records
        if i % 50 == 0:
            print(
                f"Enriched {i}/{len(new_records)} records."
            )

    print(
        f"Transformation complete: "
        f"{len(enrichment_records)} records enriched."
    )

    return enrichment_records

# Task 4: Load enriched weather records

@task(retries=2, retry_delay_seconds=5)
def load_enriched(enrichment_records):

    if not enrichment_records:
        print("No new enriched records to load.")
        return 0

    print("Loading enriched records into Supabase...")

    result = (
        supabase.table("weather_enriched")
        .upsert(enrichment_records, on_conflict="date")
        .execute()
    )

    loaded_count = len(result.data)

    print(f"Upserted {loaded_count} enriched records.")

    return loaded_count

# Main ETL pipeline

@flow(log_prints=True)
def weather_etl_pipeline():

    print("Starting Cloud ETL pipeline...")
    print(f"Location: {CITY}")
    print(f"Date range: {START_DATE} to {END_DATE}")

    # Step 1: Extract weather data
    raw_records = extract()

    # Step 2: Load raw data into Supabase
    raw_count = load_raw(raw_records)

    # Step 3: Transform and enrich weather records
    enrichment_records = transform(raw_records)

    # Step 4: Load enriched records into Supabase
    enriched_count = load_enriched(enrichment_records)

    # Pipeline summary
    print("ETL pipeline completed successfully.")
    print(f"Records extracted: {len(raw_records)}")
    print(f"Raw records upserted: {raw_count}")
    print(f"New enriched records loaded: {enriched_count}")


if __name__ == "__main__":
    weather_etl_pipeline()

# video: https://youtu.be/cjVBXDRCIAQ