# Week 10: Double-Transform Pipeline

import os
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client
from openai import OpenAI
from prefect import task, flow
from weather_model import WeatherClassifier


# Load environment variables
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


# Initialize Supabase client
supabase = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_KEY"]
)


# Initialize OpenAI client
openai_client = OpenAI(
    api_key=os.environ["OPENAI_API_KEY"]
)


# Load the trained ML classifier
classifier = WeatherClassifier(
    str(BASE_DIR / "models" / "weather_classifier.pkl")
)

# Task 1

@task
def read_unprocessed():
    raw_rows = supabase.table("weather_raw").select("*").execute().data

    enriched_rows = (
        supabase.table("weather_enriched")
        .select("date")
        .execute()
        .data
    )

    already_done = {row["date"] for row in enriched_rows}

    to_process = [
        row for row in raw_rows
        if row["date"] not in already_done
    ]

    print(f"Total raw records: {len(raw_rows)}")
    print(f"Already enriched: {len(already_done)}")
    print(f"Records to process: {len(to_process)}")

    return to_process

# Task 2

@task
def classify_records(raw_records):
    if not raw_records:
        return []

    predictions = classifier.predict(raw_records)

    classified_records = []

    for row, pred in zip(raw_records, predictions):
        classified_records.append({
            "date": row["date"],
            "good_for_running": pred.label == "good",
            "confidence": round(pred.probability, 4),
            "llm_summary": None
        })

    good_count = sum(
        1 for record in classified_records
        if record["good_for_running"]
    )

    probabilities = [
        record["confidence"]
        for record in classified_records
    ]

    print(f"Total classified records: {len(classified_records)}")
    print(f"Good for running: {good_count}")
    print(f"Not good for running: {len(classified_records) - good_count}")
    print(f"Confidence range: {min(probabilities):.4f} - {max(probabilities):.4f}")

    return classified_records

# System prompt for LLM enrichment

SYSTEM_PROMPT = (
    "You are writing a one-sentence running recommendation "
    "for a daily weather summary app. "
    "You will receive weather conditions for a single day "
    "and a machine learning prediction about whether the "
    "day is good for running. "
    "Write exactly one sentence that is direct, practical, "
    "and specific to the weather conditions. "
    "Keep the recommendation consistent with the model's "
    "prediction and do not invent weather conditions. "
    "Do not use bullet points, headers, or phrases like "
    "'Based on the data'."
)

def make_user_message(row, good_for_running, confidence):
    prediction_text = (
        "good for running"
        if good_for_running
        else "not ideal for running"
    )

    return (
        f"Date: {row['date']}\n"
        f"High: {row['temperature_2m_max']}°C\n"
        f"Low: {row['temperature_2m_min']}°C\n"
        f"Precipitation: {row['precipitation_sum']} mm\n"
        f"Max wind speed: {row['wind_speed_10m_max']} km/h\n"
        f"Model prediction: {prediction_text}\n"
        f"Probability of good running conditions: {confidence:.0%}"
    )

# Task 3

@task
def enrich_records(raw_records, classified_records):
    by_date = {
        row["date"]: row for row in raw_records
    }

    for i, record in enumerate(classified_records, start=1):
        raw = by_date[record["date"]]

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
                            raw,
                            record["good_for_running"],
                            record["confidence"]
                        )
                    }
                ],
                max_tokens=100
            )

            summary = response.choices[0].message.content

            record["llm_summary"] = (
                (summary or "").strip()
                or "Recommendation unavailable."
            )

        except Exception as e:
            print(f"LLM error for {record['date']}: {e}")
            record["llm_summary"] = "Recommendation unavailable."

        if i % 50 == 0:
            print(f"Enriched {i}/{len(classified_records)} records")

    print(f"Total enriched records: {len(classified_records)}")

    return classified_records

# Task 4

@task
def load_records(enriched_records):
    if not enriched_records:
        print("No records to load.")
        return 0

    result = (
        supabase.table("weather_enriched")
        .upsert(enriched_records, on_conflict="date")
        .execute()
    )

    loaded_count = len(result.data)

    print(f"Records upserted: {loaded_count}")

    return loaded_count

# Verify enriched records in Supabase

def verify_results():
    total_count = (
        supabase.table("weather_enriched")
        .select("date", count="exact")
        .limit(1)
        .execute()
        .count
    )

    sample_rows = (
        supabase.table("weather_enriched")
        .select("date,good_for_running,confidence,llm_summary")
        .order("date")
        .limit(5)
        .execute()
        .data
    )

    good_count = (
        supabase.table("weather_enriched")
        .select("date", count="exact")
        .eq("good_for_running", True)
        .limit(1)
        .execute()
        .count
    )

    print("\n--- Verification Results ---")
    print(f"Total enriched records: {total_count}")
    print(f"Good for running: {good_count}")
    print(f"Not good for running: {total_count - good_count}")

    print("\n--- Five Sample Records ---")

    for row in sample_rows:
        print(f"\nDate: {row['date']}")
        print(f"Good for running: {row['good_for_running']}")
        print(f"Confidence: {row['confidence']}")
        print(f"LLM summary: {row['llm_summary']}")

# Prefect flow for the double-transform pipeline

@flow(log_prints=True)
def double_transform_flow():
    print("Starting double-transform pipeline...")

    # Task 1: Read unprocessed records
    raw_records = read_unprocessed()

    if not raw_records:
        print("No new records to process.")
        verify_results()
        return

    # Task 2
    classified_records = classify_records(raw_records)

    # Task 3
    enriched_records = enrich_records(
        raw_records,
        classified_records
    )

    # Task 4
    loaded_count = load_records(enriched_records)

    print(f"Pipeline completed. Records loaded: {loaded_count}")

    verify_results()


if __name__ == "__main__":
    double_transform_flow()


# LLM Recommendation Evaluation

# I reviewed five sample recommendations and compared them
# with the original weather conditions and ML predictions.
# All five recommendations were consistent with the model's
# predictions and followed the one-sentence requirement.

# A particularly good recommendation was for 2023-01-03.
# The LLM mentioned the high temperature of 20.4°C and
# precipitation of 14.8 mm. It correctly explained why
# the wet conditions made the day unsuitable for running.
# The recommendation was specific and supported by the data.

# A weaker recommendation was for 2023-01-02.
# Although it agreed with the ML prediction, it described
# the winds as calm when the maximum wind speed was
# 12.2 km/h. It also included unnecessary motivational
# language instead of mentioning the absence of precipitation.

# Overall, the LLM successfully translated structured weather
# data and ML predictions into readable recommendations.
# The additional SQL quality check found zero missing,
# empty, or fallback recommendations among all 366 records.
# However, reviewing five samples does not guarantee that
# every generated recommendation is accurate.

# Final Reflection

# The trained ML classifier was applied to weather data
# from Charlotte, North Carolina, which is different from
# the location used to train the original model. Differences
# in climate and weather patterns could affect the model's
# ability to generalize to the new dataset. Although the model
# successfully classified all 366 records, labeled testing
# data would be needed to evaluate its actual accuracy.

# The LLM cannot directly override the ML prediction because
# it only generates the llm_summary field. However, it could
# produce a recommendation that contradicts the prediction
# if it does not follow the prompt correctly.

# Processing 50,000 records would significantly increase
# execution time and API costs. Based on the current execution
# time, sequential LLM enrichment could take over 10 hours.
# I would improve the pipeline by implementing pagination,
# batch processing, concurrent API requests, retry mechanisms,
# and checkpointing. Incremental processing would also help
# reduce unnecessary API calls and improve efficiency.

# Video:  https://youtu.be/ChLCTmlN6z4