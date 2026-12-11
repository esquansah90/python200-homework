# Week 10: Warmup Exercises

# Part 1: ML vs. LLM in Pipelines

# Question 1

# The ML classifier analyzes numerical weather data and predicts
# whether a day is good for running or not. It also produces a
# probability score. The LLM uses the weather conditions and the
# ML prediction to generate a human-readable recommendation.

# The ML classifier is suitable for this task because it was
# trained on structured weather data to recognize patterns and
# make predictions. The LLM is suitable for generating
# recommendations because it can understand and produce natural
# language.

# If we used the LLM to make the binary prediction, the results
# could be less consistent, more expensive, and slower.
# If we used our ML classifier to write the recommendation,
# it would not work because the classifier was trained to
# predict categories, not generate natural language.

# Question 2

# 1. Converting a date string to day-of-week:
# I would use deterministic code because the day of the week
# can be calculated using Python's datetime library.

# 2. Classifying a job posting based on freeform text:
# I would use an LLM because it can understand natural language
# and identify the experience level described in a job posting.

# 3. Predicting customer churn:
# I would use a trained ML model because it can learn patterns
# from the 15 numeric features and labeled training data.

# 4. Normalizing inconsistent city names:
# I would use deterministic code because a mapping dictionary
# can convert known variations to a standard city name.

# 5. Summing a column of revenue figures:
# I would use deterministic code because addition follows
# fixed mathematical rules and does not require prediction.

# Question 3

# Incremental processing means processing only new records or
# records that have not already been processed. In this pipeline,
# we compare the dates in weather_raw with the dates in
# weather_enriched to determine which records need enrichment.

# Incremental processing is important because it reduces API
# costs, execution time, and unnecessary computations.

# If the script reprocessed all 365 records every time it ran,
# it would make unnecessary LLM API calls and increase costs.
# Although upsert prevents duplicate dates, reprocessing could
# overwrite existing recommendations with different LLM responses.
# Incremental processing helps preserve existing results and
# makes the pipeline more efficient and consistent.

# Part 2: Prompt Design

# Prompt Question 1

ALTERNATIVE_SYSTEM_PROMPT = (
    "You are writing a running recommendation for a daily "
    "weather summary app. You will receive weather conditions "
    "and a machine learning prediction about whether the day "
    "is good for running. "
    "Write exactly two sentences. "
    "The first sentence must state whether the day is good "
    "for running based on the model's prediction. "
    "The second sentence must explain the reasoning using "
    "the provided weather conditions. "
    "Be clear, practical, and specific. "
    "Do not use bullet points or headers."
)

# The validation logic should be modified to check that the
# response contains exactly two sentences instead of one.
# Empty responses and responses containing fewer or more
# than two sentences should be rejected. If validation fails,
# the pipeline should use a fallback recommendation or retry
# the API request.

# Prompt Question 2

import time


def call_with_retry(client, messages, max_retries=3):
    for attempt in range(max_retries + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=100
            )
            return response

        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")

            if attempt < max_retries:
                time.sleep(2)

    return None


# This retry pattern is useful in production pipelines because
# temporary network errors or API failures can interrupt processing.
# Retrying failed requests improves reliability and prevents
# temporary errors from stopping the entire pipeline.
# Returning None allows the pipeline to handle permanent
# failures gracefully.