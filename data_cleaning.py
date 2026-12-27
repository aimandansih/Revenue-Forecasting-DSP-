
import pandas as pd
import numpy as np
from pathlib import Path

# ============================================================
# REAL DATASET - DATA CLEANING
# ============================================================

# 1. DEFINE PATH

data_folder = Path("D:/AIMAN/DSP/Dataset/RealData")

output_folder = data_folder / "cleaned"

output_folder.mkdir(parents=True, exist_ok=True)

# Read original CSV files only
csv_files = list(data_folder.glob("*.csv"))

print("Total Original CSV Files:", len(csv_files))


# ============================================================
# 2. STANDARD DATASET STRUCTURE
# ============================================================

standard_columns = [
    "post_id",
    "date",
    "platform",
    "language",
    "topic",
    "text",
    "clean_text",
    "sentiment",
    "sentiment_score",
    "likes",
    "comments",
    "shares",
    "retweets",
    "reach",
    "impressions",
    "source_dataset"
]


# ============================================================
# 3. PROCESS EACH DATASET
# ============================================================

for file in csv_files:

    filename = file.name
    dataset_name = file.stem

    print("\n" + "=" * 60)
    print("PROCESSING:", dataset_name)
    print("=" * 60)

    # Read AI ID as string
    if filename == "tweets_ai.csv":

        df = pd.read_csv(
            file,
            low_memory=False,
            dtype={"id": "string"}
        )

    else:
        df = pd.read_csv(file, low_memory=False)

    original_records = len(df)

    # --------------------------------------------------------
    # 4. STANDARDIZE COLUMNS
    # --------------------------------------------------------

    cleaned = pd.DataFrame(index=df.index)

    for col in standard_columns:
        cleaned[col] = pd.NA

    # --------------------------------------------------------
    # DATASET A: AI TWEETS
    # --------------------------------------------------------

    if "tweet" in df.columns:

        cleaned["post_id"] = df["id"].astype("string")

        cleaned["date"] = pd.to_datetime(
            df["date"],
            dayfirst=True,
            errors="coerce"
        )

        cleaned["platform"] = "Twitter/X"

        cleaned["language"] = df["language"].replace({
            "en": "English",
            "ms": "Malay"
        })

        cleaned["text"] = df["tweet"]

        cleaned["likes"] = df["likes_count"]
        cleaned["comments"] = df["replies_count"]
        cleaned["retweets"] = df["retweets_count"]

    # --------------------------------------------------------
    # DATASET B: ENGAGEMENT
    # --------------------------------------------------------

    elif "TweetID" in df.columns:

        cleaned["post_id"] = df["TweetID"].astype("string")

        cleaned["platform"] = "Twitter/X"

        cleaned["language"] = df["Lang"].replace({
            "en": "English",
            "ms": "Malay"
        })

        cleaned["text"] = df["text"]

        cleaned["likes"] = df["Likes"]
        cleaned["retweets"] = df["RetweetCount"]
        cleaned["reach"] = df["Reach"]

        cleaned["sentiment_score"] = df["Sentiment"]

    # --------------------------------------------------------
    # DATASET C: MALAYSIA SENTIMENT CORPUS
    # --------------------------------------------------------

    
# MSE Corpus and MSE IT-filtered


    # --------------------------------------------------------
    # DATASET C: MALAYSIA SENTIMENT CORPUS
    # --------------------------------------------------------

    elif "Tweets" in df.columns and "Sentiment (All)" in df.columns:

        cleaned["post_id"] = [
            f"MSE_{i:06d}" for i in range(1, len(df) + 1)
        ]

        cleaned["text"] = df["Tweets"]

        cleaned["sentiment"] = (
            df["Sentiment (All)"]
            .astype("string")
            .str.strip()
            .str.capitalize()
        )

        # Use IT_Category if available
        if "IT_Category" in df.columns:
            cleaned["topic"] = df["IT_Category"]

            cleaned["source_dataset"] = "MSE_IT_Filtered"

        else:
            cleaned["source_dataset"] = "MSE_Corpus"



    # --------------------------------------------------------
    # 5. CLEAN TEXT
    # --------------------------------------------------------

    cleaned["text"] = (
        cleaned["text"]
        .astype("string")
        .str.strip()
    )

    cleaned = cleaned.dropna(subset=["text"])

    cleaned = cleaned[
        cleaned["text"].str.len() > 0
    ]

    # --------------------------------------------------------
    # 6. CONVERT ENGAGEMENT TO NUMERIC
    # --------------------------------------------------------

    engagement_columns = [
        "likes",
        "comments",
        "shares",
        "retweets",
        "reach",
        "impressions",
        "sentiment_score"
    ]

    for col in engagement_columns:

        cleaned[col] = pd.to_numeric(
            cleaned[col].astype("string").str.replace(
                ",", "", regex=False
            ),
            errors="coerce"
        )

    # --------------------------------------------------------
    # 7. STANDARDIZE SENTIMENT
    # --------------------------------------------------------

    cleaned["sentiment"] = (
        cleaned["sentiment"]
        .astype("string")
        .str.strip()
        .str.capitalize()
    )

    # --------------------------------------------------------
    # 8. REMOVE DUPLICATE RECORDS
    # --------------------------------------------------------

    before_duplicates = len(cleaned)

    cleaned = cleaned.drop_duplicates(
        subset=["post_id", "text"],
        keep="first"
    )

    removed_duplicates = before_duplicates - len(cleaned)

    # --------------------------------------------------------
    # 9. ADD SOURCE INFORMATION
    # --------------------------------------------------------

    cleaned["source_dataset"] = dataset_name

    # --------------------------------------------------------
    # 10. SAVE CLEANED DATASET
    # --------------------------------------------------------

    output_file = output_folder / f"{dataset_name}_cleaned.csv"

    cleaned.to_csv(output_file, index=False)

    # --------------------------------------------------------
    # 11. DISPLAY CLEANING SUMMARY
    # --------------------------------------------------------

    print("\n========== CLEANING SUMMARY ==========")

    print("Original Records:", original_records)
    print("Records After Cleaning:", len(cleaned))
    print("Removed Duplicate Records:", removed_duplicates)

    print(
        "Removed Empty Text Records:",
        original_records - before_duplicates
    )

    print("\nFinal Dataset Shape:", cleaned.shape)

    print("\nFinal Columns:")
    print(cleaned.columns.tolist())

    print("\nMissing Values:")
    print(cleaned.isnull().sum())

    print("\nSaved:", output_file)


# ============================================================
# COMPLETED
# ============================================================

print("\n" + "=" * 60)
print("ALL DATASETS CLEANING COMPLETED")
print("=" * 60)
