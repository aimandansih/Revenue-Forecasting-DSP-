
import pandas as pd
import re
from pathlib import Path
import html

# ========================================================
# 1. DEFINE FOLDER PATHS
# ========================================================

data_folder = Path("D:/AIMAN/DSP/Dataset/RealData")

input_folder = data_folder / "filtered"
output_folder = data_folder / "preprocessed"

output_folder.mkdir(parents=True, exist_ok=True)


# ========================================================
# 2. TEXT CLEANING FUNCTION
# ========================================================

def clean_text(text):

    if pd.isna(text):
        return ""

    text = str(text)

    # Convert HTML entities
    text = html.unescape(text)

    # Convert to lowercase
    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove usernames / mentions
    text = re.sub(r"@\w+", " ", text)

    # Remove hashtag symbol but retain the word
    text = re.sub(r"#(\w+)", r"\1", text)

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Keep letters, numbers and whitespace
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ========================================================
# 3. PROCESS FILTERED DATASETS
# ========================================================

csv_files = list(input_folder.glob("*_filtered.csv"))

print("Total Filtered CSV Files:", len(csv_files))

for file in csv_files:

    print("\n" + "=" * 60)
    print("PROCESSING:", file.name)
    print("=" * 60)

    df = pd.read_csv(file)

    original_records = len(df)

    # Apply text cleaning
    df["clean_text"] = df["text"].apply(clean_text)

    # Count empty text records
    empty_text = (df["clean_text"] == "").sum()

    # Remove empty text records
    df = df[df["clean_text"] != ""].copy()

    final_records = len(df)

    removed_records = original_records - final_records

    # Save preprocessed dataset
    output_file = output_folder / file.name.replace(
        "_filtered.csv",
        "_preprocessed.csv"
    )

    df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== PREPROCESSING SUMMARY ==========")

    print("Original Records:", original_records)
    print("Final Records:", final_records)
    print("Removed Empty Text:", removed_records)

    print("\nSample Text Before and After:")

    for index, row in df.head(5).iterrows():

        print("\nOriginal:", row["text"])
        print("Cleaned :", row["clean_text"])

    print("\nSaved:", output_file)


print("\n" + "=" * 60)
print("ALL TEXT PREPROCESSING COMPLETED")
print("=" * 60)
