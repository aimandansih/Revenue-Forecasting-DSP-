
import pandas as pd
from pathlib import Path

# =====================================================
# 1. DEFINE FOLDERS
# =====================================================

data_folder = Path("D:/AIMAN/DSP/Dataset/RealData/preprocessed")
output_folder = Path("D:/AIMAN/DSP/Dataset/RealData")

output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "master_dataset.csv"


# =====================================================
# 2. LOAD PREPROCESSED DATASETS
# =====================================================

csv_files = sorted(data_folder.glob("*_preprocessed.csv"))

if not csv_files:
    raise FileNotFoundError("No preprocessed CSV files found.")

dataframes = []

print("\n===================================")
print("LOADING DATASETS")
print("===================================")

for file in csv_files:

    df = pd.read_csv(file, low_memory=False)

    if "source_dataset" not in df.columns:
        df["source_dataset"] = file.stem.replace(
            "_preprocessed", ""
        )

    dataframes.append(df)

    print(f"Loaded: {file.name} | Records: {len(df):,}")


# =====================================================
# 3. DATA INTEGRATION
# =====================================================

master_df = pd.concat(
    dataframes,
    ignore_index=True,
    sort=False
)

print("\nAll datasets successfully integrated.")


# =====================================================
# 4. STANDARDIZE TEXT COLUMNS
# =====================================================

text_columns = [
    "post_id",
    "platform",
    "language",
    "topic",
    "text",
    "clean_text",
    "sentiment",
    "source_dataset"
]

for col in text_columns:

    if col in master_df.columns:
        master_df[col] = master_df[col].astype("string")


# =====================================================
# 5. STANDARDIZE DATE
# =====================================================

if "date" in master_df.columns:

    master_df["date"] = pd.to_datetime(
        master_df["date"],
        format="%Y-%m-%d",
        errors="coerce"
    )


# =====================================================
# 6. STANDARDIZE INTEGER COLUMNS
# =====================================================

integer_columns = [
    "likes",
    "comments",
    "shares",
    "retweets",
    "reach",
    "impressions"
]

for col in integer_columns:

    if col in master_df.columns:

        master_df[col] = pd.to_numeric(
            master_df[col],
            errors="coerce"
        )

        valid_values = master_df[col].dropna()

        if (valid_values % 1 == 0).all():
            master_df[col] = master_df[col].astype("Int64")
        else:
            master_df[col] = master_df[col].astype("Float64")


# =====================================================
# 7. STANDARDIZE SENTIMENT SCORE
# =====================================================

if "sentiment_score" in master_df.columns:

    master_df["sentiment_score"] = pd.to_numeric(
        master_df["sentiment_score"],
        errors="coerce"
    ).astype("float64")


# =====================================================
# 8. CONVERT CATEGORICAL COLUMNS
# =====================================================

category_columns = [
    "platform",
    "language",
    "topic",
    "sentiment",
    "source_dataset"
]

for col in category_columns:

    if col in master_df.columns:
        master_df[col] = master_df[col].astype("category")


# =====================================================
# 9. DATE AVAILABILITY BY SOURCE
# =====================================================

print("\n===================================")
print("DATE AVAILABILITY BY SOURCE")
print("===================================")

date_check = master_df.groupby(
    "source_dataset",
    observed=True
).agg(
    Total_Records=("post_id", "count"),
    Available_Dates=("date", "count")
)

date_check["Missing_Dates"] = (
    date_check["Total_Records"]
    - date_check["Available_Dates"]
)

date_check["Missing_Percentage"] = (
    date_check["Missing_Dates"]
    / date_check["Total_Records"] * 100
).round(2)

print(date_check)


# =====================================================
# 10. DATA TYPE SUMMARY
# =====================================================

print("\n===================================")
print("FINAL DATA TYPES")
print("===================================")

print(master_df.dtypes)


# =====================================================
# 11. MISSING VALUES SUMMARY
# =====================================================

print("\n===================================")
print("MISSING VALUES SUMMARY")
print("===================================")

missing_summary = pd.DataFrame({
    "Missing Values": master_df.isnull().sum(),
    "Missing Percentage": (
        master_df.isnull().mean() * 100
    ).round(2)
})

print(missing_summary)


# =====================================================
# 12. SAVE MASTER DATASET
# =====================================================

master_df.to_csv(
    output_file,
    index=False,
    encoding="utf-8-sig",
    date_format="%Y-%m-%d"
)


# =====================================================
# 13. RELOAD AND VALIDATE MASTER DATASET
# =====================================================

print("\n===================================")
print("MASTER DATASET RELOAD VALIDATION")
print("===================================")

validation_df = pd.read_csv(
    output_file,
    low_memory=False,
    dtype={
        "post_id": "string",
        "platform": "category",
        "language": "category",
        "topic": "category",
        "text": "string",
        "clean_text": "string",
        "sentiment": "category",
        "sentiment_score": "float64",
        "likes": "Int64",
        "comments": "Int64",
        "shares": "Int64",
        "retweets": "Int64",
        "reach": "Int64",
        "impressions": "Int64",
        "source_dataset": "category"
    },
    parse_dates=["date"],
    date_format="%Y-%m-%d"
)

print("Original Shape :", master_df.shape)
print("Reloaded Shape :", validation_df.shape)

print("\nReloaded Data Types:")
print(validation_df.dtypes)

# Validate dataset shape
assert master_df.shape == validation_df.shape, \
    "Dataset shape does not match!"

# Validate source record counts
original_counts = (
    master_df["source_dataset"]
    .value_counts()
    .sort_index()
)

reloaded_counts = (
    validation_df["source_dataset"]
    .value_counts()
    .sort_index()
)

assert original_counts.equals(reloaded_counts), \
    "Source record counts do not match!"

# Validate date availability
assert (
    master_df["date"].isna().sum()
    == validation_df["date"].isna().sum()
), "Date missing values do not match!"

print("\nValidation: PASSED")
print("Master dataset successfully reloaded.")


# =====================================================
# 14. MASTER DATASET SUMMARY
# =====================================================

print("\n===================================")
print("MASTER DATASET SUMMARY")
print("===================================")

print(f"Total datasets : {len(dataframes)}")
print(f"Total records  : {len(master_df):,}")
print(f"Total columns  : {len(master_df.columns)}")

print("\nRecords by source:")

print(
    master_df["source_dataset"]
    .value_counts()
)

print("\nDataset shape:", master_df.shape)


# =====================================================
# 15. DATASET PREVIEW
# =====================================================

print("\n===================================")
print("MASTER DATASET PREVIEW")
print("===================================")

preview = master_df.head(5).copy()

if "date" in preview.columns:
    preview["date"] = preview["date"].dt.strftime("%d.%m.%Y")

print(preview.to_string(index=False))


# =====================================================
# 16. SAVE COMPLETION
# =====================================================

print("\nSaved to:", output_file)

print("\n===================================")
print("DATA INTEGRATION COMPLETED")
print("===================================")
