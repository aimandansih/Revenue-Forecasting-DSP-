
import pandas as pd

# Load master dataset
file_path = "D:/AIMAN/DSP/Dataset/RealData/master_dataset.csv"

df = pd.read_csv(file_path, low_memory=False)

engagement_columns = [
    "likes",
    "comments",
    "shares",
    "retweets",
    "reach",
    "impressions"
]

print("=" * 70)
print("MASTER DATASET - ENGAGEMENT ANALYSIS")
print("=" * 70)

print("\nDataset Shape:", df.shape)

print("\n1. ENGAGEMENT DATA AVAILABILITY BY SOURCE")
print("=" * 70)

for col in engagement_columns:

    if col in df.columns:

        print(f"\n{col.upper()}")

        summary = df.groupby("source_dataset")[col].agg(
            Available="count",
            Missing=lambda x: x.isna().sum(),
            Mean="mean",
            Median="median",
            Maximum="max"
        )

        print(summary.round(2))

print("\n2. TOTAL ENGAGEMENT DATA AVAILABILITY")
print("=" * 70)

for col in engagement_columns:

    if col in df.columns:
        print(
            f"{col.upper()}: "
            f"{df[col].notna().sum():,} available, "
            f"{df[col].isna().sum():,} missing"
        )

print("\nMASTER DATASET CHECK COMPLETED")
print("=" * 70)
